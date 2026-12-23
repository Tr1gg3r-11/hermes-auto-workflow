"""Recognize standalone calculation cells without executing their source.

execute_code has a persistent namespace and tool RPC access. Only a small,
explicit expression/assignment/import subset is eligible for automatic replay;
names must be defined in this cell before use, including comprehension scopes.
"""

import ast
import json

from hermes_ext.redaction import redact

_BUILTINS = frozenset("abs all any bin bool chr complex dict divmod enumerate filter float frozenset hex int isinstance iter len list map max min next oct ord pow print range repr reversed round set slice sorted str sum tuple zip".split())
_MODULE_MEMBERS = {
    "math": frozenset("ceil comb copysign cos degrees e exp fabs factorial floor fmod frexp fsum gcd hypot inf isclose isfinite isinf isnan isqrt lcm ldexp log log10 log2 modf nan perm pi pow prod radians remainder sin sqrt tan tau trunc".split()),
    "json": frozenset(("loads", "dumps")),
    "statistics": frozenset("mean fmean geometric_mean harmonic_mean median median_low median_high mode multimode quantiles pstdev pvariance stdev variance".split()),
    "decimal": frozenset(("Decimal",)),
    "fractions": frozenset(("Fraction",)),
}
_METHODS = frozenset("join split splitlines strip lstrip rstrip lower upper casefold startswith endswith count index find get keys values items".split())
_NODES = (ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
          ast.Call, ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Set, ast.Dict,
          ast.keyword, ast.Load, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _targets(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        return set().union(*(_targets(item) for item in node.elts))
    raise ValueError("Only local variable assignments are eligible")


def _expression(node: ast.AST, names: set[str], modules: dict[str, str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute):
        member = (isinstance(node.value, ast.Name) and
                  node.attr in _MODULE_MEMBERS.get(modules.get(node.value.id), ()))
        return (member or node.attr in _METHODS) and _expression(node.value, names, modules)
    if isinstance(node, _COMPREHENSIONS):
        scope = set(names)
        for generator in node.generators:
            if generator.is_async or not _expression(generator.iter, scope, modules):
                return False
            scope.update(_targets(generator.target))
            if not all(_expression(test, scope, modules) for test in generator.ifs):
                return False
        values = (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)
        return all(_expression(value, scope, modules) for value in values)
    return isinstance(node, _NODES) and all(_expression(child, names, modules) for child in ast.iter_child_nodes(node))


def _import(node: ast.AST, names: set[str], modules: dict[str, str]) -> bool:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name not in _MODULE_MEMBERS:
                return False
            key = alias.asname or alias.name
            names.add(key)
            modules[key] = alias.name
        return True
    if isinstance(node, ast.ImportFrom) and not node.level and node.module in _MODULE_MEMBERS:
        for alias in node.names:
            if alias.name not in _MODULE_MEMBERS[node.module]:
                return False
            names.add(alias.asname or alias.name)
        return True
    return False


def standalone_calculation(source: str) -> bool:
    try:
        tree = ast.parse(source)
        names: set[str] = set(_BUILTINS)
        modules: dict[str, str] = {}
        if not tree.body or len(source) > 32000:
            return False
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if not _import(node, names, modules):
                    return False
            elif isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign)):
                if node.value is None or not _expression(node.value, names, modules):
                    return False
                targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
                for target in targets:
                    assigned = _targets(target)
                    # Module aliases must retain their static meaning.
                    if assigned.intersection(modules):
                        return False
                    names.update(assigned)
            else:
                return False
        return True
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return False


def replayable_cell(args: dict, output) -> bool:
    try:
        result = json.loads(output) if isinstance(output, str) else output
        if not isinstance(result, dict) or result.get("status") != "success" or result.get("exit_code") != 0:
            return False
        if result.get("tool_calls_made", 0) != 0 or result.get("stdout_truncated") or result.get("error"):
            return False
        source = args.get("code")
        return (isinstance(source, str) and redact(args) == args and redact(result) == result
                and standalone_calculation(source))
    except (ValueError, TypeError, AttributeError):
        return False


def requalify_legacy_cell(row: dict) -> dict:
    """Re-evaluate the exact old exclusion in memory; preserve the original log."""
    if row.get("replay_block_reason") != "Tool execute_code is not a replayable read-only operation":
        return row
    steps = row.get("steps", [])
    if steps and all(step.get("tool_name") == "execute_code" and step.get("success") is True
                     and replayable_cell(step.get("args", {}), step.get("output")) for step in steps):
        return {**row, "replay_block_reason": "", "eligibility_rechecked": "standalone_execute_code"}
    return row
