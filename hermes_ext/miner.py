"""Find consecutive successful tool chains; failures reset each chain's streak."""

from collections import defaultdict
from pathlib import Path

from hermes_ext.learning.families import read_recent


def find_distillation_candidates(trace_path: Path, min_hits: int = 3) -> dict[str, list[dict]]:
    if min_hits < 3:
        raise ValueError("At least three successful trajectories are required")
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in read_recent(trace_path):
        try:
            steps = row["steps"]
            if not isinstance(steps, list) or len(steps) < 2 or row.get("mode") == "distilled":
                continue
            signature = " -> ".join(step["tool_name"] for step in steps)
            ok = (row.get("final_success") is True and not row.get("truncated")
                  and all(step.get("success") is True for step in steps))
        except (ValueError, KeyError, TypeError):
            continue
        if not ok:
            groups[signature].clear()
        else:
            groups[signature].append(row)
            groups[signature] = groups[signature][-20:]
    return {sig: rows for sig, rows in groups.items() if len(rows) >= min_hits}
