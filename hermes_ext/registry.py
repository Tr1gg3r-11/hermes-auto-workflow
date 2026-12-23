"""Operator-local route receipts; generated scripts cannot modify this registry."""

import hashlib
import json
import re
import time
from pathlib import Path

from hermes_ext.storage import write_json
from hermes_ext.learning.plans import plan_from_receipt
from hermes_ext.replay import template_pattern


def validate_skill_name(name: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", name):
        raise ValueError("Distilled skill name must contain lowercase letters, digits, hyphens or underscores")
    return name


def receipt_path(home: Path, name: str) -> Path:
    return home / "distilled" / (validate_skill_name(name) + ".json")


def script_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if (relative.parts[:1] == ("tests",) or relative.parts[:2] == ("scripts", "tests")
                or "__pycache__" in relative.parts or path.suffix in {".pyc", ".pyo"}
                or not path.is_file()):
            continue
        data = path.read_bytes()
        digest.update(relative.as_posix().encode() + b"\0")
        digest.update(str(len(data)).encode() + b"\0" + data)
    return digest.hexdigest()


def read_receipts(home: Path) -> list[dict]:
    root = home / "distilled"
    receipts = []
    for path in sorted(root.glob("*.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            validate_skill_name(row["name"])
            if row.get("active") is True:
                receipts.append(row)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return receipts


def matching_receipts(home: Path, query: str, *, history: bool = False) -> list[dict]:
    matches = []
    for receipt in read_receipts(home):
        try:
            if history and not receipt.get("context_free"):
                continue
            matched = (plan_from_receipt(receipt).match(query) is not None if receipt.get("automatic")
                       else template_pattern(receipt["template"]).fullmatch(query))
            if matched:
                matches.append(receipt)
        except (ValueError, KeyError, TypeError):
            continue
    return matches


def suspend(home: Path, receipt: dict, reason: str) -> None:
    write_json(receipt_path(home, receipt["name"]), {**receipt, "active": False,
               "degraded_reason": reason, "degraded_at": time.time(), "needs_redistillation": True})
