"""Verify ground-truth isolation, absence of answer leakage, and blind directory checks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from faultline.telemetry.blind_toolkit import BlindCaseToolkit, assert_blind_case_dir


def test_blind_toolkit_blocks_answers_and_symlinks(tmp_path: Path, synthetic_blind_env) -> None:
    case_dir: Path = synthetic_blind_env["case_dir"]
    tk = BlindCaseToolkit(case_dir, worker_role="metrics", max_calls=10)
    summary = tk.summary()
    assert summary.case_id == "re2-ob-0001"

    for tool_name, args in (
        ("describe_case", {}),
        ("rank_anomalies", {"modality": "metrics"}),
        ("list_metrics", {}),
        ("search_logs", {"pattern": "deadline"}),
        ("trace_summary", {}),
        ("call_graph", {}),
    ):
        rec = tk.call_tool(tool_name, args)
        serialized = json.dumps(rec.model_dump())
        assert "answers.jsonl" not in serialized
        assert "checkoutservice_cpu/1" not in serialized

    with pytest.raises(PermissionError):
        tk.call_tool("submit", {"ranks": ["checkoutservice"]})

    # Symlink detection prevents leaking raw source dir names
    evil_dir = tmp_path / "evil_case"
    evil_dir.mkdir()
    (evil_dir / "task.json").write_text((case_dir / "task.json").read_text(), encoding="utf-8")
    (evil_dir / "leak.csv").symlink_to(synthetic_blind_env["answers_path"])
    with pytest.raises(PermissionError):
        assert_blind_case_dir(evil_dir)


def test_runtime_agents_never_import_eval_answers() -> None:
    """Static guard ensuring runtime graph/agent/provider modules never import eval scoring or answers."""
    backend_root = Path(__file__).resolve().parents[1] / "backend" / "faultline"
    runtime_dirs = ("agents", "graph", "providers", "telemetry")
    for sub in runtime_dirs:
        for py_file in (backend_root / sub).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("faultline.eval"), (
                        f"Runtime file {py_file} imports eval module {node.module}"
                    )
                    assert "answers" not in node.module
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("faultline.eval")
