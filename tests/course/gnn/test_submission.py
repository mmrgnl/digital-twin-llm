import json
from pathlib import Path

import nbformat
import pytest

from course.gnn.code import build_dataset, build_features, solve_queue
from course.gnn.code.track2 import seed_summary

ROOT = Path(__file__).resolve().parents[3]
COURSE = ROOT / "course" / "gnn"


def test_seed_summary_preserves_individual_runs():
    metrics = [
        {"macro_mae": 1, "macro_mape": 10, "pooled_mae": 3, "pooled_mape": 30},
        {"macro_mae": 3, "macro_mape": 20, "pooled_mae": 5, "pooled_mape": 50},
    ]
    result = seed_summary(metrics)
    assert result["per_seed_macro_mae"] == [1.0, 3.0]
    assert result["macro_mae"] == 2.0
    assert result["macro_mae_sd"] == 1.0
    assert result["n_runs"] == 2


def test_resolve_canon_uses_package_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(build_features, "REPO_ROOT", tmp_path / "repo")
    package = tmp_path / "package"
    monkeypatch.setattr(build_features, "PACKAGE_DIR", package)
    relative = "derived/canon/A_perturbed/cp12345678.yaml"
    assert build_features.resolve_canon(relative) == package / relative


def _solution_task(tmp_path):
    canon = tmp_path / "chain.yaml"
    canon.write_text("canon", encoding="utf-8")
    return {
        "instance_id": "chain_01",
        "canon_path": str(canon),
        "canon_sha256": solve_queue._sha256(canon),
    }


def _write_solution(path, task, **changes):
    record = {
        "instance_id": task["instance_id"],
        "model": solve_queue.MODEL,
        "canon_sha256": task["canon_sha256"],
        "status": "OPTIMAL",
        "time_limit_s": 3600.0,
    } | changes
    path.write_text(json.dumps(record), encoding="utf-8")


def test_reuse_checks_provenance_and_status(tmp_path):
    task = _solution_task(tmp_path)
    output = tmp_path / "chain_01.json"
    _write_solution(output, task)
    assert solve_queue._can_reuse(task, 300.0, output)

    _write_solution(output, task, status="TIME_LIMIT")
    assert solve_queue._can_reuse(task, 3600.0, output)
    assert not solve_queue._can_reuse(task, 300.0, output)

    _write_solution(output, task, canon_sha256="wrong")
    with pytest.raises(ValueError, match="canon_sha256"):
        solve_queue._can_reuse(task, 3600.0, output)

    for status in (None, "UNKNOWN"):
        _write_solution(output, task, status=status)
        with pytest.raises(ValueError, match="status"):
            solve_queue._can_reuse(task, 3600.0, output)


def test_time_limit_manifest_keeps_only_exceptions(tmp_path, monkeypatch):
    originals = tmp_path / "originals"
    originals.mkdir()
    for instance_id, limit in (("chain_01", 600.0), ("chain_02", 3600.0)):
        (originals / f"{instance_id}.json").write_text(json.dumps({
            "instance_id": instance_id, "time_limit_s": limit,
        }), encoding="utf-8")
    monkeypatch.setattr(build_dataset, "SOURCE_DIRS", [("original", originals)])
    assert build_dataset.time_limit_exceptions() == {"original": {"chain_01": 600.0}}


def test_freeze_has_no_machine_specific_editable_path():
    text = (COURSE / "requirements-freeze.txt").read_text(encoding="utf-16")
    assert "file:///" not in text
    assert "PycharmProjects" not in text
    assert not any(line.lstrip().startswith("-e ") for line in text.splitlines())


def test_submission_notebook_is_executed_and_has_team():
    notebook = nbformat.read(COURSE / "final_project_submission.ipynb", as_version=4)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert [cell.execution_count for cell in code] == list(range(1, len(code) + 1))
    assert not any(output.output_type == "error" for cell in code for output in cell.outputs)
    title = notebook.cells[0].source
    for name in ("Писарик Максим", "Федоров Александр", "Мартынов Всеволод",
                 "Непомнящий Матвей"):
        assert name in title
    assert "заполнить перед сдачей" not in title
    direct_test = notebook.cells[10].source
    assert "ridge[full]" in direct_test and "ridge[core]" in direct_test
    assert 'post_hoc = {"lightgbm[full]", "ridge[core]"}' in direct_test
