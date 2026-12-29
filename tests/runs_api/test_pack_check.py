"""pack не берёт результаты, C/v2 и приватные seed-ы; check находит отсутствующие и испорченные данные."""

import hashlib
import json
import shutil
import tarfile

import pytest
import yaml

from dtllm.core.paths import DERIVED_DIR, REPO_ROOT
from dtllm.runs_api import check, pack


def put(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def test_pack_excludes_runs_c_v2_and_secrets(tmp_path, capsys):
    derived = tmp_path / "derived"
    for rel in pack.OPEN_DIRS:
        put(derived / rel / "f.json")
    put(derived / "experiments" / "gsm" / "test_A" / "episodes.json")
    closed = {f: tmp_path / "closed" / f for f in "ABC"}
    repo = tmp_path / "repo"
    for rel in pack.RAW_FILES:
        put(repo / rel)
    keep = ["A/manifest.json", "A/v2/canon/c.yaml", "B/reference/r.json", "C/canon/t.yaml", "C/manifest.json"]
    drop = ["A/runs/r/records.jsonl", "A/v2/runs/r/records.jsonl", "A/seeds.json", "B/runs/x", "B/seeds.json",
            "A/slots/s.json", "B/originals_ref/logs/l.log", "C/runs/x", "C/v2/canon/new.yaml", "C/v2/manifest.json", "C/salt.json", "C/candidates/k.json"]
    for name in keep + drop:
        put(tmp_path / "closed" / name)
    assert pack.main(["--dry-run"], derived=derived, closed=closed, repo=repo) == 0
    out = capsys.readouterr().out
    assert "runs" not in out and "C/v2" not in out and "test_A" not in out and "A/v2/canon" in out
    assert pack.main(["--out", str(tmp_path / "out")], derived=derived, closed=closed, repo=repo) == 0
    with tarfile.open(tmp_path / "out" / "closed.tar.gz") as tar:
        assert sorted(tar.getnames()) == sorted(keep)
    with tarfile.open(tmp_path / "out" / "open.tar.gz") as tar:
        names = tar.getnames()
        assert set(pack.RAW_FILES) <= set(names) and "test_A" not in "".join(names)
        assert all(n.startswith("derived/") or n in pack.RAW_FILES for n in names)
    assert hashlib.sha256((tmp_path / "out" / "open.tar.gz").read_bytes()).hexdigest() in capsys.readouterr().out


def artificial_closed(tmp_path):
    """Репозиторий с поддельными split_*.yaml и закрытые папки, согласованные с ними."""
    repo = tmp_path / "repo"
    roots = check.Roots(repo, tmp_path / "derived", tmp_path / "A", tmp_path / "B", tmp_path / "C")

    def split(family, name, manifest_dir, manifest):
        digest = put(manifest_dir / "manifest.json", json.dumps(manifest))
        put(repo / "experiments" / family / name, yaml.safe_dump({"manifest_sha256": digest}))

    for name, base in (("split_A.yaml", roots.closed_a), ("split_A_v2.yaml", roots.closed_a / "v2")):
        sha = put(base / "canon" / "cp1.yaml", "canon")
        for model in ("moncayo", "corrected"):
            put(base / "reference" / model / "cp1.json", "{}")
        split("gsm", name, base, {"copies": {"cp1": {"part": "test", "sha256": sha}}})
    b = roots.closed_b
    sha = put(b / "canon" / "cp2.yaml", "canon")
    for rel in ("reference/cp2.json", "originals_ref/exact/set/u1.json"):
        put(b / rel, "{}")
    for rel in ("test_summary.csv", "originals_ref/exact_summary.csv"):
        put(b / rel)
    split("salbp", "split_B.yaml", b, {"copies": {"cp2": {"part": "test", "sha256": sha}},
                                       "units": {"u1": {"part": "test"}}})
    c = roots.closed_c
    unit = {"canon_sha256": put(c / "canon" / "t1.yaml", "canon"), "reference_sha256": put(c / "reference" / "t1.json", "{}")}
    split("ihtc", "split_C.yaml", c, {"units": {"t1": unit}})
    return roots


def test_check_finds_missing_and_corrupted(tmp_path, capsys):
    roots = artificial_closed(tmp_path)

    def errors():
        report = check.Report()
        check.check_closed(report, roots)
        return report.errors

    assert errors() == []
    (roots.closed_c / "canon" / "t1.yaml").write_text("испорчено")
    (roots.closed_a / "v2" / "reference" / "corrected" / "cp1.json").unlink()
    (roots.closed_b / "originals_ref" / "exact" / "set" / "u1.json").unlink()
    found = errors()
    assert len(found) == 3 and "испорчен t1.yaml" in found[2] and "нет cp1.json" in found[0]
    (roots.closed_a / "manifest.json").write_text("{}")
    assert any("испорчен manifest.json" in e for e in errors())
    shutil.rmtree(roots.closed_b)
    assert any(e.startswith("B:") and "нет manifest.json" in e for e in errors())


@pytest.mark.skipif(not (DERIVED_DIR / "canon" / "C_split").exists(), reason="нет derived")
def test_check_open_data_and_trial_episodes(tmp_path, capsys):
    derived = tmp_path / "derived"
    shutil.copytree(DERIVED_DIR / "canon", derived / "canon")
    shutil.copytree(DERIVED_DIR / "reference", derived / "reference")
    for rel in check.TUNED:
        (derived / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(DERIVED_DIR / rel, derived / rel)
    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("experiments", "canon"):
        (repo / name).symlink_to(REPO_ROOT / name)
    for rel in pack.RAW_FILES:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / rel, repo / rel)
    roots = check.Roots(repo, derived, tmp_path / "A", tmp_path / "B", tmp_path / "C")
    assert check.run_check(roots, open_only=True) == []
    first = sorted((derived / "canon" / "C_split").glob("tune-*.yaml"))[0]
    first.write_text("мусор: 1\n")
    (derived / next(iter(check.TUNED))).unlink()
    (repo / pack.RAW_FILES[0]).unlink()
    found = check.run_check(roots, open_only=True)
    assert any("Willems" in e for e in found)
    assert any("испорчен" in e for e in found) and any("настройки" in e for e in found)
    assert any("пробный эпизод ihtc" in e for e in found)
