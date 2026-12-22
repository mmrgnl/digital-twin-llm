"""Порции прогона: один повтор, целые задачи, все модели вместе; эпизоды не теряются и не повторяются."""
import json
from collections import Counter
from pathlib import Path

import pytest

from dtllm.tasks.ihtc.runs import workflow_script as wf


class Ctx:
    def __init__(self, root: Path) -> None:
        self.root = root

    def run_dir(self, run_id: str) -> Path:
        return self.root


def _manifest(root: Path) -> list[dict]:
    eps = [{"episode": f"ep{i}", "token": f"tok-{u}-{m}-{r}", "item": f"it-{(u * 7) % 60:02d}", "variant": "V3",
            "agent_model": m, "repeat": r, "budget": 30, "min_evaluations": 30}
           for i, (u, m, r) in enumerate((u, m, r) for u in range(60) for m in ("opus", "sonnet") for r in (0, 1))]
    (root / "episodes.json").write_text(json.dumps({"socket": "/tmp/x.sock", "prompt_template": "agent_shell_c2",
                                                     "episodes": eps}), encoding="utf-8")
    return eps


def _episodes(path: Path) -> list[dict]:
    line = next(x for x in path.read_text(encoding="utf-8").splitlines() if x.startswith("const D = "))
    return json.loads(line.removeprefix("const D = "))["episodes"]


def test_batches_are_balanced_and_complete(tmp_path):
    eps = _manifest(tmp_path)
    seen = []
    for repeat in (0, 1):
        paths = wf.generate("run", tmp_path / "out", slices=6, call_prefix="/x/epc", ctx=Ctx(tmp_path), repeat=repeat,
                            by_item=True, model_ids={"opus": "claude-opus-5-6"})
        assert len(paths) == 6
        for path in paths:
            part = _episodes(path)
            assert Counter(e["agent_model"] for e in part) == {"opus": 10, "sonnet": 10}
            assert all(e["token"].endswith(f"-{repeat}") for e in part)
            assert {e["token"].rsplit("-", 2)[0] for e in part if e["agent_model"] == "opus"} == \
                   {e["token"].rsplit("-", 2)[0] for e in part if e["agent_model"] == "sonnet"}
            assert all(e["model_id"] == "claude-opus-5-6" for e in part if e["agent_model"] == "opus")
            seen += [e["token"] for e in part]
    assert sorted(seen) == sorted(e["token"] for e in eps)
    with pytest.raises(ValueError):
        wf.generate("run", tmp_path / "out", ctx=Ctx(tmp_path), repeat=5)
