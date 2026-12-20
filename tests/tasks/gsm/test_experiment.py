import json
from pathlib import Path

import pytest

from dtllm.core.config import ConfigError
from dtllm.tasks.gsm import agent_cli, experiment

EXAMPLE = Path(__file__).resolve().parents[3] / "experiments" / "gsm" / "pilot_tune_stub.yaml"


def test_example_pilot_config_runs_into_new_dir(tmp_path):
    out = experiment.run(EXAMPLE, base=tmp_path)
    assert out == tmp_path / "experiments" / "gsm" / "pilot_tune_stub"
    assert (out / "config.yaml").is_file()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    agents = [r for r in summary if r["kind"] == "agent"]
    baselines = [r for r in summary if r["kind"] == "baseline"]
    assert {r["eval_model"] for r in agents} == {"moncayo", "corrected"}
    assert all(r["stop_reason"] == "finished" and r["counters"]["reads"] == 2 for r in agents)
    assert len(baselines) == 6 and {r["budget"] for r in baselines} == {100}
    assert all(r["evaluations"] <= 100 for r in baselines)
    log = out / "agent" / "chain_01_moncayo.jsonl"
    assert json.loads(log.read_text(encoding="utf-8").splitlines()[0])["event"] == "start"
    with pytest.raises(FileExistsError):
        experiment.run(EXAMPLE, base=tmp_path)


@pytest.mark.parametrize("text,match", [
    ("run_id: r\nchains: ['01']\neval_models: [bad]\nagent: {model: {kind: stub}}\n", "eval_models"),
    ("run_id: r\nchains: []\neval_models: [moncayo]\nagent: {model: {kind: stub}}\n", "chains"),
    ("run_id: r\nchains: ['01']\neval_models: [moncayo]\n", "agent, baselines"),
    ("run_id: r\nchains: ['01']\neval_models: [moncayo]\nzzz: 1\nagent: {}\n", "неизвестные"),
    ("run_id: r\nchains: ['01']\neval_models: [moncayo]\nbaselines: {methods: [nope]}\n", "methods"),
])
def test_bad_configs(tmp_path, text, match):
    path = tmp_path / "c.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        experiment.run(path, base=tmp_path)


def test_agent_cli_stub_writes_output(tmp_path, capsys):
    out, log = tmp_path / "r.json", tmp_path / "e.jsonl"
    code = agent_cli.main(["07", "--eval-model", "corrected", "--stub", "--evaluations", "5",
                           "--telemetry", str(log), "--output", str(out)])
    assert code == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["stop_reason"] == "finished" and result["eval_model"] == "corrected"
    assert result["task_id"] == "gsm-chain-07-corrected" and log.is_file()


def test_agent_cli_requires_model_or_stub(capsys):
    assert agent_cli.main(["01"]) == 2
    assert "--model" in capsys.readouterr().err
