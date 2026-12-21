"""Сборщик токенов и времени эпизодов (`runs.episode_stats`) на синтетическом транскрипте."""

import json

from dtllm.tasks.gsm.runs import episode_stats
from dtllm.tasks.gsm.split.layout import Layout


def test_episode_stats_builds_from_transcript_and_log(tmp_path):
    layout = Layout(tmp_path / "derived", tmp_path / "closed")
    run = layout.derived / "experiments" / "gsm" / "r1"
    (run / "logs").mkdir(parents=True)
    (run / "episodes.json").write_text(json.dumps({"episodes": [
        {"episode": "e1", "token": "tok1", "unit": "03", "variant": "V3", "agent_model": "haiku", "eval_model": "corrected"}]}))
    (run / "audit.json").write_text(json.dumps({"transcripts": [{"own_token": "tok1", "transcript": "agent-1.jsonl"}],
                                                "invalid_tokens": {"tok1": []}}))
    (run / "logs" / "e1.jsonl").write_text("\n".join(json.dumps(x) for x in (
        {"event": "call", "charged": True}, {"event": "call", "charged": False}, {"event": "episode_end"})) + "\n")
    tr = tmp_path / "tr"
    tr.mkdir()
    msgs = [
        {"type": "user", "timestamp": "2026-12-21T10:00:00Z"},
        {"type": "assistant", "timestamp": "2026-12-21T10:00:05Z", "uuid": "u1",
         "message": {"id": "m1", "usage": {"input_tokens": 1, "output_tokens": 2, "cache_read_input_tokens": 10},
                     "content": [{"type": "tool_use", "name": "Bash"}]}},
        {"type": "assistant", "timestamp": "2026-12-21T10:00:06Z", "uuid": "u2",
         "message": {"id": "m1", "usage": {"input_tokens": 1, "output_tokens": 5, "cache_read_input_tokens": 10}, "content": []}},
        {"type": "assistant", "timestamp": "2026-12-21T10:01:00Z", "uuid": "u3",
         "message": {"id": "m2", "usage": {"input_tokens": 3, "output_tokens": 4, "cache_creation_input_tokens": 7}, "content": []}},
    ]
    (tr / "agent-1.jsonl").write_text("\n".join(json.dumps(m) for m in msgs) + "\n")
    out, target = episode_stats.build_stats("r1", tr, layout=layout)
    s = out["e1"]
    assert (s["input"], s["output"], s["cache_read"], s["cache_create"]) == (4, 9, 10, 7)  # последний usage сообщения
    assert s["turns"] == 2 and s["tool_calls"] == 1 and s["bash_calls"] == 1
    assert s["seconds"] == 60.0 and s["charged_calls"] == 1 and s["free_calls"] == 1 and s["audit_invalid"] is True
    assert json.loads(target.read_text())["e1"]["output"] == 9
