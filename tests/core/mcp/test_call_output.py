"""Формат печати команды агента: по умолчанию прежний, с DTLLM_EPISODES_COMPACT=1 одна строка без пробелов."""

import json

import pytest

from dtllm.core.episodes import call

RESULT = {"cost": 12, "rows": [["имя", None, True]], "nested": {"a": []}}


@pytest.mark.parametrize("value", [None, "", "0"])
def test_default_output_is_unchanged(monkeypatch, capsys, value):
    monkeypatch.setattr(call, "request", lambda path, msg: {"ok": True, "result": RESULT})
    if value is None:
        monkeypatch.delenv(call.COMPACT_ENV, raising=False)
    else:
        monkeypatch.setenv(call.COMPACT_ENV, value)
    assert call.main(["tok", "get", "{}"]) == 0
    assert capsys.readouterr().out == json.dumps(RESULT, ensure_ascii=False, indent=2) + "\n"


def test_compact_output(monkeypatch, capsys):
    monkeypatch.setenv(call.COMPACT_ENV, "1")
    monkeypatch.setattr(call, "request", lambda path, msg: {"ok": True, "result": RESULT})
    assert call.main(["tok", "get"]) == 0
    out = capsys.readouterr().out
    assert out == '{"cost":12,"rows":[["имя",null,true]],"nested":{"a":[]}}\n'
    monkeypatch.setattr(call, "request", lambda path, msg: {"ok": False, "error": "нет"})
    assert call.main(["tok", "tools"]) == 1
    assert capsys.readouterr().out == '{"error":"нет"}\n'
