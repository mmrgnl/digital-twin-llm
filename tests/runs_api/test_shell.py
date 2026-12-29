"""«Оболочка»: исполняется только вызов эпизода со своим токеном, настоящая оболочка не запускается."""

import subprocess
import sys

import pytest

from dtllm.runs_api import shell as shell_mod

P = "/private/tmp/dtllm-agent/ep"
TOK, OTHER = "Own-token_1234567890", "Other-token_abcdefgh"


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake_run(argv, **kw):
        assert not kw.get("shell") and isinstance(argv, list)
        seen.append((argv, kw["env"]))
        return subprocess.CompletedProcess(argv, 0, '{"ok": 1}\n', "")

    monkeypatch.setattr(shell_mod.subprocess, "run", fake_run)
    return seen


def test_only_the_episode_command_is_executed(calls, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret")
    sh = shell_mod.Shell(TOK, P, "/tmp/x.sock", compact=True)
    assert sh.run(f"{P} {TOK} tools") == ('{"ok": 1}', False)
    assert sh.run(f"{P} {TOK} evaluate_patch '{{\"changes\": {{\"a b\": 1}}}}; rm -rf /'")[1] is False
    argv, env = calls[-1]
    assert argv[:5] == [sys.executable, "-m", "dtllm.core.episodes.call", TOK, "evaluate_patch"]
    assert argv[5] == '{"changes": {"a b": 1}}; rm -rf /' and len(argv) == 6   # содержимое кавычек не исполняется
    assert env["DTLLM_EPISODES_SOCKET"] == "/tmp/x.sock" and env["DTLLM_EPISODES_COMPACT"] == "1"
    assert "OPENROUTER_API_KEY" not in env


@pytest.mark.parametrize("command", [
    "ls", "cat canon/A/chain_01.yaml", "python -c 'print(1)'", f"{P} {TOK} tools; ls", f"{P} {TOK} tools && ls",
    f"{P} {TOK} tools | cat", f"{P} {TOK} tools > out", f"{P} {TOK} get_summary $(ls)", f"cd /tmp && {P} {TOK} tools",
    f"{P} {TOK} tools 2>&1", f"{P} {TOK} get_summary '{{}}' '{{}}'", f"{P} {TOK} tools\nls",
    f"{P} {TOK} get_summary \"{{}}\"", f"/usr/bin/env {P} {TOK} tools", f"{P} {TOK} get_summary '{{}}\n",
])
def test_everything_else_is_refused_without_execution(calls, command):
    text, is_error = shell_mod.Shell(TOK, P, "/tmp/x.sock").run(command)
    assert is_error and not calls


def test_foreign_token_and_unclosed_quote_answer_like_before(calls):
    sh = shell_mod.Shell(TOK, P, "/tmp/x.sock")
    assert "Неизвестный токен" in sh.run(f"{P} {OTHER} tools")[0]
    assert "unmatched" in sh.run(f"{P} {TOK} get_summary '{{}}")[0]
    assert not calls


def test_dead_daemon_is_an_infrastructure_error(tmp_path):
    with pytest.raises(shell_mod.DaemonDown):
        shell_mod.Shell(TOK, P, str(tmp_path / "no.sock")).run(f"{P} {TOK} tools")
