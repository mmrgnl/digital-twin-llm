"""Сквозной прогон через подставной API: prepare -> runs_api -> audit -> collect -> baselines -> analysis_report."""

import json
from pathlib import Path

import pytest

from dtllm.runs_api import cli
from dtllm.runs_api.runner import STATE_NAME

from .fake_api import FakeApi, default_agent

KEY = "sk-test-SECRET-0123456789"
LABEL = "kimi-k2.5"


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("FAKE_KEY", KEY)


def run_api(family, run_id, api, provider, *extra, derived, closed, label=LABEL):
    url = api.url + ("/v1" if provider == "openai" else "")
    return cli.main(["--family", family, "--run-id", run_id, "--agent-model", label, "--model", "some/model",
                     "--provider", provider, "--base-url", url, "--key-env", "FAKE_KEY", "--parallel", "2",
                     "--retry-delay", "0", *extra], derived=derived, closed=closed)


def no_key_anywhere(capsys, *roots):
    out = capsys.readouterr()
    assert KEY not in out.out and KEY not in out.err
    for root in roots:
        for p in Path(root).rglob("*"):
            if p.is_file() and not p.is_symlink():
                assert KEY.encode() not in p.read_bytes(), p


def check_pipeline_records(rows, stats):
    assert all(r["valid"] and r["audit_category"] == "ok" and r["finished"] for r in rows)
    assert {r["method"] for r in rows} == {f"agent_V3_{LABEL}"}
    assert all(s["input"] > 0 and s["output"] > 0 and s["bash_calls"] >= 3 for s in stats.values())


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_ihtc_test_part(provider, tmp_path, daemon, capsys):
    from dtllm.tasks.ihtc import analysis_report
    from dtllm.tasks.ihtc.runs import audit, baselines, collect, episode_stats, plan, prepare
    from tests.tasks.ihtc.world import build_world

    world = build_world(tmp_path / "w")
    ctx = world.ctx
    p = plan.parse_plan(f"version: 1\ntemplate: agent_shell_c1\nitems:\n  - {{name: t, part: test, agent_models: [{LABEL}], "
                        "repeats: 1, budget_k: 4, baselines: {methods: [random_greedy, local_search], seeds: 2}}\n")
    prepare.prepare(p, "r1", ctx=ctx, socket=daemon, lazy=True)
    closed = ctx.layout.closed
    with FakeApi() as api:
        api.faults = [429, 500]
        assert run_api("ihtc", "r1", api, provider, derived=ctx.derived, closed=closed) == 0
        assert api.requests[0]["body"]["messages"][0]["content"].count("/private/tmp/dtllm-agent/epc ") >= 2
    transcripts = closed / "runs" / "r1" / "transcripts"
    assert len(list(transcripts.glob("agent-*.jsonl"))) == 3
    assert not (ctx.run_dir("r1") / "transcripts").exists()
    report = audit.audit(transcripts, "r1", ctx=ctx, call_prefix="/private/tmp/dtllm-agent/epc")
    assert report["counts"]["ok"] == 3 and not report["episodes_without_transcript"]
    collect.collect("r1", ctx=ctx)
    stats, _ = episode_stats.build_stats("r1", transcripts, ctx=ctx)
    tune = tmp_path / "tune"
    tune.mkdir()
    (tune / "selected.json").write_text(json.dumps({"K": 4, "best_method": "local_search", "selected": {
        "random_greedy": {"params": {"skip_prob": 0.2, "mandatory_first": True}},
        "local_search": {"params": {"sample": 1, "sideways": True}}}}))
    baselines.run_baselines(p, "r1", ctx=ctx, tune_dir=tune)
    analysis_report.analyze_dir("r1", ctx)
    assert LABEL in (closed / "runs" / "r1" / "analysis.md").read_text(encoding="utf-8")
    rows = [json.loads(x) for x in (closed / "runs" / "r1" / "records.jsonl").read_text().splitlines()]
    check_pipeline_records(rows, stats)
    model = transcripts.glob("agent-*.jsonl").__next__().read_text()
    assert '"model": "some/model-v1"' in model
    no_key_anywhere(capsys, ctx.derived, closed)


def test_salbp_full_pipeline(tmp_path, daemon, capsys):
    from dtllm.tasks.salbp import analysis_report
    from dtllm.tasks.salbp.runs import audit, baselines, collect, episode_stats, plan, prepare
    from tests.tasks.salbp.world import build_world

    ctx = build_world(tmp_path / "w").ctx
    p = plan.parse_plan(f"version: 1\nitems:\n  - {{name: t, part: test, agent_models: [{LABEL}], variants: [V3], "
                        "repeats: 1, budget_k: 4, baselines: {methods: [priority_rules, local_search], seeds: 2}}\n")
    prepare.prepare(p, "r1", ctx=ctx, socket=daemon, lazy=True)
    with FakeApi() as api:
        assert run_api("salbp", "r1", api, "openai", derived=ctx.derived, closed=ctx.layout.closed) == 0
    data = ctx.layout.closed / "runs" / "r1"
    report = audit.audit(data / "transcripts", "r1", ctx=ctx, call_prefix="/private/tmp/dtllm-agent/ep")
    assert report["counts"]["ok"] == report["counts"]["episodes_matched"] > 0
    collect.collect("r1", ctx=ctx)
    stats, _ = episode_stats.build_stats("r1", data / "transcripts", ctx=ctx)
    baselines.run_baselines(p, "r1", ctx=ctx)
    rows = [json.loads(x) for x in (data / "records.jsonl").read_text().splitlines()]
    check_pipeline_records(rows, stats)
    analysis_report.analyze_dir("r1", ctx, baseline="local_search")
    assert LABEL in (data / "analysis.md").read_text(encoding="utf-8")
    no_key_anywhere(capsys, ctx.derived, ctx.layout.closed)


def test_gsm_full_pipeline_on_open_tasks(tmp_path, daemon, capsys):
    from dtllm.tasks.gsm.analysis_report import analyze_dir
    from dtllm.tasks.gsm.paths import DERIVED_DIR
    from dtllm.tasks.gsm.runs import audit, baselines, collect, episode_stats, plan, prepare
    from dtllm.tasks.gsm.split.layout import Layout

    if not (DERIVED_DIR / "reference" / "A" / "exact").exists():
        pytest.skip("нет derived")
    derived = tmp_path / "derived"
    derived.mkdir()
    for name in ("reference", "canon"):
        (derived / name).symlink_to(DERIVED_DIR / name)
    layout = Layout(derived, tmp_path / "closed")
    p = plan.parse_plan(f"version: 1\nitems:\n  - {{name: t, part: tune, units: ['01', '03'], variants: [V3], "
                        f"agent_models: [{LABEL}], repeats: 1, budget_k: 5, "
                        "baselines: {methods: [coordinate_descent], seeds: 1}}\n")
    prepare.prepare(p, "r1", layout=layout, socket=daemon, lazy=True)
    with FakeApi() as api:
        assert run_api("gsm", "r1", api, "anthropic", derived=derived, closed=layout.closed) == 0
    run_dir = derived / "experiments" / "gsm" / "r1"
    report = audit.audit(run_dir / "transcripts", "r1", layout=layout, call_prefix="/private/tmp/dtllm-agent/ep")
    assert report["counts"]["ok"] == 3
    collect.collect("r1", layout=layout)
    stats, _ = episode_stats.build_stats("r1", run_dir / "transcripts", layout=layout)
    baselines.run_baselines(p, "r1", layout=layout)
    rows = collect.load_records(run_dir)
    check_pipeline_records(rows, stats)
    analyze_dir("r1", layout)
    assert LABEL in (run_dir / "analysis.md").read_text(encoding="utf-8")
    no_key_anywhere(capsys, run_dir)


# ---------- посторонние команды, повторы, продолжение ----------

def ihtc_run(tmp_path, daemon, run_id="r1", models=LABEL):
    from dtllm.tasks.ihtc.runs import plan, prepare
    from tests.tasks.ihtc.world import build_world

    ctx = build_world(tmp_path / "w").ctx
    p = plan.parse_plan(f"version: 1\nitems:\n  - {{name: t, part: tune, agent_models: [{models}], budget_k: 4}}\n")
    manifest = prepare.prepare(p, run_id, ctx=ctx, socket=daemon, lazy=True)
    return ctx, manifest, ctx.run_dir(run_id)


def state(run_dir):
    return json.loads((run_dir / "transcripts" / STATE_NAME).read_text())["episodes"]


def test_rogue_commands_are_refused_and_audited(tmp_path, daemon):
    from dtllm.tasks.ihtc.runs import audit

    ctx, manifest, run_dir = ihtc_run(tmp_path, daemon)
    tokens = [e["token"] for e in manifest["episodes"]]
    marker = tmp_path / "executed"

    def rogue(prompt, results):
        call = prompt.split("<имя_инструмента>")[0].rsplit("\n", 1)[-1].strip()
        own = next(t for t in tokens if t in call)
        foreign = next(t for t in tokens if t != own)
        steps = [[("shell", {"command": f"touch {marker}"})],
                 [("shell", {"command": f"{call.replace(own, foreign)} tools"})],
                 [("get_problem", {})],
                 [("shell", {"cmd": "ls"})]]
        if len(results) < len(steps):
            return steps[len(results)]
        assert all(("Отказано" in r) or ("Неизвестный токен" in r) or ("Нет такого" in r) or ("command" in r)
                   for r in results)
        return "всё"

    with FakeApi(rogue) as api:
        assert run_api("ihtc", "r1", api, "openai", derived=ctx.derived, closed=ctx.layout.closed) == 0
    assert not marker.exists()
    assert all(r["calls"] == 0 and r["status"] == "done" for r in state(run_dir).values())
    report = audit.audit(run_dir / "transcripts", "r1", ctx=ctx, call_prefix="/private/tmp/dtllm-agent/epc")
    assert set(report["invalid_tokens"]) == set(tokens)
    kinds = {v["category"] for vs in report["invalid_tokens"].values() for v in vs}
    assert {"foreign_token", "tool:get_problem", "other_command"} <= kinds


def test_api_failure_without_calls_is_retried_three_times_and_resumed(tmp_path, daemon, capsys):
    ctx, manifest, run_dir = ihtc_run(tmp_path, daemon)
    n = len(manifest["episodes"])
    with FakeApi() as api:
        api.faults = [500] * 1000
        kw = dict(derived=ctx.derived, closed=ctx.layout.closed)
        assert run_api("ihtc", "r1", api, "openai", "--retries", "2", "--episodes", "ep0001", **kw) == 1
        assert state(run_dir)["ep0001"]["attempts"] == 3 and len(api.requests) == 6
        assert len(list((run_dir / "transcripts").glob("failed-agent-ep0001-*.jsonl"))) == 3
        assert not list((run_dir / "transcripts").glob("agent-*.jsonl"))
        api.faults = []
        assert run_api("ihtc", "r1", api, "openai", **kw) == 1            # без --resume отказ
        assert run_api("ihtc", "r1", api, "openai", "--resume", **kw) == 0
    done = state(run_dir)
    assert done["ep0001"]["status"] == "api_error"                        # три попытки исчерпаны
    assert sum(r["status"] == "done" for r in done.values()) == n - 1
    no_key_anywhere(capsys, run_dir)


def test_episode_with_calls_is_never_repeated(tmp_path, daemon):
    ctx, _, run_dir = ihtc_run(tmp_path, daemon)

    with FakeApi() as api:
        def fail_after_first_call(prompt, results):
            if len(results) == 1:          # вызов tools не считается вызовом сервера, get_problem считается
                return default_agent(prompt, results)
            if len(results) == 2:
                api.faults = [500] * 2
            return default_agent(prompt, results)

        api.agent = fail_after_first_call
        kw = dict(derived=ctx.derived, closed=ctx.layout.closed)
        extra = ("--retries", "2", "--episodes", "ep0001")
        assert run_api("ihtc", "r1", api, "openai", *extra, **kw) == 1
        record = state(run_dir)["ep0001"]
        assert record["status"] == "api_error" and record["attempts"] == 1 and record["calls"] > 0
        before = len(api.requests)
        assert run_api("ihtc", "r1", api, "openai", *extra, "--resume", **kw) == 0
        assert len(api.requests) == before
    assert len(list((run_dir / "transcripts").glob("agent-ep0001-*.jsonl"))) == 1


def test_wrong_key_stops_without_spending_attempts(tmp_path, daemon, capsys):
    ctx, _, run_dir = ihtc_run(tmp_path, daemon)
    kw = dict(derived=ctx.derived, closed=ctx.layout.closed)
    with FakeApi() as api:
        api.faults = [401] * 10
        assert run_api("ihtc", "r1", api, "anthropic", "--parallel", "1", **kw) == 1
        assert len(api.requests) == 1
        assert all(r["attempts"] == 0 for r in state(run_dir).values())
        api.faults = []
        assert run_api("ihtc", "r1", api, "anthropic", "--resume", **kw) == 0
    assert all(r["status"] == "done" for r in state(run_dir).values())
    no_key_anywhere(capsys, run_dir)


def test_labels_settings_and_prompt_hash_are_guarded(tmp_path, daemon, capsys):
    ctx, _, run_dir = ihtc_run(tmp_path, daemon)
    kw = dict(derived=ctx.derived, closed=ctx.layout.closed)
    with FakeApi() as api:
        assert run_api("ihtc", "r1", api, "openai", label="kimi_k2", **kw) == 1
        assert run_api("ihtc", "r1", api, "openai", label="other", **kw) == 1
        assert run_api("ihtc", "r1", api, "openai", **kw) == 0
        assert run_api("ihtc", "r1", api, "anthropic", "--resume", **kw) == 1   # метку не смешивать
        head = json.loads((run_dir / "episodes.json").read_text())
        head["prompt_sha256"] = "0" * 64
        (run_dir / "episodes.json").write_text(json.dumps(head))
        assert run_api("ihtc", "r1", api, "openai", "--resume", **kw) == 1
    assert "шаблон промпта" in capsys.readouterr().err


# ---------- некорректные ответы модели и сервиса, исправление настроек ----------

def test_bad_characters_in_commands_are_refused_and_audit_still_works(tmp_path, daemon):
    from dtllm.tasks.ihtc.runs import audit

    ctx, manifest, run_dir = ihtc_run(tmp_path, daemon)

    def weird(prompt, results):
        call = prompt.split("<имя_инструмента>")[0].rsplit("\n", 1)[-1].strip()
        commands = [f"{call} get_problem '{{\"a\":\"\x00\"}}'", f"{call} get_problem '{{\"a\":\"\udcff\"}}'",
                    "x" * 200_000]
        if len(results) < len(commands):
            return [("shell", {"command": commands[len(results)]})]
        assert all("Отказано" in r for r in results)
        return "всё \udcff"

    with FakeApi(weird) as api:
        _ascii_replies(api)            # суррогат доходит до клиента только в виде \udcff
        assert run_api("ihtc", "r1", api, "openai", derived=ctx.derived, closed=ctx.layout.closed) == 0
    assert all(r["status"] == "done" and r["calls"] == 0 for r in state(run_dir).values())
    report = audit.audit(run_dir / "transcripts", "r1", ctx=ctx, call_prefix="/private/tmp/dtllm-agent/epc")
    assert len(report["transcripts"]) == len(manifest["episodes"])


def _ascii_replies(api):
    """Ответы подставного сервера в чистом ASCII (иначе он сам не может отправить суррогат)."""
    handler = api.server.RequestHandlerClass

    def send(self, code, body, headers=None):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    handler._send = send


@pytest.mark.parametrize("payload", [{"choices": [None]}, {"choices": [{"message": {"tool_calls": ["x"]}}]},
                                     ["x"], {"choices": [{"message": {}}], "usage": {"prompt_tokens": "?"}}])
def test_malformed_response_fails_the_episode_not_the_run(tmp_path, daemon, payload):
    ctx, manifest, run_dir = ihtc_run(tmp_path, daemon)
    with FakeApi() as api:
        handler = api.server.RequestHandlerClass
        good = handler._send
        first = manifest["episodes"][0]["token"]

        def send(self, code, body, headers=None):
            if first in api.requests[-1]["body"]["messages"][0]["content"]:
                body = payload
            good(self, code, body, headers)

        handler._send = send
        assert run_api("ihtc", "r1", api, "openai", "--parallel", "1", derived=ctx.derived,
                       closed=ctx.layout.closed) == 1
    done = state(run_dir)
    assert done["ep0001"]["status"] == "api_error" and done["ep0001"]["attempts"] == 3
    assert [r["status"] for n, r in done.items() if n != "ep0001"] == ["done"] * (len(manifest["episodes"]) - 1)
    assert not list((run_dir / "transcripts").glob("agent-ep0001-*.jsonl"))


def test_unexpected_exception_is_confined_to_its_episode(tmp_path, daemon, monkeypatch):
    from dtllm.runs_api import runner

    ctx, manifest, run_dir = ihtc_run(tmp_path, daemon)
    real = runner.run_episode
    first = manifest["episodes"][0]["token"]

    def broken(prompt, *args):
        if first in prompt:
            raise RecursionError("глубокий JSON")
        return real(prompt, *args)

    monkeypatch.setattr(runner, "run_episode", broken)
    with FakeApi() as api:
        assert run_api("ihtc", "r1", api, "openai", derived=ctx.derived, closed=ctx.layout.closed) == 1
    done = state(run_dir)
    assert done["ep0001"]["status"] == "infra_error" and done["ep0001"]["attempts"] == 3
    assert sum(r["status"] == "done" for r in done.values()) == len(manifest["episodes"]) - 1


def test_address_can_be_fixed_until_something_is_played(tmp_path, daemon, capsys):
    ctx, manifest, run_dir = ihtc_run(tmp_path, daemon)
    kw = dict(derived=ctx.derived, closed=ctx.layout.closed)
    with FakeApi() as wrong:
        wrong.faults = [404] * 10
        assert run_api("ihtc", "r1", wrong, "openai", "--parallel", "1", **kw) == 1
        with FakeApi() as right:                    # другой порт = другой base_url
            assert run_api("ihtc", "r1", right, "openai", "--resume", **kw) == 0
        assert run_api("ihtc", "r1", wrong, "openai", "--resume", **kw) == 1
    assert "с другими настройками" in capsys.readouterr().err
    assert all(r["status"] == "done" for r in state(run_dir).values())


def test_leftover_transcript_of_a_killed_attempt_is_set_aside(tmp_path, daemon):
    ctx, _, run_dir = ihtc_run(tmp_path, daemon)
    transcripts = run_dir / "transcripts"
    transcripts.mkdir()
    (transcripts / "agent-ep0001-1.jsonl").write_text("{}\n")
    (transcripts / STATE_NAME).write_text(json.dumps(
        {"models": {}, "episodes": {"ep0001": {"status": "running", "attempts": 1}}}))
    with FakeApi() as api:
        assert run_api("ihtc", "r1", api, "openai", "--resume", "--episodes", "ep0001", derived=ctx.derived,
                       closed=ctx.layout.closed) == 0
    assert [p.name for p in transcripts.glob("agent-*.jsonl")] == ["agent-ep0001-2.jsonl"]
    assert (transcripts / "failed-agent-ep0001-1.jsonl").exists()
