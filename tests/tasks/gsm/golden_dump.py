"""Вспомогательная выгрузка ответов всех инструментов эпизода цепи (для проверки побайтной неизменности A-v1)."""

import hashlib
import json

from dtllm.tasks.gsm.baselines import common_start


def dump_answers(make_episode, chain, model: str) -> str:
    """Хэш sha256 от JSON всех ответов инструментов и списка описаний инструментов."""
    ep = make_episode(chain, model)
    out: list = [[(t.name, t.kind, t.description, t.schema) for t in ep.tool_defs]]

    def call(name, **args):
        payload, err = ep.call(name, args)
        out.append([name, args, err, payload])
        return payload

    call("get_summary")
    ids = [s.id for s in chain.stages]
    page = call("list_stages", limit=200)
    call("list_stages", only="sink", limit=5)
    call("list_stages", min_depth=1, max_depth=2, limit=5)
    for sid in ids[:30] + ids[-5:]:
        call("get_stage", id=sid)
        call("get_neighbors", id=sid)
    call("get_subgraph", id=ids[0], depth=2, limit=20)
    call("get_current", limit=10)
    call("best_so_far")
    start = common_start(chain, model)
    sol = call("evaluate", S=start["S"], SI=start["SI"])
    call("evaluate", S={}, SI={})
    call("evaluate_patch", changes={ids[0]: {"S": 0}})
    call("best_so_far")
    call("reset")
    call("submit", solution_id=sol.get("solution_id", "sol1"))
    assert page["total"] == len(ids)
    return hashlib.sha256(json.dumps(out, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()
