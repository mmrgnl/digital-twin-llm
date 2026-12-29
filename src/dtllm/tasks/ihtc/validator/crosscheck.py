"""Сверка оценщика с официальным валидатором по всем 17 показателям.

1. Все имеющиеся решения: public (i01-i30), hidden (m01-m30), test (test01-test10), toy.
2. Случайные решения (в том числе недопустимые) на toy и small01-small09.
   Случайный генератор не назначает неработающих медсестёр: валидатор на этом падает.

    python -m dtllm.tasks.ihtc.validator.crosscheck [--random 1200] [--seed 0] [--out FILE]
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..model import Instance, Solution, evaluate
from ..model.greedy import greedy
from ..paths import DATA_C_DIR, SMALL_DIR, TOY_JSON, TOY_SOLUTION, VALIDATOR_BINARY
from .build import GUARDED_BINARY, build_guarded
from .run import run_validator

STYLES = ("chaos", "covered", "perturbed", "covered")


def existing_pairs() -> list[tuple[Path, Path]]:
    """Пары (экземпляр, решение) из data/."""
    pairs = [(TOY_JSON, TOY_SOLUTION)]
    for folder, prefix, instances in (
            ("solutions/public", "sol_", "ihtc2024_competition_instances"),
            ("solutions/hidden", "sol_", None),
            ("ihtc2024_test_solutions", "sol_", "ihtc2024_test_dataset")):
        for solution in sorted((DATA_C_DIR / folder).rglob("*.json")):
            name = solution.stem.removeprefix(prefix) + ".json"
            root = DATA_C_DIR / (instances or "ihtc2024_final_instances")
            found = sorted(p for p in root.rglob(name) if "__MACOSX" not in p.parts)
            if not found:
                raise FileNotFoundError(f"нет экземпляра {name} для {solution}")
            pairs.append((found[0], solution))
    return pairs


def random_solution(instance: Instance, rng: random.Random, style: str) -> Solution:
    """chaos: всё случайно; perturbed: порча жадного решения; covered: все палаты покрыты."""
    rooms, theaters = len(instance.room_ids), len(instance.theater_ids)
    patients = {}
    base = greedy(instance)
    if style == "perturbed":
        patients = dict(base.patients)
    for p in range(len(instance.patients)):
        if style == "perturbed" and rng.random() > 0.2:
            continue
        patients.pop(p, None)
        if rng.random() < 0.85:
            patients[p] = (rng.randrange(instance.days), rng.randrange(rooms), rng.randrange(theaters))
    nurses = []
    if style == "covered":
        for s in range(instance.shifts):
            for r in range(rooms):
                nurses.append((rng.choice(instance.available[s]), s, r))
    else:
        keep = 0.6 if style == "chaos" else 0.9
        for n, nurse in enumerate(instance.nurses):
            for s in dict.fromkeys(nurse.shifts):
                # изредка две медсестры в одной палате и смене: проверяется «последняя выигрывает»
                nurses.extend((n, s, r) for r in range(rooms) if rng.random() < keep / max(1, len(instance.available[s])))
        rng.shuffle(nurses)
        nurses.sort(key=lambda x: x[0])
    return Solution(patients, nurses)


def differences(ours, theirs: dict, skip_skill: bool = False) -> list[str]:
    """skip_skill: не сравнивать RoomSkillLevel и зависящий от него итог (см. build.py)."""
    skipped = {"RoomSkillLevel"} if skip_skill else set()
    out = [f"{k}: {ours.violations[k]} != {v}" for k, v in theirs["violations"].items() if ours.violations[k] != v]
    out += [f"{k}: {ours.costs[k]} != {v}" for k, v in theirs["costs"].items()
            if k not in skipped and ours.costs[k] != v]
    if ours.total_violations != theirs["total_violations"]:
        out.append("total_violations")
    if not skip_skill and ours.total_cost != theirs["total_cost"]:
        out.append("total_cost")
    return out


def check_pair(pair: tuple[Path, Path]) -> list[str]:
    instance = Instance(json.loads(pair[0].read_text()))
    solution = Solution.from_json(instance, json.loads(pair[1].read_text()))
    return differences(evaluate(instance, solution), run_validator(pair[0], pair[1]))


def check_random(count: int, seed: int) -> dict:
    files = [TOY_JSON, *sorted(SMALL_DIR.glob("small*.json"))]
    instances = {f: Instance(json.loads(f.read_text())) for f in files}
    cases = []
    for i in range(count):
        path = files[i % len(files)]
        rng = random.Random(f"{seed}:{i}")
        style = STYLES[(i // len(files)) % len(STYLES)]
        cases.append((path, style, random_solution(instances[path], rng, style)))

    def one(case):
        path, style, solution = case
        instance = instances[path]
        ours = evaluate(instance, solution)
        data = solution.to_json(instance)
        theirs = run_validator(path, data)
        if not ours.violations["UncoveredRoom"]:
            return ours, differences(ours, theirs)
        # непокрытые палаты: 16 показателей с официальным, все 17 с защищённой копией
        diff = differences(ours, theirs, skip_skill=True)
        diff += differences(ours, run_validator(path, data, GUARDED_BINARY))
        return ours, diff

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(one, cases))
    mismatched = [(cases[i][0].stem, cases[i][1], d) for i, (_, d) in enumerate(results) if d]
    return {
        "count": count,
        "infeasible": sum(not r[0].feasible for r in results),
        "all17_with_official": sum(r[0].violations["UncoveredRoom"] == 0 for r in results),
        "with_uncovered": sum(r[0].violations["UncoveredRoom"] > 0 for r in results),
        "nonzero": {k: sum((r[0].violations | r[0].costs)[k] > 0 for r in results)
                    for k in [*results[0][0].violations, *results[0][0].costs]},
        "mismatched": mismatched,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--random", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if not VALIDATOR_BINARY.exists():
        parser.error(f"нет бинарника {VALIDATOR_BINARY}: python -m dtllm.tasks.ihtc.validator.build")
    if not GUARDED_BINARY.exists():
        build_guarded()
    pairs = existing_pairs()
    with ThreadPoolExecutor(4) as pool:
        bad = [(p[1].name, d) for p, d in zip(pairs, pool.map(check_pair, pairs)) if d]
    report = {"existing": {"count": len(pairs), "mismatched": bad}, "random": check_random(args.random, args.seed)}
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text[:4000])
    if bad or report["random"]["mismatched"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
