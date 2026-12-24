"""Открытая проверка MCP-стенда на цепи Willems №01 без LLM."""

from pathlib import Path

from dtllm.tasks.gsm.baselines import common_start
from dtllm.tasks.gsm.canon.load import load_chain_file
from dtllm.tasks.gsm.mcp_env import gsm_mcp_environment


def main() -> None:
    canon = Path(__file__).resolve().parents[2] / "canon" / "A" / "chain_01.yaml"
    chain = load_chain_file(canon)
    start = common_start(chain, "corrected")

    with gsm_mcp_environment(canon, model="corrected", budget=2) as env:
        summary = env.call("get_summary", {})
        if summary["n_stages"] != len(chain.stages):
            raise RuntimeError("Сводка MCP не совпадает с каноном.")
        print(f"Цепь 01: стадий — {summary['n_stages']}.")

        valid = env.call("evaluate", start)
        if not valid["feasible"] or valid["budget_remaining"] != 1:
            raise RuntimeError("Допустимый план не принят или не списана оценка.")
        print(f"Допустимый план: стоимость {valid['cost']:.2f}; осталось оценок: 1.")

        invalid = env.call("evaluate_patch", {"changes": {chain.stages[0].id: {"S": -1}}})
        if invalid["feasible"] or invalid["budget_remaining"] != 0:
            raise RuntimeError("Недопустимый план не отклонён или не списана оценка.")
        print("Недопустимая правка отклонена; осталось оценок: 0.")

        solution_id = valid["solution_id"]
        result = env.call("finish", {"solution_id": solution_id})
        if result["submitted"] != solution_id or result["episode"] != "closed":
            raise RuntimeError("Эпизод не завершён с допустимым планом.")
        print(f"Принято решение {solution_id}; эпизод закрыт.")


if __name__ == "__main__":
    main()
