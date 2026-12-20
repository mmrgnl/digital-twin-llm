import unittest
from math import sqrt
from pathlib import Path

from digital_twin_llm.tasks.gsm.canon import case_from_document, load_case
from digital_twin_llm.tasks.gsm.gsm import evaluate
from digital_twin_llm.tasks.gsm.search import common_start, local_search, perturb_case

TOY = Path(__file__).resolve().parents[3] / "canon" / "toy"


class PerturbTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = load_case(TOY / "warehouse-shop.yaml")

    def test_same_seed_reproduces_same_case(self) -> None:
        first = perturb_case(self.case, 7)
        second = perturb_case(self.case, 7)
        self.assertEqual(first, second)
        self.assertEqual(first.id, f"{self.case.id}-p7")

    def test_different_seeds_change_coefficients(self) -> None:
        self.assertNotEqual(
            perturb_case(self.case, 1).stages,
            perturb_case(self.case, 2).stages,
        )

    def test_perturbation_keeps_instance_evaluable_and_within_net_bound(self) -> None:
        case = case_from_document({
            "schema_version": 1,
            "case_id": "bounded",
            "source": "Ручной пример",
            "time_unit": "day",
            "stages": [
                {"id": "A", "processing_time": 2, "inventory_cost_coefficient": 1,
                 "max_net_lead_time": 2},
            ],
            "edges": [],
        })
        for seed in range(10):
            perturbed = perturb_case(case, seed)
            self.assertLessEqual(perturbed.stages[0].processing_time, 2)
            start = common_start(perturbed)
            self.assertTrue(evaluate(perturbed, start).feasible)


class CommonStartTests(unittest.TestCase):
    def test_zero_start_on_toy(self) -> None:
        case = load_case(TOY / "warehouse-shop.yaml")
        start = common_start(case)
        self.assertTrue(all(t.si == 0 and t.s == 0 for t in start.stages.values()))
        self.assertEqual(evaluate(case, start).cost, 5.0)

    def test_repair_respects_net_bound_and_propagates_along_edge(self) -> None:
        case = case_from_document({
            "schema_version": 1,
            "case_id": "repair",
            "source": "Ручной пример",
            "time_unit": "day",
            "stages": [
                {"id": "A", "processing_time": 3, "inventory_cost_coefficient": 1,
                 "max_net_lead_time": 2},
                {"id": "B", "processing_time": 1, "inventory_cost_coefficient": 1,
                 "max_outbound_service_time": 0},
            ],
            "edges": [{"source": "A", "target": "B"}],
        })
        start = common_start(case)
        self.assertEqual(start.stages["A"].s, 1)
        self.assertEqual(start.stages["B"].si, 1)
        self.assertTrue(evaluate(case, start).feasible)


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = load_case(TOY / "warehouse-shop.yaml")
        self.start = common_start(self.case)

    def test_budget_is_never_exceeded(self) -> None:
        for method in ("single", "block", "random_block"):
            result = local_search(self.case, self.start, method, budget=5)
            self.assertLessEqual(result.evaluations, 5)
            self.assertEqual(result.budget, 5)

    def test_search_never_worsens_start(self) -> None:
        for method in ("single", "block", "random_block"):
            result = local_search(self.case, self.start, method, budget=200)
            self.assertLessEqual(result.best_cost, result.start_cost)
            self.assertTrue(evaluate(self.case, result.best_candidate).feasible)

    def test_block_move_crosses_cut_where_single_move_is_stuck(self) -> None:
        case = case_from_document({
            "schema_version": 1,
            "case_id": "cut",
            "source": "Ручной пример",
            "time_unit": "day",
            "stages": [
                {"id": "A", "processing_time": 1, "inventory_cost_coefficient": 100},
                {"id": "B", "processing_time": 1, "inventory_cost_coefficient": 1,
                 "max_outbound_service_time": 0},
            ],
            "edges": [{"source": "A", "target": "B"}],
        })
        start = common_start(case)
        self.assertEqual(evaluate(case, start).cost, 101.0)
        single = local_search(case, start, "single", budget=200)
        block = local_search(case, start, "block", budget=200)
        self.assertEqual(single.best_cost, 101.0)
        self.assertAlmostEqual(block.best_cost, sqrt(2))

    def test_random_block_is_deterministic_given_seed(self) -> None:
        case = perturb_case(self.case, 3)
        start = common_start(case)
        first = local_search(case, start, "random_block", budget=100, seed=11)
        second = local_search(case, start, "random_block", budget=100, seed=11)
        self.assertEqual(first.best_cost, second.best_cost)
        self.assertEqual(first.evaluations, second.evaluations)


if __name__ == "__main__":
    unittest.main()
