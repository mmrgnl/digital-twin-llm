import unittest
from importlib.util import find_spec
from itertools import product
from math import sqrt
from pathlib import Path
from unittest.mock import patch

from digital_twin_llm.tasks.gsm.canon import case_from_document, load_case
from digital_twin_llm.tasks.gsm.gsm import evaluate

TOY = Path(__file__).resolve().parents[3] / "canon" / "toy"


@unittest.skipUnless(find_spec("scipy"), "Для тестов солвера нужен --extra solver.")
class ReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        from digital_twin_llm.tasks.gsm import reference

        self.reference = reference
        self.limits = reference.ReferenceLimits()

    def test_matches_independent_enumeration(self) -> None:
        case = load_case(TOY / "warehouse-shop.yaml")
        # Допустимые пары на двух стадиях перечислены вручную, без вызова оценщика.
        costs = [sqrt(4 - s) + 3 * sqrt(1 + si) for s, si in product(range(5), repeat=2) if s <= si]
        result = self.reference.solve_reference(case, self.limits)
        self.assertEqual(result.status, "OPTIMAL")
        self.assertAlmostEqual(result.cost, min(costs))
        self.assertAlmostEqual(result.lower_bound, min(costs))
        self.assertTrue(evaluate(case, result.candidate).feasible)

    def test_multiple_optimal_plans(self) -> None:
        case = case_from_document({
            "schema_version": 1,
            "case_id": "two_optima",
            "source": "Ручной пример",
            "time_unit": "day",
            "stages": [
                {"id": "A", "processing_time": 1, "inventory_cost_coefficient": 1},
                {"id": "B", "processing_time": 0, "inventory_cost_coefficient": 1,
                 "max_outbound_service_time": 0},
            ],
            "edges": [{"source": "A", "target": "B"}],
        })
        # (S_A, SI_B) = (0,0) или (1,1) дают 1, а (0,1) даёт 2.
        result = self.reference.solve_reference(case, self.limits)
        self.assertEqual((result.status, result.cost), ("OPTIMAL", 1.0))
        self.assertIn((result.candidate.stages["A"].s, result.candidate.stages["B"].si), {(0, 0), (1, 1)})

    def test_fractional_offset_grid_and_exact_boundary(self) -> None:
        case = case_from_document({
            "schema_version": 1,
            "case_id": "fractional",
            "source": "Ручной пример",
            "time_unit": "day",
            "stages": [
                {"id": "A", "processing_time": 1.2, "inventory_cost_coefficient": 1,
                 "max_net_lead_time": 0.2},
            ],
            "edges": [],
        })
        # S=1 — единственно возможный целый срок. N=1,2−1=0,2 ровно на границе.
        result = self.reference.solve_reference(case, self.limits)
        self.assertEqual(result.status, "OPTIMAL")
        self.assertEqual(result.candidate.stages["A"].s, 1)
        self.assertAlmostEqual(result.cost, sqrt(0.2))
        self.assertEqual(result.choice_count, 1)

    def test_rejects_resource_limit_without_cutting_domain(self) -> None:
        case = load_case(TOY / "warehouse-shop.yaml")
        limits = self.reference.ReferenceLimits(max_choices=9)
        result = self.reference.solve_reference(case, limits)
        self.assertEqual(result.status, "NOT_SOLVED")
        self.assertEqual(result.choice_count, 10)
        self.assertIsNone(result.candidate)
        self.assertIsNone(result.lower_bound)

    def test_expired_limit_distinguishes_incumbent_and_no_plan(self) -> None:
        from scipy.optimize import OptimizeResult

        case = load_case(TOY / "warehouse-shop.yaml")
        limits = self.reference.ReferenceLimits(time_limit_seconds=0)
        with patch.object(self.reference, "milp", return_value=OptimizeResult(
            status=1, message="Time limit", x=[0.0, 0.0, 0.0, 0.0], fun=5.0, mip_dual_bound=4.0,
        )):
            result = self.reference.solve_reference(case, limits)
        self.assertEqual(result.status, "BKS")
        self.assertAlmostEqual(result.relative_gap, 0.2)
        with patch.object(self.reference, "milp", return_value=OptimizeResult(
            status=1, message="Time limit", x=None, fun=None, mip_dual_bound=None,
        )):
            result = self.reference.solve_reference(case, limits)
        self.assertEqual(result.status, "NO_SOLUTION")
        self.assertIsNone(result.candidate)

    def test_rejects_solver_plan_with_invalid_edge(self) -> None:
        from scipy.optimize import OptimizeResult

        case = load_case(TOY / "warehouse-shop.yaml")
        with patch.object(self.reference, "milp", return_value=OptimizeResult(
            status=0, message="Optimal", x=[0.0, 3.0, 4.0, 0.0], fun=6.0, mip_dual_bound=6.0,
        )):
            result = self.reference.solve_reference(case, self.limits)
        self.assertEqual(result.status, "FAILED")
        self.assertIsNone(result.candidate)
        self.assertIsNone(result.lower_bound)
