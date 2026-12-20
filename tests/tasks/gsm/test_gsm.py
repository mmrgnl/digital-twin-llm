import unittest
from itertools import product
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

from digital_twin_llm.tasks.gsm.canon import candidate_from_document, case_from_document, load_candidate, load_case
from digital_twin_llm.tasks.gsm.gsm import Candidate, ServiceTimes, evaluate
from digital_twin_llm.tasks.gsm.willems import SourceStage, moncayo_case_document

TOY = Path(__file__).resolve().parents[3] / "canon" / "toy"


class ToyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = load_case(TOY / "warehouse-shop.yaml")

    def test_published_toy_candidates(self) -> None:
        for suffix, cost in (("start", 5), ("delayed", 3 * sqrt(5))):
            with self.subTest(candidate=suffix):
                result = evaluate(self.case, load_candidate(TOY / f"warehouse-shop-{suffix}.yaml"))
                self.assertTrue(result.feasible)
                self.assertAlmostEqual(result.cost, cost)
        bad = evaluate(self.case, load_candidate(TOY / "warehouse-shop-invalid.yaml"))
        self.assertFalse(bad.feasible)
        self.assertIsNone(bad.cost)
        self.assertEqual([(v.code, v.stages) for v in bad.violations], [
            ("edge_service_time", ("warehouse", "shop")),
        ])

    def test_independent_exhaustive_check(self) -> None:
        # Корень SI=0, клиент S=0. Вручную остаются 0 ≤ S_warehouse ≤ SI_shop ≤ 4.
        expected = {
            (out, incoming): sqrt(4 - out) + 3 * sqrt(1 + incoming)
            for incoming in range(5)
            for out in range(incoming + 1)
        }
        actual = {}
        for out, incoming in product(range(5), repeat=2):
            result = evaluate(self.case, Candidate(self.case.id, {
                "warehouse": ServiceTimes(0, out),
                "shop": ServiceTimes(incoming, 0),
            }))
            self.assertEqual(result.feasible, (out, incoming) in expected)
            if result.feasible:
                self.assertAlmostEqual(result.cost, expected[out, incoming])
                actual[out, incoming] = result.cost
        self.assertEqual(len(actual), 15)
        self.assertEqual(min(actual.values()), 5)

    def test_wrong_case_missing_stage_and_invalid_times(self) -> None:
        checks = (
            (Candidate("another_case", {}), "wrong_case"),
            (Candidate(self.case.id, {"other": ServiceTimes(0, 0)}), "missing_stages"),
            (Candidate(self.case.id, {"warehouse": ServiceTimes(True, 0)}), "invalid_time"),
            (Candidate(self.case.id, {"warehouse": ServiceTimes(1, 0)}), "root_si"),
            (Candidate(self.case.id, {"shop": ServiceTimes(0, 2)}), "customer_limit"),
        )
        for candidate, code in checks:
            with self.subTest(code=code):
                result = evaluate(self.case, candidate)
                self.assertFalse(result.feasible)
                self.assertIsNone(result.cost)
                self.assertIn(code, {violation.code for violation in result.violations})


class CanonTests(unittest.TestCase):
    def test_duplicate_yaml_key_is_not_silently_overwritten(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.yaml"
            path.write_text("stages: {warehouse: {si: 0, si: 1, s: 0}}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "уникальный строковый ключ"):
                load_candidate(path)

    def test_graph_and_numeric_validation(self) -> None:
        warehouse = {"id": "warehouse", "processing_time": 4, "inventory_cost_coefficient": 1}
        shop = {"id": "shop", "processing_time": 1, "inventory_cost_coefficient": 3}
        edge = {"source": "warehouse", "target": "shop"}
        valid = {
            "schema_version": 1,
            "case_id": "test",
            "source": "Ручной тест",
            "time_unit": "day",
            "stages": [warehouse, shop],
            "edges": [edge],
        }
        failures = (
            ({"stages": [warehouse, warehouse]}, "Повтор ID"),
            ({"edges": [edge, edge]}, "Повтор ребра"),
            ({"edges": [{"source": "unknown", "target": "shop"}]}, "неизвестную стадию"),
            ({"edges": [edge, {"source": "shop", "target": "warehouse"}]}, "цикл"),
            ({"stages": [{**warehouse, "processing_time": -1}, shop]}, "minimum"),
            ({"stages": [{**warehouse, "inventory_cost_coefficient": float("nan")}, shop]}, "конечное"),
        )
        for changes, error in failures:
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    case_from_document({**valid, **changes})

    def test_fractional_instance_does_not_make_levers_fractional(self) -> None:
        with self.assertRaisesRegex(ValueError, "integer"):
            candidate_from_document({
                "schema_version": 1,
                "case_id": "test",
                "stages": {"stage": {"si": 0, "s": 0.1}},
            })

    def test_numeric_json_export_round_trips_and_rejects_duplicate_keys(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            path.write_text(
                '{"schema_version":1,"case_id":"test","source":"test","time_unit":"day","edges":[],'
                '"stages":[{"id":"s","processing_time":1.2,"inventory_cost_coefficient":1e-8}]}',
                encoding="utf-8",
            )
            self.assertEqual(load_case(path).stages[0].inventory_cost_coefficient, 1e-8)
            path.write_text('{"schema_version":1,"schema_version":2}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "повторяющиеся ключи"):
                load_case(path)


class GraphTests(unittest.TestCase):
    def test_fork_with_two_customer_limits(self) -> None:
        case = case_from_document({
            "schema_version": 1,
            "case_id": "fork",
            "source": "Ручной тест",
            "time_unit": "day",
            "stages": [
                {"id": "shop_b", "processing_time": 3, "inventory_cost_coefficient": 4,
                 "max_outbound_service_time": 4},
                {"id": "warehouse", "processing_time": 2, "inventory_cost_coefficient": 1},
                {"id": "shop_a", "processing_time": 1, "inventory_cost_coefficient": 2,
                 "max_outbound_service_time": 0},
            ],
            "edges": [
                {"source": "warehouse", "target": "shop_b"}, {"source": "warehouse", "target": "shop_a"},
            ],
        })
        plan = {"warehouse": ServiceTimes(0, 1), "shop_a": ServiceTimes(1, 0), "shop_b": ServiceTimes(1, 4)}
        self.assertAlmostEqual(evaluate(case, Candidate(case.id, plan)).cost, 1 + 2 * sqrt(2))
        plan["shop_a"] = ServiceTimes(1, 1)
        result = evaluate(case, Candidate(case.id, plan))
        self.assertEqual([(v.code, v.stages) for v in result.violations], [
            ("customer_limit", ("shop_a",)),
        ])

    def test_diamond_and_archive_accumulation(self) -> None:
        # Разный порядок строк не меняет накопление. У D один спрос со std=3.
        document = moncayo_case_document(
            {
                "D": SourceStage(1, 4, 10, 3, 0, 0.8413447460685429),
                "B": SourceStage(2, 2, 0, 0, None, None),
                "C": SourceStage(1, 3, 0, 0, None, None),
                "A": SourceStage(4, 1, 0, 0, None, None),
            },
            (("A", "B"), ("A", "C"), ("C", "D"), ("B", "D")),
        )
        case = case_from_document(document)
        self.assertEqual(dict(case.graph.max_path_time), {"A": 4, "B": 6, "C": 5, "D": 7})
        # z≈1; в D приходят накопленные затраты 3 и 4, а от D к A идут две копии дисперсии 9.
        expected = {"A": 0.2 * sqrt(18), "B": 1.8, "C": 2.4, "D": 6.6}
        for stage in case.stages:
            with self.subTest(stage=stage.id):
                self.assertAlmostEqual(stage.inventory_cost_coefficient, expected[stage.id])

        plan = {"A": ServiceTimes(0, 0), "B": ServiceTimes(0, 2),
                "C": ServiceTimes(0, 0), "D": ServiceTimes(2, 0)}
        self.assertAlmostEqual(evaluate(case, Candidate(case.id, plan)).cost,
                               2 * expected["A"] + expected["C"] + sqrt(3) * expected["D"])
        plan["D"] = ServiceTimes(1, 0)
        result = evaluate(case, Candidate(case.id, plan))
        self.assertEqual([(v.code, v.stages) for v in result.violations], [
            ("edge_service_time", ("B", "D")),
        ])

    def test_archive_net_time_limit_is_distinct_from_nonnegativity(self) -> None:
        case = case_from_document(moncayo_case_document(
            {
                "A": SourceStage(1, 1, 0, 0, None, None),
                "B": SourceStage(2, 2, 3, 2, 0, 0.9),
            },
            (("A", "B"),),
        ))
        plan = Candidate(case.id, {"A": ServiceTimes(0, 0), "B": ServiceTimes(0, 0)})
        self.assertEqual([v.code for v in evaluate(case, plan).violations], ["net_time_bound"])
