"""Точный солвер B: крошечные экземпляры с известным оптимумом, эвристика, сверка с литературой."""

import tempfile
import unittest
from pathlib import Path

from dtllm.tasks.salbp.canon.load import Instance, load_instance
from dtllm.tasks.salbp.exact.cpsat import solve
from dtllm.tasks.salbp.exact.heuristic import best_heuristic, station_oriented
from dtllm.tasks.salbp.model.evaluate import evaluate
from dtllm.tasks.salbp.paths import CANON_B_DIR
from dtllm.tasks.salbp.reference.compare import classify
from dtllm.tasks.salbp.reference.tables import LitRow, scholl_reference, scholl_rows

TOY = Instance("toy", "s", "toy", 10, (6, 4, 5, 5), ((1, 3), (2, 3), (3, 4)))  # оптимум 2
CHAIN = Instance("chain", "s", "chain", 10, (6, 6, 6), ((1, 2), (2, 3)))  # оптимум 3
# упаковка без предшествования: 7 3 | 6 4 | 5 5 | 9 1 -> оптимум 4, LB1 = 4; эвристика по убыванию может дать 5
PACK = Instance("pack", "s", "pack", 10, (7, 6, 5, 9, 5, 4, 3, 1), ())
# нижние границы не дают оптимума: 6 6 4 4 3 3 -> сумма 26, c 10, LB1 = 3, нужно 3 станции: 6+4, 6+4, 3+3 -> 3
TRICKY = Instance("tricky", "s", "tricky", 10, (6, 6, 4, 4, 3, 3), ())
# три задачи по 7 не помещаются парой, 1 добавляется к любой из них: оптимум 3 (LB2 = 3)
SEVENS = Instance("sevens", "s", "sevens", 10, (7, 7, 7, 1), ())


class ExactToyTests(unittest.TestCase):
    def test_known_optima(self):
        for inst, opt in [(TOY, 2), (CHAIN, 3), (PACK, 4), (TRICKY, 3), (SEVENS, 3)]:
            with self.subTest(inst=inst.instance_id):
                r = solve(inst, time_limit=10)
                self.assertEqual(r.status, "OPTIMAL")
                self.assertEqual(r.n_stations, opt)
                self.assertTrue(evaluate(inst, r.assignment).feasible)
                self.assertEqual(evaluate(inst, r.assignment).n_stations, opt)

    def test_to_dict_has_solution_and_provenance(self):
        d = solve(TOY, time_limit=10).to_dict()
        self.assertEqual(len(d["assignment"]), 4)
        self.assertIn("solver_version", d)
        self.assertEqual(len(d["snapshot_date"]), 10)

    def test_heuristic_feasible(self):
        for inst in (TOY, CHAIN, PACK):
            a, rule = best_heuristic(inst)
            self.assertTrue(evaluate(inst, a).feasible, rule)
            self.assertTrue(evaluate(inst, station_oriented(inst, "longest_time")).feasible)

    def test_task_longer_than_cycle(self):
        with self.assertRaises(ValueError):
            solve(Instance("bad", "s", "bad", 5, (6,), ()))


class CompareTests(unittest.TestCase):
    def test_classify(self):
        lit = LitRow("x", 5, 5, True)
        self.assertEqual(classify(lit, "OPTIMAL", 5, 5), "equal")
        self.assertEqual(classify(lit, "OPTIMAL", 4, 4), "conflict")
        self.assertEqual(classify(lit, "FEASIBLE", 4, 5), "consistent")
        self.assertEqual(classify(LitRow("x", 32, 33, False), "OPTIMAL", 33, 33), "improved_gap")
        self.assertEqual(classify(LitRow("x", 32, 33, False), "FEASIBLE", 34, 35), "conflict")
        self.assertEqual(classify(None, "OPTIMAL", 5, 5), "no_literature")


class LiteratureTableTests(unittest.TestCase):
    def test_table_shape(self):
        try:
            rows = scholl_rows()
        except FileNotFoundError:
            self.skipTest("нет данных Scholl")
        self.assertEqual(len(rows), 269)
        ref = scholl_reference()
        self.assertEqual(sum(1 for r in ref.values() if r.proven), 268)
        wee = ref["wee_mag_c47"]
        self.assertEqual((wee.lb, wee.ub, wee.optimum), (32, 33, None))
        self.assertEqual(ref["jackson_c10"].optimum, 5)

    def test_solver_matches_literature_on_small_canon(self):
        try:
            ref = scholl_reference()
        except FileNotFoundError:
            self.skipTest("нет данных Scholl")
        for iid in ("jackson_c10", "mertens_c6", "mitchell_c14"):
            p = CANON_B_DIR / "scholl1993" / f"{iid}.yaml"
            if not p.exists():
                self.skipTest("канон B не построен (canon.convert)")
            r = solve(load_instance(p), time_limit=20)
            self.assertEqual(r.status, "OPTIMAL")
            self.assertEqual(r.n_stations, ref[iid].optimum, iid)


if __name__ == "__main__":
    unittest.main()
