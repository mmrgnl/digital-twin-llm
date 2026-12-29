"""Оценщик SALBP-1 и нижние границы: ручные примеры, нарушения."""

import unittest

from dtllm.tasks.salbp.canon.load import Instance
from dtllm.tasks.salbp.model.bounds import lb1, lb2, lb3, lb_precedence, lower_bounds
from dtllm.tasks.salbp.model.evaluate import assignment_from_list, evaluate
from dtllm.tasks.salbp.model.graph import earliest_stations, latest_stations, order_strength

# Задачи 1..4, времена 6 4 5 5, такт 10, рёбра 1->3, 2->3, 3->4. LB1 = ceil(20/10) = 2.
TOY = Instance("toy_c10", "scholl1993", "toy", 10, (6, 4, 5, 5), ((1, 3), (2, 3), (3, 4)))


class EvaluateTests(unittest.TestCase):
    def test_feasible_optimal(self):
        ev = evaluate(TOY, {1: 1, 2: 1, 3: 2, 4: 2})
        self.assertTrue(ev.feasible)
        self.assertEqual((ev.n_stations, ev.loads, ev.idle_time), (2, (10, 10), 0))
        self.assertEqual(ev.smoothness, 0.0)
        self.assertEqual(ev.idle_share, 0.0)

    def test_idle_and_smoothness(self):
        ev = evaluate(TOY, assignment_from_list([1, 2, 3, 4]))
        self.assertTrue(ev.feasible)
        self.assertEqual(ev.n_stations, 4)
        self.assertEqual(ev.idle_time, 40 - 20)
        self.assertAlmostEqual(ev.smoothness, ((0) ** 2 + 2 ** 2 + 1 + 1) ** 0.5)

    def test_capacity_violation(self):
        ev = evaluate(TOY, {1: 1, 2: 1, 3: 1, 4: 2})
        self.assertFalse(ev.feasible)
        self.assertEqual([v.kind for v in ev.violations], ["capacity"])
        self.assertEqual(ev.violations[0].detail["load"], 15)

    def test_precedence_violation(self):
        ev = evaluate(TOY, {1: 2, 2: 1, 3: 1, 4: 2})
        self.assertFalse(ev.feasible)
        kinds = [v.kind for v in ev.violations]
        self.assertIn("precedence", kinds)
        pv = next(v for v in ev.violations if v.kind == "precedence")
        self.assertEqual((pv.detail["pred"], pv.detail["succ"]), (1, 3))

    def test_same_station_allowed_for_precedence(self):
        self.assertTrue(evaluate(TOY, {1: 1, 2: 1, 3: 2, 4: 2}).feasible)

    def test_missing_unknown_bad(self):
        ev = evaluate(TOY, {1: 1, 2: 1, 3: 2, 9: 1})
        self.assertEqual(sorted(v.kind for v in ev.violations), ["missing_task", "unknown_task"])
        self.assertFalse(ev.feasible)
        self.assertIsNone(ev.n_stations)
        ev = evaluate(TOY, {1: 0, 2: 1, 3: 2, 4: 2})
        self.assertEqual(ev.violations[0].kind, "bad_station")
        ev = evaluate(TOY, {1: 1.5, 2: 1, 3: 2, 4: 2})
        self.assertFalse(ev.feasible)

    def test_empty_intermediate_station_counts(self):
        ev = evaluate(TOY, {1: 1, 2: 1, 3: 3, 4: 3})
        self.assertTrue(ev.feasible)
        self.assertEqual(ev.n_stations, 3)

    def test_to_dict(self):
        d = evaluate(TOY, {1: 1, 2: 1, 3: 1, 4: 1}).to_dict()
        self.assertFalse(d["feasible"])
        self.assertEqual(d["violations"][0]["kind"], "capacity")


class BoundsTests(unittest.TestCase):
    def test_toy_bounds(self):
        self.assertEqual(lb1(TOY), 2)
        self.assertEqual(lb2(TOY), 2)  # одна задача длиннее c/2 (6) и две ровно c/2 (5, 5): 1 + ceil(2/2)
        self.assertEqual(lb_precedence(TOY), 2)

    def test_lb2_half(self):
        inst = Instance("x", "s", "x", 10, (5, 5, 5), ())
        self.assertEqual(lb2(inst), 2)  # три задачи ровно c/2: ceil(3/2)
        self.assertEqual(lb1(inst), 2)

    def test_lb3_weights(self):
        inst = Instance("x", "s", "x", 12, (9, 8, 7, 4, 3), ())  # 1, 2/3, 1/2, 1/3, 0 -> 2.5 -> 3
        self.assertEqual(lb3(inst), 3)

    def test_precedence_bound_chain(self):
        # цепь 6-6-6 при такте 10: по две задачи на станцию нельзя; E_3 = ceil(18/10) = 2
        inst = Instance("x", "s", "x", 10, (6, 6, 6), ((1, 2), (2, 3)))
        self.assertEqual(earliest_stations(inst), [1, 2, 2])
        self.assertEqual(lb_precedence(inst), 2)
        self.assertEqual(lb1(inst), 2)
        self.assertEqual(lower_bounds(inst)["best"], 3)  # LB2: три задачи длиннее c/2

    def test_windows(self):
        self.assertEqual(earliest_stations(TOY), [1, 1, 2, 2])
        self.assertEqual(latest_stations(TOY, 3), [2, 2, 3, 3])

    def test_order_strength(self):
        inst = Instance("x", "s", "x", 10, (1, 1, 1), ((1, 2), (2, 3)))
        self.assertEqual(order_strength(inst), 1.0)  # замыкание: (1,2), (2,3), (1,3) из 3 пар


if __name__ == "__main__":
    unittest.main()
