"""Конвертер и загрузчик канона B: форматы, детерминизм, round-trip, схема."""

import copy
import tempfile
import unittest
from pathlib import Path

import yaml

from dtllm.tasks.salbp.canon import convert
from dtllm.tasks.salbp.canon.formats import FormatError, parse_alb, parse_in2
from dtllm.tasks.salbp.canon.load import CanonError, instance_from_dict, load_instance, topological_order
from dtllm.tasks.salbp.paths import OTTO_DIR, SCHOLL_GRAPHS_DIR, SCHOLL_XLSX

IN2 = "4\n5\n3\n2\n4\n1,2\n1,3\n2,4\n3,4\n1,2\n-1,-1\n\nпримечание\n1,1\n"
ALB = """<number of tasks>
3

<cycle time>
10

<order strength>
0,5

<task times>
1 4
2 5
3 6

<precedence relations>
1,2
2,3

<end>
"""
HAVE_DATA = SCHOLL_XLSX.exists() and (SCHOLL_GRAPHS_DIR / "HAHN.IN2").exists()


class FormatTests(unittest.TestCase):
    def test_in2_stops_at_marker_and_dedups(self):
        times, edges = parse_in2(IN2)
        self.assertEqual(times, [5, 3, 2, 4])
        self.assertEqual(edges, [(1, 2), (1, 3), (2, 4), (3, 4)])

    def test_in2_without_marker_stops_at_text(self):
        times, edges = parse_in2("2\n1\n1\n1,2\nText hier\n")
        self.assertEqual(edges, [(1, 2)])

    def test_in2_bad_edge(self):
        with self.assertRaises(FormatError):
            parse_in2("2\n1\n1\n1,3\n")

    def test_alb(self):
        times, edges, cycle = parse_alb(ALB)
        self.assertEqual((times, edges, cycle), ([4, 5, 6], [(1, 2), (2, 3)], 10))

    def test_alb_missing_section(self):
        with self.assertRaises(FormatError):
            parse_alb("<number of tasks>\n2\n")


def _dict():
    return convert.build_dict("toy_c10", "scholl1993", "toy", 10, [4, 5, 6], [(1, 2), (2, 3)],
                              {"file": "x", "md5": "0" * 32})


class SchemaTests(unittest.TestCase):
    def test_roundtrip(self):
        d = _dict()
        inst = instance_from_dict(yaml.safe_load(convert.dump_yaml(d)))
        self.assertEqual((inst.n, inst.cycle_time, inst.times, inst.edges), (3, 10, (4, 5, 6), ((1, 2), (2, 3))))
        self.assertEqual(inst.preds[2], (2,))
        self.assertEqual(inst.succs[0], (2,))

    def test_rejects_cycle(self):
        d = _dict()
        d["precedences"] = [[1, 2], [2, 3], [3, 1]]
        with self.assertRaises(CanonError):
            instance_from_dict(d)

    def test_rejects_bad_ids_and_extra_fields(self):
        d = _dict()
        d["tasks"][1]["id"] = 5
        with self.assertRaises(CanonError):
            instance_from_dict(d)
        d = _dict()
        d["optimum"] = 3  # эталон в канон не входит
        with self.assertRaises(CanonError):
            instance_from_dict(d)

    def test_rejects_duplicate_edge(self):
        d = copy.deepcopy(_dict())
        d["precedences"] = [[1, 2], [1, 2]]
        with self.assertRaises(CanonError):
            instance_from_dict(d)

    def test_topological_order(self):
        self.assertEqual(topological_order(3, [(3, 1), (1, 2)]), [3, 1, 2])


@unittest.skipUnless(HAVE_DATA, "нет data/B_salbp")
class ScholEndToEndTests(unittest.TestCase):
    def test_scholl_count_and_determinism(self):
        a = convert.iter_scholl()
        b = convert.iter_scholl()
        self.assertEqual(len(a), 269)
        self.assertEqual([convert.dump_yaml(x) for x in a], [convert.dump_yaml(x) for x in b])
        self.assertEqual(len({x["instance_id"] for x in a}), 269)
        hahn = next(x for x in a if x["instance_id"] == "hahn_c2004")
        self.assertEqual((hahn["n_tasks"], hahn["cycle_time"], sum(t["time"] for t in hahn["tasks"])), (53, 2004, 14026))
        self.assertNotIn("optimum", hahn)

    def test_write_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            dicts = [x for x in convert.iter_scholl() if x["name"] == "jackson"]
            convert.write_set(dicts, Path(tmp) / "scholl1993")
            insts = [load_instance(p) for p in sorted((Path(tmp) / "scholl1993").glob("*.yaml"))]
            self.assertEqual(len(insts), 6)
            self.assertTrue(all(i.n == 11 for i in insts))

    def test_otto_small_sample(self):
        if not (OTTO_DIR / "small data set_n=20.zip").exists():
            self.skipTest("нет данных Otto")
        a = convert.iter_otto("otto2013_n20", limit=3)
        self.assertEqual(len(a), 3)
        self.assertEqual({x["cycle_time"] for x in a}, {1000})
        self.assertEqual(a[0]["instance_id"], "n20_1")


if __name__ == "__main__":
    unittest.main()
