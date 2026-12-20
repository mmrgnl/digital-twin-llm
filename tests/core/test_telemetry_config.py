import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from dtllm.core import config as cfg
from dtllm.core.telemetry import Telemetry


class TelemetryTests(unittest.TestCase):
    def test_secret_fields_are_scrubbed(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "t.jsonl"
            log = Telemetry(path)
            log.log("start", api_key="sk-secret", nested={"Authorization": "Bearer sk-secret", "ok": 1})
            log.close()
            text = path.read_text(encoding="utf-8")
        self.assertNotIn("sk-secret", text)
        self.assertEqual(json.loads(text)["nested"]["ok"], 1)


class ConfigTests(unittest.TestCase):
    def _write(self, directory: str, text: str) -> Path:
        path = Path(directory) / "c.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_load_and_required_keys(self) -> None:
        with TemporaryDirectory() as directory:
            ok = self._write(directory, "run_id: r1\nchains: ['01']\n")
            self.assertEqual(cfg.load_config(ok, required=("chains",))["run_id"], "r1")
            with self.assertRaisesRegex(cfg.ConfigError, "нет ключей"):
                cfg.load_config(ok, required=("missing",))
            bad = self._write(directory, "run_id: '../x'\n")
            with self.assertRaisesRegex(cfg.ConfigError, "run_id"):
                cfg.load_config(bad)
            with self.assertRaisesRegex(cfg.ConfigError, "словарём"):
                cfg.load_config(self._write(directory, "- a\n"))

    def test_budget_from_config(self) -> None:
        self.assertEqual(cfg.budget_from_config({"max_evaluations": 7}).max_evaluations, 7)
        with self.assertRaisesRegex(cfg.ConfigError, "неизвестные"):
            cfg.budget_from_config({"evals": 1})
        with self.assertRaisesRegex(cfg.ConfigError, "budget"):
            cfg.budget_from_config({"max_evaluations": 0})

    def test_run_dir_is_new_each_time(self) -> None:
        with TemporaryDirectory() as directory:
            base = Path(directory)
            path = cfg.new_run_dir("fam", "r1", base)
            self.assertEqual(path, base / "experiments" / "fam" / "r1")
            with self.assertRaises(FileExistsError):
                cfg.new_run_dir("fam", "r1", base)


if __name__ == "__main__":
    unittest.main()
