"""dtllm.core не знает о предметной области: нет импортов dtllm.tasks и предметных слов."""

import ast
import re
import unittest
from pathlib import Path

CORE = Path(__file__).resolve().parents[2] / "src" / "dtllm" / "core"
# SI ищем отдельно с учётом регистра, чтобы не ловить слова вроде "SIze".
SI_WORD = re.compile(r"\bSI\b")
FORBIDDEN_WORD_LIST = re.compile(r"stage|chain|willems|moncayo", re.IGNORECASE)


def _sources() -> list[Path]:
    files = sorted(CORE.rglob("*.py")) + sorted(CORE.rglob("*.txt"))
    assert files, "не найдены исходники dtllm.core"
    return files


class CoreIsolationTests(unittest.TestCase):
    def test_core_does_not_import_tasks(self) -> None:
        for path in _sources():
            if path.suffix != ".py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [("." * node.level) + (node.module or "")]
                for name in names:
                    with self.subTest(file=path.name, module=name):
                        self.assertNotIn("tasks", name.replace(".", " ").split())
                        self.assertNotRegex(name, r"^\.{2,}")  # выход из пакета core запрещён

    def test_core_has_no_domain_words(self) -> None:
        for path in _sources():
            text = path.read_text(encoding="utf-8")
            with self.subTest(file=str(path.relative_to(CORE))):
                self.assertIsNone(FORBIDDEN_WORD_LIST.search(text), FORBIDDEN_WORD_LIST.search(text))
                self.assertIsNone(SI_WORD.search(text), SI_WORD.search(text))


if __name__ == "__main__":
    unittest.main()
