import importlib.metadata as md
import sys

import xlrd

from dtllm.tasks.gsm import paths


def _ver(name):
    return tuple(int(x) for x in md.version(name).split(".")[:3] if x.isdigit())


def test_versions():
    assert sys.version_info >= (3, 12)
    assert _ver("highspy") >= (1, 16, 1)
    assert (2, 4) <= _ver("mcp")[:2] < (3, 0)
    assert md.version("ortools").startswith("9.15.")


def test_mcp_import():
    from mcp.server import MCPServer  # noqa: F401


def test_willems_xls_sheets():
    wb = xlrd.open_workbook(str(paths.WILLEMS_XLS))
    names = wb.sheet_names()
    assert "01_SD" in names and "01_LL" in names


def test_paths_exist():
    assert paths.DATA_A_DIR.is_dir()
    assert paths.WILLEMS_XLS.is_file()
    assert paths.CANON_A_DIR.is_dir()
    assert paths.SCHEMAS_DIR.is_dir()


def test_closed_dir_not_created(tmp_path, monkeypatch):
    target = tmp_path / "closed"
    monkeypatch.setenv(paths.CLOSED_DIR_ENV, str(target))
    assert paths.closed_dir() == target
    assert not target.exists()
