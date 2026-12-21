"""Общие вещи тестов B: небольшой экземпляр из канона (без закрытых данных)."""

import pytest

from dtllm.tasks.salbp.canon.load import load_instance
from dtllm.tasks.salbp.paths import CANON_B_DIR

SMALL = CANON_B_DIR / "scholl1993" / "jackson_c10.yaml"
MEDIUM = CANON_B_DIR / "scholl1993" / "kilbrid_c92.yaml"


@pytest.fixture(scope="session")
def small_path():
    return SMALL


@pytest.fixture(scope="session")
def small_inst():
    return load_instance(SMALL)


@pytest.fixture(scope="session")
def medium_inst():
    return load_instance(MEDIUM)


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    from .world import build_world
    return build_world(tmp_path_factory.mktemp("worldB"))


@pytest.fixture
def daemon():
    import os
    import shutil
    import subprocess
    import sys
    import tempfile
    import time

    from dtllm.core.episodes.protocol import request
    tmp = tempfile.mkdtemp(prefix="dtb")
    sock = os.path.join(tmp, "s.sock")
    proc = subprocess.Popen([sys.executable, "-m", "dtllm.core.episodes.daemon", "--socket", sock],
                            stderr=subprocess.DEVNULL)
    for _ in range(100):
        if os.path.exists(sock):
            try:
                if request(sock, {"op": "ping"}, timeout=2).get("ok"):
                    break
            except OSError:
                pass
        time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError("демон не запустился")
    yield sock
    try:
        request(sock, {"op": "shutdown"}, timeout=5)
    except OSError:
        pass
    proc.wait(timeout=30)
    shutil.rmtree(tmp, ignore_errors=True)
