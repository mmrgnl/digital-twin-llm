import os
import shutil
import subprocess
import sys
import tempfile
import time

import pytest

from dtllm.core.episodes.protocol import request
from dtllm.runs_api import cli


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    """Тесты никогда не читают настоящий .env с ключами."""
    monkeypatch.setattr(cli, "load_dotenv", lambda *a, **k: None)


@pytest.fixture
def daemon():
    tmp = tempfile.mkdtemp(prefix="dtapi", dir="/tmp")
    sock = os.path.join(tmp, "s.sock")
    proc = subprocess.Popen([sys.executable, "-m", "dtllm.core.episodes.daemon", "--socket", sock],
                            stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            if request(sock, {"op": "ping"}, timeout=2).get("ok"):
                break
        except OSError:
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
