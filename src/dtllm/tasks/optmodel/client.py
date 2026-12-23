"""Команда агента (копируется в нейтральный каталог, пакет не импортирует): TOKEN problem | run | submit."""
import json
import os
import socket
import sys

if len(sys.argv) != 3 or sys.argv[2] not in ("problem", "run", "submit"):
    sys.exit("usage: TOKEN problem | TOKEN run < program | TOKEN submit < program")
req = {"token": sys.argv[1], "op": sys.argv[2]}
if req["op"] != "problem":
    req["code"] = "" if sys.stdin.isatty() else sys.stdin.read()
with socket.socket(socket.AF_UNIX) as s:
    s.connect(os.path.join(os.path.dirname(os.path.abspath(__file__)), "om.sock"))
    s.sendall((json.dumps(req) + "\n").encode())
    data = b"".join(iter(lambda: s.recv(65536), b"")).decode()
print(data)
sys.exit(1 if data.startswith("ERROR:") else 0)
