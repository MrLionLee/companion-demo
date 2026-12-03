"""一键启动双前端 + 单服务端：API (8202) + 陪伴 Web (5202) + 后台与观测 Admin (5203)。"""

from __future__ import annotations

import errno
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
processes: list[subprocess.Popen] = []


def stop(*_) -> None:
    for proc in processes:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for proc in processes:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def main() -> int:
    os.chdir(ROOT)
    if not (ROOT / ".venv/bin/uvicorn").exists() or not (ROOT / "node_modules/.bin/vite").exists():
        print("请先执行 make setup 安装依赖。", file=sys.stderr)
        return 1

    for port in (8202, 5202, 5203):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                reason = "端口已占用" if exc.errno == errno.EADDRINUSE else str(exc)
                print(f"无法监听 {port}：{reason}。请检查端口占用后重试。", file=sys.stderr)
                return 1

    def handle_signal(*_) -> None:
        stop()
        sys.exit(0)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, handle_signal)

    try:
        processes.append(
            subprocess.Popen(
                [
                    str(ROOT / ".venv/bin/uvicorn"),
                    "companion_app.main:app",
                    "--reload",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8202",
                ],
                start_new_session=True,
            )
        )
        processes.append(
            subprocess.Popen(
                ["pnpm", "run", "dev:web"],
                start_new_session=True,
            )
        )
        processes.append(
            subprocess.Popen(
                ["pnpm", "run", "dev:admin"],
                start_new_session=True,
            )
        )
        print(
            "\n============================================================\n"
            "  陪伴对话前端 (Web)         : http://127.0.0.1:5202\n"
            "  设置与观测后台 (Admin)     : http://127.0.0.1:5203\n"
            "  统一 Harness 服务端 (API)  : http://127.0.0.1:8202/docs\n"
            "============================================================\n",
            flush=True,
        )
        while all(proc.poll() is None for proc in processes):
            time.sleep(0.5)
        return next((proc.returncode for proc in processes if proc.returncode), 1)
    finally:
        stop()


if __name__ == "__main__":
    sys.exit(main())
