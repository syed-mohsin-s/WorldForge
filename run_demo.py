"""WorldForge Studio Launch Script.

Starts:
1. FastAPI Python Backend at http://localhost:8000
2. Vite React Studio Frontend at http://localhost:5173

Automatically selects the project .venv Python interpreter so dependencies
like MuJoCo 3.17, FastAPI, and Stable-Baselines3 resolve seamlessly regardless
of system Python version.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def get_venv_python() -> str:
    """Find the virtual environment Python executable."""
    win_py = ROOT / ".venv" / "Scripts" / "python.exe"
    nix_py = ROOT / ".venv" / "bin" / "python"
    if win_py.exists():
        return str(win_py)
    if nix_py.exists():
        return str(nix_py)
    return sys.executable


VENV_PYTHON = get_venv_python()


def _terminate_tree(proc: subprocess.Popen | None) -> None:
    """Terminate a subprocess and any child processes (cross-platform)."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
            proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _wait_for_backend(proc: subprocess.Popen, url: str = "http://127.0.0.1:8000/api/status", timeout_s: float = 20.0) -> bool:
    """Poll backend readiness while watching for early process termination."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.4)
    return proc.poll() is None


def main() -> None:
    if Path(sys.executable).resolve() != Path(VENV_PYTHON).resolve() and Path(VENV_PYTHON).exists():
        print(f"[Launcher] Running WorldForge via virtual environment: {VENV_PYTHON}")
        sys.exit(subprocess.call([VENV_PYTHON] + sys.argv))

    frontend_dir = ROOT / "frontend"
    if not (frontend_dir / "node_modules").is_dir():
        print(
            "[Launcher] ERROR: frontend/node_modules not found. Run 'cd frontend && npm install' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("=" * 65)
    print("  WorldForge Studio 2.0 Launch")
    print("  MuJoCo 3.17 Physics + Baseten meta-models/muse-spark-open-1026")
    print("=" * 65)
    print(f"  Python runtime: {VENV_PYTHON}")

    popen_kwargs: dict = {}
    if sys.platform != "win32":
        popen_kwargs["start_new_session"] = True

    backend_proc: subprocess.Popen | None = None
    frontend_proc: subprocess.Popen | None = None

    try:
        print("\n[1/2] Starting FastAPI backend on http://localhost:8000 ...")
        backend_proc = subprocess.Popen(
            [VENV_PYTHON, "-m", "uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "8000"],
            cwd=str(ROOT),
            **popen_kwargs,
        )

        if not _wait_for_backend(backend_proc):
            print("[Launcher] ERROR: FastAPI backend exited prematurely.", file=sys.stderr)
            sys.exit(backend_proc.returncode or 1)

        print("[2/2] Starting React Vite frontend on http://localhost:5173 ...")
        npm_cmd = "npm.cmd" if sys.platform == "win32" else "npm"
        frontend_proc = subprocess.Popen(
            [npm_cmd, "run", "dev"],
            cwd=str(frontend_dir),
            **popen_kwargs,
        )

        time.sleep(1.5)
        if frontend_proc.poll() is not None:
            print("[Launcher] ERROR: Vite frontend exited prematurely.", file=sys.stderr)
            sys.exit(frontend_proc.returncode or 1)

        print("\n" + "=" * 65)
        print("  WorldForge Studio is LIVE!")
        print("  Frontend UI:  http://localhost:5173")
        print("  Backend API:  http://localhost:8000/docs")
        print("=" * 65)
        print("Press Ctrl+C to terminate both servers.\n")

        while True:
            b_rc = backend_proc.poll()
            f_rc = frontend_proc.poll()
            if b_rc is not None:
                print(f"[Launcher] FastAPI backend exited (code {b_rc}); stopping frontend.", file=sys.stderr)
                sys.exit(b_rc or 1)
            if f_rc is not None:
                print(f"[Launcher] Vite frontend exited (code {f_rc}); stopping backend.", file=sys.stderr)
                sys.exit(f_rc or 1)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping WorldForge Studio...")
    finally:
        _terminate_tree(frontend_proc)
        _terminate_tree(backend_proc)


if __name__ == "__main__":
    main()
