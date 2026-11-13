"""Windows兼容既有mkdir GPU锁；持锁与目标Python在同一进程。"""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import runpy
import sys
import threading
import time

DEFAULT_LOCK = Path("D:/tmp/pathlm_gpu.lock") if os.name == "nt" else Path("/tmp/pathlm_gpu.lock")


def pid_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return ctypes.get_last_error() != 87  # access denied/unknown is conservatively alive
    try:
        code = wintypes.DWORD()
        return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
    finally:
        kernel.CloseHandle(handle)


class GpuLock:
    def __init__(self, path=DEFAULT_LOCK, timeout=600, interval=15):
        self.path = Path(path)
        self.timeout = timeout
        self.interval = interval
        self.stop = threading.Event()

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                owner = self.path / "holder_pid"
                try:
                    pid = int(owner.read_text(encoding="ascii").strip()) if owner.exists() else None
                    stale = ((pid is not None and pid > 0 and not pid_alive(pid)) or
                             (pid is None and time.time() - self.path.stat().st_mtime > 900))
                    if stale:
                        for name in ("holder_pid", "heartbeat"):
                            (self.path / name).unlink(missing_ok=True)
                        self.path.rmdir()  # never remove unknown contents or another directory
                        print(json.dumps(dict(event="reclaimed_stale_gpu_lock", pid=pid)), flush=True)
                        continue
                except (OSError, ValueError):
                    pass  # malformed/contended owner never grants permission to bypass the lock
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"GPU lock wait exceeded {self.timeout}s: {self.path}")
                time.sleep(self.interval)
        (self.path / "holder_pid").write_text(str(os.getpid()), encoding="ascii")
        (self.path / "heartbeat").touch()
        self.thread = threading.Thread(target=self._heartbeat, daemon=True)
        self.thread.start()
        print(json.dumps(dict(event="gpu_lock_acquired", pid=os.getpid(), path=str(self.path))), flush=True)
        return self

    def _heartbeat(self):
        while not self.stop.wait(5):
            try:
                (self.path / "heartbeat").touch()
            except OSError:
                return

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join(timeout=2)
        owner = (self.path / "holder_pid").read_text(encoding="ascii").strip()
        if owner != str(os.getpid()):
            raise RuntimeError("GPU lock owner changed; refusing to release someone else's lock")
        (self.path / "holder_pid").unlink()
        (self.path / "heartbeat").unlink(missing_ok=True)
        self.path.rmdir()
        print(json.dumps(dict(event="gpu_lock_released", pid=os.getpid())), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("script")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "2"
    script = Path(args.script).resolve()
    sys.argv = [str(script), *args.args]
    sys.path.insert(0, str(script.parent))
    with GpuLock(timeout=args.timeout):
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
