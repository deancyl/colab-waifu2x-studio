"""Isolated adapter communicating with tools/colab-bridge via its own .venv Python."""

from __future__ import annotations

import atexit
import contextlib
import importlib.util
import json
import os
import queue
import re
import subprocess
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class BridgeAdapterError(RuntimeError):
    def __init__(self, message: str, code: str = "BRIDGE_ERROR", details: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def _safe_decode(raw: bytes) -> str:
    if not raw:
        return ""
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


_IDEMPOTENT_ACTIONS = frozenset({
    "__ping__",
    "list_accounts",
    "list_runtimes",
    "drive_check_status",
    "drive_list_folder",
})


def _version_tuple(ver: str) -> Tuple[int, ...]:
    nums = re.findall(r"\d+", str(ver or ""))
    return tuple(int(n) for n in nums[:4]) if nums else (0,)


class _PersistentBridgeWorker:
    """Single long-lived bridge_worker_cli.py --serve child process."""

    def __init__(self, python_exe: Path, worker_cli: Path, bridge_dir: Path) -> None:
        self.python_exe = python_exe
        self.worker_cli = worker_cli
        self.bridge_dir = bridge_dir
        self.last_used = time.monotonic()
        self._closed = False

        env = os.environ.copy()
        env["COLAB_BRIDGE_HOME"] = str(bridge_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"

        self.proc = subprocess.Popen(
            [str(python_exe), str(worker_cli), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            creationflags=CREATE_NO_WINDOW,
        )
        self._resp_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        try:
            assert self.proc.stdout is not None
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    self._resp_q.put(None)
                    return
                self._resp_q.put(_safe_decode(line).strip())
        except Exception:
            self._resp_q.put(None)

    def is_alive(self) -> bool:
        return (not self._closed) and (self.proc.poll() is None)

    def call(self, action: str, params: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        if not self.is_alive() or self.proc.stdin is None:
            raise BridgeAdapterError("Persistent bridge worker is not alive", code="WORKER_DEAD")
        req_id = uuid.uuid4().hex[:10]
        payload = json.dumps({"id": req_id, "action": action, "params": params}, ensure_ascii=False) + "\n"
        try:
            self.proc.stdin.write(payload.encode("utf-8"))
            self.proc.stdin.flush()
        except Exception as exc:
            self.close(graceful=False)
            raise BridgeAdapterError(f"Failed writing to persistent bridge worker: {exc}", code="WORKER_WRITE_ERROR") from exc

        deadline = time.monotonic() + max(1.0, float(timeout_sec))
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self.close(graceful=False)
                raise BridgeAdapterError(f"colab-bridge RPC '{action}' timed out after {timeout_sec:.0f}s", code="RPC_TIMEOUT")
            try:
                line = self._resp_q.get(timeout=min(1.0, left))
            except queue.Empty:
                if not self.is_alive():
                    raise BridgeAdapterError(f"Persistent bridge worker exited during '{action}'", code="WORKER_DEAD")
                continue
            if line is None:
                self.close(graceful=False)
                raise BridgeAdapterError(f"Persistent bridge worker EOF during '{action}'", code="WORKER_DEAD")
            if not line.startswith("{"):
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and (parsed.get("id") in ("", req_id, None)):
                self.last_used = time.monotonic()
                return parsed

    def close(self, *, graceful: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        if graceful and self.proc.poll() is None and self.proc.stdin is not None:
            with contextlib.suppress(Exception):
                bye = json.dumps({"id": "bye", "action": "__shutdown__", "params": {}}) + "\n"
                self.proc.stdin.write(bye.encode("utf-8"))
                self.proc.stdin.flush()
                self.proc.wait(timeout=1.5)
        with contextlib.suppress(Exception):
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        if self.proc.poll() is None:
            with contextlib.suppress(Exception):
                self.proc.terminate()
                self.proc.wait(timeout=1.5)
        if self.proc.poll() is None:
            with contextlib.suppress(Exception):
                self.proc.kill()
        with contextlib.suppress(Exception):
            if self.proc.stdout is not None:
                self.proc.stdout.close()


class _PersistentBridgeWorkerPool:
    """Thread-safe pool of persistent bridge_worker_cli.py --serve workers."""

    def __init__(
        self,
        python_exe: Path,
        worker_cli: Path,
        bridge_dir: Path,
        *,
        max_workers: int = 4,
        idle_ttl_sec: float = 300.0,
    ) -> None:
        self.python_exe = python_exe
        self.worker_cli = worker_cli
        self.bridge_dir = bridge_dir
        self.max_workers = max(1, int(max_workers))
        self.idle_ttl_sec = max(30.0, float(idle_ttl_sec))
        self._lock = threading.Lock()
        self._idle: List[_PersistentBridgeWorker] = []
        self._active: set[_PersistentBridgeWorker] = set()
        self._closed = False

    def _borrow(self) -> _PersistentBridgeWorker:
        now = time.monotonic()
        with self._lock:
            if self._closed:
                raise BridgeAdapterError("Bridge worker pool is closed", code="POOL_CLOSED")
            while self._idle:
                w = self._idle.pop()
                if w.is_alive() and (now - w.last_used) <= self.idle_ttl_sec:
                    self._active.add(w)
                    return w
                w.close(graceful=True)
            w = _PersistentBridgeWorker(self.python_exe, self.worker_cli, self.bridge_dir)
            self._active.add(w)
            return w

    def _release(self, worker: _PersistentBridgeWorker, *, healthy: bool) -> None:
        with self._lock:
            self._active.discard(worker)
            if (not healthy) or self._closed or (not worker.is_alive()) or len(self._idle) >= self.max_workers:
                worker.close(graceful=healthy)
            else:
                self._idle.append(worker)

    def call(self, action: str, params: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        retries = 1 if action in _IDEMPOTENT_ACTIONS else 0
        attempt = 0
        while True:
            worker = self._borrow()
            healthy = False
            try:
                res = worker.call(action, params, timeout_sec)
                healthy = True
                return res
            except BridgeAdapterError as exc:
                if attempt < retries and exc.code in {"WORKER_DEAD", "WORKER_WRITE_ERROR"}:
                    attempt += 1
                    continue
                raise
            finally:
                self._release(worker, healthy=healthy)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            workers = list(self._idle) + list(self._active)
            self._idle.clear()
            self._active.clear()
        for w in workers:
            w.close(graceful=True)


class ColabBridgeAdapter:
    """Calls colab-bridge safely through its isolated virtual environment."""

    def __init__(self, bridge_dir: Path, *, persistent_worker: bool = True, max_workers: int = 4) -> None:
        self.bridge_dir = Path(bridge_dir).resolve()
        self.bridge_python = self.bridge_dir / ".venv" / "Scripts" / "python.exe"
        if not self.bridge_python.is_file():
            alt = self.bridge_dir / ".venv" / "bin" / "python"
            if alt.is_file():
                self.bridge_python = alt
        self.worker_cli = Path(__file__).resolve().parent / "bridge_worker_cli.py"
        self.engine_script = self.bridge_dir / "examples" / "colab_waifu2x.py"
        self._persistent_worker = bool(persistent_worker)
        self._max_workers = max(1, int(max_workers))
        self._pool_lock = threading.Lock()
        self._pool: Optional[_PersistentBridgeWorkerPool] = None
        ref = weakref.ref(self)

        def _atexit_close() -> None:
            inst = ref()
            if inst is not None:
                with contextlib.suppress(Exception):
                    inst.close()

        atexit.register(_atexit_close)

    def close(self) -> None:
        with self._pool_lock:
            pool = self._pool
            self._pool = None
        if pool is not None:
            pool.close()

    def _get_pool(self) -> _PersistentBridgeWorkerPool:
        with self._pool_lock:
            if self._pool is None:
                self._pool = _PersistentBridgeWorkerPool(
                    self.bridge_python,
                    self.worker_cli,
                    self.bridge_dir,
                    max_workers=self._max_workers,
                )
            return self._pool

    def detect_colab_cli_version(self, min_version: str = "0.8.1") -> Dict[str, Any]:
        """Zero-subprocess inspection of installed google-colab-cli version in bridge .venv."""
        candidates = [
            self.bridge_dir / ".venv" / "Lib" / "site-packages",
            *(self.bridge_dir / ".venv" / "lib").glob("python*/site-packages"),
        ]
        found_ver = ""
        for sp in candidates:
            if not sp.is_dir():
                continue
            for meta in sorted(sp.glob("google_colab_cli-*.dist-info/METADATA")):
                try:
                    for line in meta.read_text(encoding="utf-8-sig", errors="replace").splitlines():
                        if line.startswith("Version:"):
                            found_ver = line.split(":", 1)[1].strip()
                            break
                except OSError:
                    continue
                if found_ver:
                    break
            if found_ver:
                break
        outdated = bool(found_ver) and (_version_tuple(found_ver) < _version_tuple(min_version))
        return {
            "version": found_ver or "unknown",
            "min_version": min_version,
            "outdated": outdated,
        }

    def health_check(self) -> Dict[str, Any]:
        return {
            "bridge_dir": str(self.bridge_dir),
            "bridge_python_exists": self.bridge_python.is_file(),
            "worker_cli_exists": self.worker_cli.is_file(),
            "engine_script_exists": self.engine_script.is_file(),
            "ok": (
                self.bridge_python.is_file()
                and self.worker_cli.is_file()
                and self.engine_script.is_file()
            ),
        }

    def load_model_catalog(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
        """Load MODEL_CATALOG and MODEL_ALIASES directly from colab_waifu2x.py (SSOT)."""
        full = self.load_model_metadata()
        return full["models"], full["aliases"]

    def load_model_metadata(self) -> Dict[str, Any]:
        """Load MODEL_CATALOG, MODEL_ALIASES, ARCH_PROFILES, and FACE_RESTORE_MODELS from colab_waifu2x.py."""
        if not self.engine_script.is_file():
            raise BridgeAdapterError(
                f"Engine script not found: {self.engine_script}",
                code="ENGINE_MISSING",
            )
        spec = importlib.util.spec_from_file_location("colab_waifu2x_catalog_ssot", self.engine_script)
        if spec is None or spec.loader is None:
            raise BridgeAdapterError("Failed to create module spec for colab_waifu2x.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return {
            "models": dict(getattr(mod, "MODEL_CATALOG", {})),
            "aliases": dict(getattr(mod, "MODEL_ALIASES", {})),
            "arch_profiles": dict(getattr(mod, "ARCH_PROFILES", {})),
            "face_models": dict(getattr(mod, "FACE_RESTORE_MODELS", {})),
        }

    def _call(self, action: str, params: Optional[Dict[str, Any]] = None, timeout_sec: float = 180.0) -> Any:
        if not self.bridge_python.is_file():
            raise BridgeAdapterError(
                f"colab-bridge Python runtime not found: {self.bridge_python}. "
                "Please initialize tools/colab-bridge first.",
                code="BRIDGE_VENV_MISSING",
            )
        if not self.worker_cli.is_file():
            raise BridgeAdapterError(f"bridge_worker_cli.py missing: {self.worker_cli}", code="WORKER_MISSING")

        if self._persistent_worker:
            parsed = self._get_pool().call(action, params or {}, timeout_sec=timeout_sec)
            if isinstance(parsed, dict) and parsed.get("ok"):
                return parsed.get("data")
            raise BridgeAdapterError(
                str(parsed.get("error") or f"RPC '{action}' failed"),
                code=str(parsed.get("code") or "RPC_FAILED"),
                details=parsed.get("details"),
            )

        env = os.environ.copy()
        env["COLAB_BRIDGE_HOME"] = str(self.bridge_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"

        req_bytes = json.dumps({"action": action, "params": params or {}}, ensure_ascii=False).encode("utf-8")
        try:
            proc = subprocess.run(
                [str(self.bridge_python), str(self.worker_cli)],
                input=req_bytes,
                capture_output=True,
                env=env,
                timeout=timeout_sec,
                creationflags=CREATE_NO_WINDOW,
            )
        except subprocess.TimeoutExpired as exc:
            raise BridgeAdapterError(
                f"colab-bridge RPC '{action}' timed out after {timeout_sec:.0f}s",
                code="RPC_TIMEOUT",
            ) from exc

        stdout_text = _safe_decode(proc.stdout).strip()
        stderr_text = _safe_decode(proc.stderr).strip()

        parsed: Optional[Dict[str, Any]] = None
        if stdout_text:
            # Find last JSON object in stdout in case a dependency printed notices
            for line in reversed(stdout_text.splitlines()):
                line_s = line.strip()
                if line_s.startswith("{") and line_s.endswith("}"):
                    try:
                        cand = json.loads(line_s)
                        if isinstance(cand, dict) and "ok" in cand:
                            parsed = cand
                            break
                    except json.JSONDecodeError:
                        pass
            if parsed is None:
                try:
                    cand = json.loads(stdout_text)
                    if isinstance(cand, dict):
                        parsed = cand
                except json.JSONDecodeError:
                    parsed = None

        if isinstance(parsed, dict) and parsed.get("ok"):
            return parsed.get("data")

        if isinstance(parsed, dict) and not parsed.get("ok"):
            raise BridgeAdapterError(
                str(parsed.get("error") or stderr_text or f"RPC '{action}' failed"),
                code=str(parsed.get("code") or "RPC_FAILED"),
                details=parsed.get("details"),
            )

        raise BridgeAdapterError(
            stderr_text or stdout_text or f"colab-bridge RPC '{action}' exited with code {proc.returncode}",
            code="RPC_PROCESS_ERROR",
        )

    def list_accounts(self, refresh_usage: bool = False) -> Dict[str, Any]:
        res = self._call("list_accounts", {"refresh_usage": refresh_usage}, timeout_sec=60.0)
        return res if isinstance(res, dict) else {"accounts": []}

    def remove_account(self, account: str) -> Dict[str, Any]:
        res = self._call("remove_account", {"account": account}, timeout_sec=30.0)
        return res if isinstance(res, dict) else {"ok": True, "account": account, "removed": True}

    def drive_check_status(self, *, account: str, quota_project: str = "") -> Dict[str, Any]:
        res = self._call(
            "drive_check_status",
            {"account": account, "quota_project": quota_project},
            timeout_sec=45.0,
        )
        return res if isinstance(res, dict) else {"ok": False, "available": False}

    def drive_auto_enable(self, *, account: str, quota_project: str = "") -> Dict[str, Any]:
        res = self._call(
            "drive_auto_enable",
            {"account": account, "quota_project": quota_project},
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {"ok": False, "available": False}

    def list_runtimes(self, account: Optional[str] = None, sync_remote: bool = True) -> Dict[str, Any]:
        res = self._call(
            "list_runtimes",
            {"account": account, "sync_remote": sync_remote},
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {"runtimes": []}

    def create_runtime(
        self,
        *,
        account: str,
        session_name: str,
        gpu: Optional[str] = None,
        high_mem: bool = False,
    ) -> Dict[str, Any]:
        res = self._call(
            "create_runtime",
            {
                "account": account,
                "session_name": session_name,
                "gpu": gpu,
                "high_mem": high_mem,
            },
            timeout_sec=180.0,
        )
        return res if isinstance(res, dict) else {}

    def stop_runtime(
        self,
        *,
        account: str,
        session_name: Optional[str] = None,
        stop_all_for_account: bool = False,
    ) -> Dict[str, Any]:
        res = self._call(
            "stop_runtime",
            {
                "account": account,
                "session_name": session_name,
                "stop_all_for_account": stop_all_for_account,
            },
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {}

    def upload_file(
        self,
        *,
        account: str,
        session_name: str,
        local_path: str,
        remote_path: str,
    ) -> Dict[str, Any]:
        res = self._call(
            "upload_file",
            {
                "account": account,
                "session_name": session_name,
                "local_path": str(Path(local_path).resolve()),
                "remote_path": remote_path.lstrip("/"),
            },
            timeout_sec=180.0,
        )
        return res if isinstance(res, dict) else {}

    def download_file(
        self,
        *,
        account: str,
        session_name: str,
        remote_path: str,
        local_path: str,
    ) -> Dict[str, Any]:
        res = self._call(
            "download_file",
            {
                "account": account,
                "session_name": session_name,
                "remote_path": remote_path.lstrip("/"),
                "local_path": str(Path(local_path).resolve()),
            },
            timeout_sec=180.0,
        )
        return res if isinstance(res, dict) else {}

    def exec_file(
        self,
        *,
        account: str,
        session_name: str,
        local_path: str,
        env: Optional[Dict[str, str]] = None,
        gpu: Optional[str] = None,
        timeout_sec: float = 180.0,
    ) -> Dict[str, Any]:
        res = self._call(
            "exec_file",
            {
                "account": account,
                "session_name": session_name,
                "local_path": str(Path(local_path).resolve()),
                "env": env or {},
                "gpu": gpu,
                "timeout_sec": timeout_sec,
            },
            timeout_sec=timeout_sec + 30.0,
        )
        return res if isinstance(res, dict) else {}

    def exec_code(
        self,
        *,
        account: str,
        session_name: str,
        code: str,
        gpu: Optional[str] = None,
        timeout_sec: float = 60.0,
    ) -> Dict[str, Any]:
        res = self._call(
            "exec_code",
            {
                "account": account,
                "session_name": session_name,
                "code": code,
                "gpu": gpu,
                "timeout_sec": timeout_sec,
            },
            timeout_sec=timeout_sec + 20.0,
        )
        return res if isinstance(res, dict) else {}

    def login_start(self, account_hint: Optional[str] = None, label: Optional[str] = None) -> Dict[str, Any]:
        res = self._call(
            "login_start",
            {"account_hint": account_hint, "label": label, "open_browser": True},
            timeout_sec=30.0,
        )
        return res if isinstance(res, dict) else {}

    def login_finish(self, flow_id: str, code: str, account: Optional[str] = None, label: Optional[str] = None) -> Dict[str, Any]:
        res = self._call(
            "login_finish",
            {"flow_id": flow_id, "code": code, "account": account, "label": label},
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {}

    def drive_prepare_job_folder(self, *, account: str, job_id: str, quota_project: str = "") -> Dict[str, Any]:
        res = self._call(
            "drive_prepare_job_folder",
            {"account": account, "job_id": job_id, "quota_project": quota_project},
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {"ok": False, "available": False}

    def drive_list_folder(self, *, account: str, folder_id: str, quota_project: str = "") -> Dict[str, Any]:
        res = self._call(
            "drive_list_folder",
            {"account": account, "folder_id": folder_id, "quota_project": quota_project},
            timeout_sec=45.0,
        )
        return res if isinstance(res, dict) else {"ok": False, "files": []}

    def drive_download_file(self, *, account: str, file_id: str, local_path: str, quota_project: str = "") -> Dict[str, Any]:
        res = self._call(
            "drive_download_file",
            {
                "account": account,
                "file_id": file_id,
                "local_path": str(Path(local_path).resolve()),
                "quota_project": quota_project,
            },
            timeout_sec=180.0,
        )
        return res if isinstance(res, dict) else {}

    def drive_upload_file(
        self,
        *,
        account: str,
        folder_id: str,
        local_path: str,
        quota_project: str = "",
        mime_type: str = "application/octet-stream",
    ) -> Dict[str, Any]:
        res = self._call(
            "drive_upload_file",
            {
                "account": account,
                "folder_id": folder_id,
                "local_path": str(Path(local_path).resolve()),
                "quota_project": quota_project,
                "mime_type": mime_type,
            },
            timeout_sec=180.0,
        )
        return res if isinstance(res, dict) else {"ok": False}
