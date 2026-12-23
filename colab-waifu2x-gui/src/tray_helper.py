"""System tray helper with 4-item menu and Windows TaskbarCreated auto-re-registration."""

from __future__ import annotations

import contextlib
import ctypes
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional


def _start_taskbar_created_watcher(
    icon: Any,
    stop_event: threading.Event,
    log_fn: Optional[Callable[[str], None]] = None,
) -> None:
    """Listen for Win32 TaskbarCreated & WM_POWERBROADCAST and re-show tray icon cleanly."""
    if os.name != "nt":
        return

    def _watcher() -> None:
        try:
            import ctypes.wintypes as wt

            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            wm_taskbar = user32.RegisterWindowMessageW("TaskbarCreated")
            WM_POWERBROADCAST = 0x0218
            PBT_APMRESUMEAUTOMATIC = 0x0012
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_NOACTIVATE = 0x08000000

            def _refresh_icon() -> None:
                with contextlib.suppress(Exception):
                    icon.visible = False
                    time.sleep(0.15)
                    icon.visible = True

            LRESULT = ctypes.c_ssize_t
            user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
            user32.DefWindowProcW.restype = LRESULT
            WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

            def _wndproc(hwnd, msg, wparam, lparam):
                if msg == wm_taskbar or (msg == WM_POWERBROADCAST and wparam == PBT_APMRESUMEAUTOMATIC):
                    threading.Thread(target=_refresh_icon, daemon=True).start()
                    return 0
                return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

            wndproc_cb = WNDPROC(_wndproc)

            class WNDCLASSW(ctypes.Structure):
                _fields_ = [
                    ("style", wt.UINT),
                    ("lpfnWndProc", WNDPROC),
                    ("cbClsExtra", ctypes.c_int),
                    ("cbWndExtra", ctypes.c_int),
                    ("hInstance", wt.HINSTANCE),
                    ("hIcon", wt.HICON),
                    ("hCursor", wt.HCURSOR),
                    ("hbrBackground", wt.HBRUSH),
                    ("lpszMenuName", wt.LPCWSTR),
                    ("lpszClassName", wt.LPCWSTR),
                ]

            hinst = kernel32.GetModuleHandleW(None)
            cls_name = f"ColabWaifu2xTaskbarSink_{os.getpid()}"
            wc = WNDCLASSW()
            wc.lpfnWndProc = wndproc_cb
            wc.hInstance = hinst
            wc.lpszClassName = cls_name
            user32.RegisterClassW(ctypes.byref(wc))

            hwnd = user32.CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                cls_name,
                cls_name,
                0,
                0,
                0,
                0,
                0,
                None,
                None,
                hinst,
                None,
            )
            if not hwnd:
                return

            # Cold-boot +5s / +15s defensive re-register
            def _cold_boot_rereg() -> None:
                for delay in (5.0, 10.0):
                    if stop_event.wait(delay):
                        return
                    with contextlib.suppress(Exception):
                        icon.visible = True

            threading.Thread(target=_cold_boot_rereg, daemon=True).start()

            msg = wt.MSG()
            while not stop_event.is_set():
                if user32.PeekMessageW(ctypes.byref(msg), hwnd, 0, 0, 1):
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
                else:
                    time.sleep(0.25)
            with contextlib.suppress(Exception):
                user32.DestroyWindow(hwnd)
        except Exception as exc:
            if callable(log_fn):
                with contextlib.suppress(Exception):
                    log_fn(f"托盘 TaskbarCreated 监听线程异常退出: {exc}")

    threading.Thread(target=_watcher, name="waifu2x-taskbar-sink", daemon=True).start()


def run_tray_main_loop(
    *,
    url: str,
    stop_event: threading.Event,
    jobs_dir: Path,
    on_open_gui: Callable[[str], None],
    on_release_all_runtimes: Optional[Callable[[], Any]] = None,
    on_exit_cleanup: Optional[Callable[[], None]] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> None:
    """Run 4-item Windows system tray menu with TaskbarCreated self-healing."""
    try:
        import pystray
        from PIL import Image, ImageDraw

        img = Image.new("RGBA", (64, 64), (37, 99, 235, 255))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((6, 6, 58, 58), radius=14, fill=(37, 99, 235, 255), outline=(255, 255, 255, 220), width=3)
        draw.text((13, 21), "W2X", fill=(255, 255, 255, 255))

        def _on_open(_icon: Any, _item: Any) -> None:
            on_open_gui(url)

        def _on_open_jobs(_icon: Any, _item: Any) -> None:
            jobs_dir.mkdir(parents=True, exist_ok=True)
            if os.name == "nt":
                subprocess.Popen(
                    ["explorer.exe", str(jobs_dir.resolve())],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=0x00000008,
                )

        def _on_release_all(_icon: Any, _item: Any) -> None:
            if callable(on_release_all_runtimes):
                threading.Thread(target=on_release_all_runtimes, daemon=True).start()

        def _on_exit(icon_obj: Any, _item: Any) -> None:
            stop_event.set()
            if callable(on_exit_cleanup):
                with contextlib.suppress(Exception):
                    on_exit_cleanup()
            with contextlib.suppress(Exception):
                icon_obj.stop()

        menu = pystray.Menu(
            pystray.MenuItem("打开 Colab Waifu2x Studio", _on_open, default=True),
            pystray.MenuItem("打开输出目录", _on_open_jobs),
            pystray.MenuItem("释放全部云端算力", _on_release_all),
            pystray.MenuItem("退出程序（释放算力）", _on_exit),
        )
        icon = pystray.Icon("ColabWaifu2xStudio", img, "Colab Waifu2x Studio · 多账号云端超分", menu)

        def _watch_stop() -> None:
            stop_event.wait()
            with contextlib.suppress(Exception):
                icon.stop()

        threading.Thread(target=_watch_stop, daemon=True).start()
        _start_taskbar_created_watcher(icon, stop_event, log_fn=log_fn)
        icon.run()
    except Exception as exc:
        if callable(log_fn):
            log_fn(f"System tray unavailable ({exc}); running in background loop.")
        while not stop_event.is_set():
            time.sleep(0.4)
