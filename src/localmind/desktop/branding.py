"""The taskbar shortcut, Qt window and installer share one Windows application identity."""
import ctypes
import sys
from pathlib import Path

from PySide6.QtGui import QGuiApplication, QIcon

APP_ID = "LocalMind.Desktop"
ICON = Path(__file__).parent / "assets" / "localmind.ico"


def application_icon():
    return QIcon(str(ICON))


def register_windows_app():
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p(APP_ID))


def style_caption(window):
    if sys.platform != "win32" or QGuiApplication.platformName() != "windows":
        return
    # Keep native hit testing, Snap Layouts, system menu and screen-reader controls.
    spi = ctypes.windll.user32.SystemParametersInfoW
    class HighContrast(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint), ("flags", ctypes.c_uint), ("scheme", ctypes.c_void_p)]
    scheme = HighContrast()
    scheme.size = ctypes.sizeof(scheme)
    if spi(0x42, scheme.size, ctypes.byref(scheme), 0) and scheme.flags & 1:
        return
    hwnd = ctypes.c_void_p(int(window.winId()))
    # Windows 10 understands the light caption hint; Windows 11 also accepts COLORREF colors.
    for attribute, value in ((20, 0), (35, 0xF8FAF9), (36, 0x302F22)):
        color = ctypes.c_uint32(value)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(color), ctypes.sizeof(color))
