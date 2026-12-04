"""Smoke tests for the CFM64 Tkinter GUI."""

from __future__ import annotations

import tkinter as tk

import pytest

from cfm64.gui import CFM64Window, _format_bytes, _format_n


def test_gui_format_helpers():
    assert _format_n(1_000_000) == "1,000,000"
    assert _format_bytes(24) == "24 B"
    assert _format_bytes(2048) == "2.0 KB"
    assert _format_bytes(8 * 1024**2) == "8.0 MB"


def test_gui_window_constructs_and_closes():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    win = CFM64Window(root)
    assert win.device.get() == "Auto"
    assert win.dtype.get() == "uint32"
    win._close()
