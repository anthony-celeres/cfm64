"""Desktop interface for running and watching CFM64 permutation benchmarks."""

from __future__ import annotations

import sys
import time
import tkinter as tk
from queue import Empty, Queue
from statistics import median
from threading import Event, Thread
from tkinter import messagebox, ttk

import numpy as np

from cfm64.shuffle import FeistelPermutation


class BenchmarkStopped(Exception):
    """The user requested a stop between measurements."""


_SWEEP_SIZES = (10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000)


def _format_n(n: int) -> str:
    return f"{n:,}"


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / 1024**2:.1f} MB"


class CFM64Window:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.events: Queue[tuple[str, object]] = Queue()
        self.stop_requested = Event()
        self.running = False
        self.closing = False

        self.mode = tk.StringVar(root, "Both")
        self.device = tk.StringVar(root, "Auto")
        self.dtype = tk.StringVar(root, "uint32")
        self.max_n = tk.StringVar(root, "1,000,000")
        self.trials = tk.StringVar(root, "5")
        self.status = tk.StringVar(
            root, "Choose a mode, backend, and dataset scale, then start the benchmark."
        )
        self.count = tk.StringVar(root, "")
        self.best_speedup = tk.StringVar(root, "—")
        self.state_saving = tk.StringVar(root, "—")
        self.progress = tk.IntVar(root, 0)

        root.title("CFM64 | Permutation benchmark")
        root.geometry("920x680")
        root.minsize(720, 540)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._build_window()

    def _build_window(self) -> None:
        root = self.root
        style = ttk.Style(root)
        style.theme_use("clam")
        background, ink, muted, accent = "#eff3f8", "#14253c", "#4b6078", "#075cb6"
        root.configure(background=background)
        style.configure("Page.TFrame", background=background)
        style.configure("Panel.TFrame", background="white")
        style.configure("Panel.TLabel", background="white", foreground=ink)
        style.configure("Muted.TLabel", background="white", foreground=muted)
        style.configure(
            "Value.TLabel", background="white", foreground=ink, font=("TkDefaultFont", 17, "bold")
        )
        style.configure(
            "Title.TLabel",
            background=background,
            foreground=ink,
            font=("TkDefaultFont", 23, "bold"),
        )
        style.configure("Subtitle.TLabel", background=background, foreground=muted)
        style.configure("Action.TButton", background=accent, foreground="white", padding=(16, 7))
        style.map("Action.TButton", background=[("disabled", "#a5b4c4"), ("active", "#06488e")])
        style.configure(
            "Benchmark.Horizontal.TProgressbar",
            background=accent,
            troughcolor="#dde6f0",
            lightcolor=accent,
            darkcolor=accent,
        )
        style.configure(
            "Treeview", rowheight=24, background="white", fieldbackground="white", foreground=ink
        )
        style.configure("Treeview.Heading", background="#e7edf5", foreground=ink)

        page = ttk.Frame(root, style="Page.TFrame", padding=(22, 16))
        page.pack(fill="both", expand=True)
        page.columnconfigure(0, weight=1)
        page.rowconfigure(4, weight=1)

        header = ttk.Frame(page, style="Page.TFrame")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(header, text="CFM64", style="Title.TLabel").pack(side="left")
        ttk.Label(
            header,
            text="O(1)-state Feistel calculation (no O(N) array) vs. Fisher-Yates",
            style="Subtitle.TLabel",
        ).pack(side="left", padx=12, pady=(8, 0))

        settings = ttk.Frame(page, style="Panel.TFrame", padding=(14, 10))
        settings.grid(row=1, column=0, sticky="ew", pady=(0, 9))
        settings.columnconfigure(10, weight=1)

        self.settings: list[ttk.Widget] = []
        for column, (label, variable, values, width) in enumerate(
            (
                ("Mode", self.mode, ("Both", "CFM64 only", "Fisher-Yates only"), 16),
                ("Device", self.device, ("Auto", "CPU", "GPU"), 6),
                ("Index type", self.dtype, ("uint32", "uint64"), 7),
                ("Max N", self.max_n, ("100,000", "500,000", "1,000,000", "5,000,000", "10,000,000"), 11),
                ("Trials", self.trials, ("3", "5", "10"), 4),
            )
        ):
            ttk.Label(settings, text=label, style="Panel.TLabel").grid(row=0, column=2 * column)
            field = ttk.Combobox(
                settings, textvariable=variable, values=values, width=width, state="readonly"
            )
            field.grid(row=0, column=2 * column + 1, padx=(5, 10))
            self.settings.append(field)

        self.start_button = ttk.Button(
            settings,
            text="Start benchmark",
            style="Action.TButton",
            command=self._start,
        )
        self.start_button.grid(row=0, column=11, padx=(0, 7))
        self.stop_button = ttk.Button(settings, text="Stop", command=self._stop, state="disabled")
        self.stop_button.grid(row=0, column=12)

        summary = ttk.Frame(page, style="Panel.TFrame", padding=(14, 8))
        summary.grid(row=2, column=0, sticky="ew", pady=(0, 9))
        summary.columnconfigure((0, 1), weight=1, uniform="metric")
        for column, (label, value) in enumerate(
            (
                ("Peak speedup vs. Fisher-Yates", self.best_speedup),
                ("Memory (CFM64 state vs. FY array)", self.state_saving),
            )
        ):
            ttk.Label(summary, text=label, style="Muted.TLabel").grid(
                row=0, column=column, sticky="w"
            )
            ttk.Label(summary, textvariable=value, style="Value.TLabel").grid(
                row=1, column=column, sticky="w"
            )

        status = ttk.Frame(page, style="Page.TFrame")
        status.grid(row=3, column=0, sticky="ew", pady=(0, 9))
        status.columnconfigure(0, weight=1)
        ttk.Label(status, textvariable=self.status, style="Subtitle.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(status, textvariable=self.count, style="Subtitle.TLabel").grid(
            row=0, column=1, sticky="e"
        )
        self.bar = ttk.Progressbar(
            status,
            variable=self.progress,
            mode="determinate",
            style="Benchmark.Horizontal.TProgressbar",
        )
        self.bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(5, 0))

        results = ttk.Frame(page, style="Panel.TFrame")
        results.grid(row=4, column=0, sticky="nsew")
        results.rowconfigure(0, weight=1)
        results.columnconfigure(0, weight=1)
        self.table = ttk.Treeview(
            results,
            show="headings",
            selectmode="browse",
            columns=("n", "feistel", "fy", "speedup", "cfm_mem", "fy_state", "backend"),
        )
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(results, orient="vertical", command=self.table.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scroll.set)
        for key, title, width, anchor in (
            ("n", "Items (N)", 100, "e"),
            ("feistel", "Feistel (ms)", 105, "e"),
            ("fy", "Fisher-Yates (ms)", 120, "e"),
            ("speedup", "Speedup", 80, "e"),
            ("cfm_mem", "CFM64 Mem (state)", 145, "e"),
            ("fy_state", "FY Mem (array)", 115, "e"),
            ("backend", "Backend", 125, "w"),
        ):
            self.table.heading(key, text=title, anchor=anchor)
            self.table.column(key, width=width, minwidth=width, anchor=anchor)
        self.table.tag_configure("faster", background="#d7eff1", foreground="#124e58")
        self.table.tag_configure("alternate", background="#f5f8fc")

    def _start(self) -> None:
        if self.running:
            return
        max_n = int(self.max_n.get().replace(",", ""))
        trials = int(self.trials.get())
        mode = self.mode.get()
        device = self.device.get().lower()
        dtype = self.dtype.get()
        sizes = [s for s in _SWEEP_SIZES if s <= max_n]

        self.stop_requested.clear()
        self.running = True
        self.best_speedup.set("—")
        self.state_saving.set("Measuring…")
        self.progress.set(0)
        self.bar.configure(maximum=len(sizes))
        self.count.set(f"0 / {len(sizes)}")
        self.status.set(f"Running {mode} ({device.upper()})…")
        self.table.delete(*self.table.get_children())
        for idx, n in enumerate(sizes):
            self.table.insert(
                "",
                "end",
                iid=str(n),
                values=(_format_n(n), "—", "—", "—", "—", "—", ""),
                tags=("alternate",) if idx % 2 else (),
            )

        for control in (*self.settings, self.start_button):
            control.state(["disabled"])
        self.stop_button.state(["!disabled"])

        worker = Thread(target=self._run, args=(sizes, mode, device, dtype, trials), daemon=True)
        worker.start()
        self.root.after(80, self._poll)

    def _run(
        self, sizes: list[int], mode: str, device: str, dtype: str, trials: int
    ) -> None:
        run_cfm = mode in ("Both", "CFM64 only")
        run_fy = mode in ("Both", "Fisher-Yates only")
        try:
            rng = np.random.default_rng(42)
            peak_speedup = 0.0
            for n in sizes:
                if self.stop_requested.is_set():
                    raise BenchmarkStopped

                fm: float | None = None
                fym: float | None = None
                cfm_state_bytes: int | None = None
                cfm_buf_bytes: int | None = None
                fy_buf_bytes: int | None = None
                backend_label = "NumPy CPU"

                if run_cfm:
                    perm = FeistelPermutation(42, n, rounds=4, device=device)
                    used_gpu = perm._use_opencl(n)
                    backend_label = "OpenCL GPU" if used_gpu else "C++ ThreadPool"

                    _ = perm.permute_compute(n)
                    cfm_state_bytes = perm.state_bytes() + sys.getsizeof(perm)

                    f_times: list[float] = []
                    for _ in range(trials):
                        if self.stop_requested.is_set():
                            raise BenchmarkStopped
                        t0 = time.perf_counter()
                        _ = perm.permute_compute(n)
                        f_times.append((time.perf_counter() - t0) * 1000.0)
                    fm = median(f_times)

                if run_fy:
                    fy_out = rng.permutation(n)
                    fy_buf_bytes = int(fy_out.nbytes)

                    fy_times: list[float] = []
                    for _ in range(trials):
                        if self.stop_requested.is_set():
                            raise BenchmarkStopped
                        t0 = time.perf_counter()
                        _ = rng.permutation(n)
                        fy_times.append((time.perf_counter() - t0) * 1000.0)
                    fym = median(fy_times)
                    if not run_cfm:
                        backend_label = "NumPy CPU"

                speedup: float | None = (
                    (fym / fm) if (fm is not None and fym is not None and fm > 0) else None
                )
                if speedup is not None:
                    peak_speedup = max(peak_speedup, speedup)
                self.events.put(
                    (
                        "row",
                        (n, fm, fym, speedup, cfm_state_bytes, cfm_buf_bytes, fy_buf_bytes, backend_label),
                    )
                )
            self.events.put(("complete", peak_speedup))
        except BenchmarkStopped:
            self.events.put(("stopped", None))
        except Exception as exc:
            self.events.put(("error", str(exc) or type(exc).__name__))

    def _poll(self) -> None:
        while True:
            try:
                event, value = self.events.get_nowait()
            except Empty:
                self.root.after(80, self._poll)
                return
            if event == "row":
                (
                    n,
                    fm,
                    fym,
                    speedup,
                    cfm_state_bytes,
                    cfm_buf_bytes,
                    fy_buf_bytes,
                    backend_label,
                ) = value  # type: ignore[misc]
                row_id = str(n)
                cfm_mem_str = _format_bytes(cfm_state_bytes) if cfm_state_bytes is not None else "—"
                fy_mem_str = _format_bytes(fy_buf_bytes) if fy_buf_bytes is not None else "—"
                self.table.item(
                    row_id,
                    values=(
                        _format_n(n),
                        f"{fm:.2f}" if fm is not None else "—",
                        f"{fym:.2f}" if fym is not None else "—",
                        f"{speedup:.2f}x" if speedup is not None else "—",
                        cfm_mem_str,
                        fy_mem_str,
                        backend_label,
                    ),
                    tags=("faster",) if (speedup is not None and speedup >= 1.0) else (),
                )
                done = self.progress.get() + 1
                self.progress.set(done)
                self.count.set(f"{done} / {int(self.bar['maximum'])}")
                if speedup is not None:
                    self.best_speedup.set(f"{max(speedup, self._current_peak()):.2f}x")
                if cfm_mem_str != "—" and fy_mem_str != "—":
                    self.state_saving.set(f"{cfm_mem_str} vs. {fy_mem_str}")
                elif cfm_mem_str != "—":
                    self.state_saving.set(cfm_mem_str)
                elif fy_mem_str != "—":
                    self.state_saving.set(f"FY: {fy_mem_str}")
                self.status.set(f"Completed N = {_format_n(n)} ({backend_label})")
            else:
                self._finish(event, value)
                return

    def _current_peak(self) -> float:
        raw = self.best_speedup.get().rstrip("x")
        try:
            return float(raw)
        except ValueError:
            return 0.0

    def _finish(self, event: str, value: object) -> None:
        self.running = False
        if self.closing:
            self.root.destroy()
            return
        for control in (*self.settings, self.start_button):
            control.state(["!disabled"])
        self.stop_button.state(["disabled"])
        if event == "complete":
            self.status.set("Benchmark complete.")
        elif event == "error":
            self.status.set("Benchmark failed.")
            messagebox.showerror("Benchmark failed", str(value), parent=self.root)
        else:
            self.status.set("Benchmark stopped.")

    def _stop(self) -> None:
        self.stop_requested.set()
        self.stop_button.state(["disabled"])
        self.status.set("Stopping after the current measurement…")

    def _close(self) -> None:
        if self.running:
            self.closing = True
            self._stop()
        else:
            self.root.destroy()


def main() -> None:
    root = tk.Tk()
    CFM64Window(root)
    root.mainloop()


if __name__ == "__main__":
    main()
