"""The main window's progress tree and the log under it.

The tree shows the run O4_Progress keeps: the run itself, its tiles, each
tile's steps, and under a step its parts (Step 3's downloads and
conversions) and its issues. Rows open while they run and fold away when
they are done, until the user opens or closes one by hand, which the panel
then leaves alone.

The log keeps every line with the tile and step that printed it. Selecting
a row shows only that row's lines; selecting the run row shows them all.
Right-click offers to retry what failed or has issues.
"""

import collections
import re
import time
import tkinter as tk
import tkinter.ttk as ttk
from tkinter import END, N, S, E, W, VERTICAL

import O4_Progress as PROG
import O4_GUI_Theme as THEME

STATE_MARKS = {
    PROG.QUEUED: "·",
    PROG.WAITING: "◷",
    PROG.RUNNING: "▶",
    PROG.DONE: "✓",
    PROG.ISSUES: "⚠",
    PROG.FAILED: "✗",
    PROG.SKIPPED: "–",
    PROG.STOPPED: "■",
}
RETRYABLE = (PROG.FAILED, PROG.ISSUES, PROG.STOPPED)

COLORS = {
    "light": {
        PROG.RUNNING: "#0b4fa8", PROG.WAITING: "#8a5a00",
        PROG.ISSUES: "#a85d00", PROG.FAILED: "#b00020",
        PROG.STOPPED: "#a85d00", PROG.QUEUED: "#6b6b6b", PROG.SKIPPED: "#6b6b6b",
        PROG.DONE: "#1d6b2a", "dim": "#7a7a7a", "warn": "#a85d00", "error": "#b00020",
        "gpu": "#6f2dbd", "cpu": "#0b4fa8", "post": "#1d6b2a",
    },
    "dark": {
        PROG.RUNNING: "#8cc4ff", PROG.WAITING: "#e6c36a",
        PROG.ISSUES: "#f0b45a", PROG.FAILED: "#ff7a7a",
        PROG.STOPPED: "#f0b45a", PROG.QUEUED: "#8a958a", PROG.SKIPPED: "#8a958a",
        PROG.DONE: "#9ad89a", "dim": "#7f8a7f", "warn": "#f0b45a", "error": "#ff7a7a",
        "gpu": "#d59bff", "cpu": "#8cc4ff", "post": "#9ad89a",
    },
}

# Whole words only: "RuntimeError: ..." in an issue is a warning, not an error line.
_ERROR_RE = re.compile(r"\bERROR\b|^\s*Traceback", re.IGNORECASE)
_WARN_RE = re.compile(r"\bWARNING\b|\bfailed\b", re.IGNORECASE)

BAR_WIDTH = 16
LOG_KEEP = 200000        # lines kept for filtering
LOG_SHOWN_MAX = 60000    # lines in the Text widget before the oldest go


def text_bar(fraction):
    fraction = max(0.0, min(1.0, fraction))
    full = int(round(fraction * BAR_WIDTH))
    return "█" * full + "░" * (BAR_WIDTH - full)


def _measure(done, total, pct):
    """'███░░ 12/64' from counts, '███░░ 71%' from a percentage, '' from nothing."""
    if total:
        done = done or 0
        return f"{text_bar(done / total)} {done}/{total}"
    if pct is not None:
        return f"{text_bar(pct / 100.0)} {int(pct)}%"
    return ""


def _short_measure(done, total, pct):
    """Compact inline progress text without an ASCII bar: '12/64' or '71%'."""
    if total:
        return f"{done or 0}/{total}"
    if pct is not None:
        return f"{int(pct)}%"
    return ""


def _short_step_summary(step):
    """Compact readout for a running step (used in lane chips & tile rows)."""
    name = step["name"]
    m = _short_measure(step.get("done"), step.get("total"), step.get("pct"))
    parts = []
    for p in step.get("parts") or ():
        pm = _short_measure(p.get("done"), p.get("total"), p.get("pct"))
        if pm:
            label = p["label"]
            if label == "Download":
                parts.append(f"↓{pm}")
            elif label == "Convert":
                parts.append(f"⚙{pm}")
            else:
                parts.append(f"{label} {pm}")
    if parts:
        return f"{name} " + " ".join(parts)
    if m:
        return f"{name} {m}"
    note = (step.get("note") or "").strip()
    if note:
        return f"{name} {note[:24]}"
    return name


def log_prefix(tile, step):
    if tile is None:
        return ""
    name = PROG.STEP_NAMES.get(step, step) if step else ""
    return f"{tile} {name:<6}│ "


class ProgressPanel:
    """Active lanes strip + tree on top, log below, in a vertical paned window."""

    def __init__(self, parent, on_retry):
        self.on_retry = on_retry
        self.colors = COLORS.get(THEME.ui_theme, COLORS["light"])
        palette = THEME.palette()
        self.palette = palette

        self.paned = tk.PanedWindow(
            parent, orient=VERTICAL, sashwidth=6, bd=0,
            bg=palette["background"], sashrelief="flat",
        )

        # ── Tree + Active Lanes strip ───────────────────────────────────────
        tree_frame = tk.Frame(self.paned, **THEME.frame_options())
        tree_frame.rowconfigure(1, weight=1)
        tree_frame.columnconfigure(0, weight=1)

        self.lanes_frame = tk.Frame(
            tree_frame, bg=palette["panel_background"],
            highlightthickness=1, highlightbackground=palette["border"],
            padx=6, pady=3,
        )
        self.lanes_frame.grid(row=0, column=0, columnspan=2, sticky=E + W, pady=(0, 2))
        self.lanes_frame.grid_remove()
        self._lanes_sig = None

        style = ttk.Style()
        style.configure(
            "Progress.Treeview",
            font="TkFixedFont",
            rowheight=22,
            background=palette["entry_background"],
            fieldbackground=palette["entry_background"],
            foreground=palette["foreground"],
        )
        style.map(
            "Progress.Treeview",
            background=[("selected", palette["select_background"])],
            foreground=[("selected", palette["select_foreground"])],
        )
        style.configure(
            "Progress.Treeview.Heading",
            background=palette["button_background"],
            foreground=palette["button_foreground"],
        )
        self.tree = ttk.Treeview(
            tree_frame, columns=("progress", "time"), style="Progress.Treeview",
            selectmode="browse", height=8,
        )
        self.tree.heading("#0", text="Build", anchor=W)
        self.tree.heading("progress", text="Progress", anchor=W)
        self.tree.heading("time", text="Elapsed", anchor=E)
        self.tree.column("#0", width=290, minwidth=150, stretch=False)
        self.tree.column("progress", width=520, minwidth=200, stretch=True)
        self.tree.column("time", width=80, minwidth=60, stretch=False, anchor=E)
        for state in STATE_MARKS:
            self.tree.tag_configure(state, foreground=self.colors[state])
        self.tree.tag_configure("gpu", foreground=self.colors["gpu"])
        self.tree.tag_configure("note", foreground=self.colors["dim"])
        tree_scroll = ttk.Scrollbar(tree_frame, orient=VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.grid(row=1, column=0, sticky=N + S + E + W)
        tree_scroll.grid(row=1, column=1, sticky=N + S)
        self.paned.add(tree_frame, minsize=60, height=250, stretch="always")

        # ── Log ─────────────────────────────────────────────────────────────
        log_frame = tk.Frame(self.paned, **THEME.frame_options())
        log_frame.rowconfigure(1, weight=1)
        log_frame.columnconfigure(0, weight=1)
        bar = tk.Frame(log_frame, **THEME.frame_options())
        bar.grid(row=0, column=0, columnspan=2, sticky=E + W)
        self.filter_label = tk.Label(bar, anchor=W, text="Log: everything", **THEME.label_options())
        self.filter_label.pack(side="left", padx=2)
        self.show_all_button = ttk.Button(
            bar, text="Show all", takefocus=False, style="Flat.TButton",
            command=self.show_all,
        )
        self.active_first_var = tk.BooleanVar(value=True)
        self.active_first_check = ttk.Checkbutton(
            bar, text="Active first", variable=self.active_first_var,
            takefocus=False, command=self._on_sort_toggle,
        )
        self.active_first_check.pack(side="right", padx=4)
        self.console = tk.Text(log_frame, bd=0, padx=6, pady=4, font="TkFixedFont", **THEME.text_options())
        self.console.tag_configure("dim", foreground=self.colors["dim"])
        self.console.tag_configure("warn", foreground=self.colors["warn"])
        self.console.tag_configure("error", foreground=self.colors["error"])
        log_scroll = ttk.Scrollbar(log_frame, orient=VERTICAL, command=self.console.yview)
        self.console.configure(yscrollcommand=log_scroll.set)
        self.console.grid(row=1, column=0, sticky=N + S + E + W)
        log_scroll.grid(row=1, column=1, sticky=N + S)
        self.paned.add(log_frame, minsize=80, stretch="always")

        self.lines = collections.deque(maxlen=LOG_KEEP)
        self.filter = None          # None, (tile, None) or (tile, step)
        self.shown = 0

        self.rows = {}              # iid -> (text, values, tags) as last drawn
        self.user_set = set()       # iids opened or closed by hand
        self.run_id = None
        self.last_version = -1
        self.last_second = -1
        self.snap = None
        self.tree.bind("<<TreeviewSelect>>", self._on_select)
        self.tree.bind("<<TreeviewOpen>>", self._on_toggle)
        self.tree.bind("<<TreeviewClose>>", self._on_toggle)
        self.tree.bind("<Button-3>", self._on_right_click)
        self.menu = tk.Menu(self.tree, tearoff=0)

    # ── Log ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _line_tag(text):
        if _ERROR_RE.search(text):
            return "error"
        if _WARN_RE.search(text):
            return "warn"
        return None

    def _matches(self, tile, step):
        if self.filter is None:
            return True
        ftile, fstep = self.filter
        if tile != ftile:
            return False
        return fstep is None or step == fstep

    def _insert(self, tile, step, text):
        at_end = self.console.yview()[1] >= 0.999
        prefix = log_prefix(tile, step) if text.strip() else ""
        if prefix:
            self.console.insert(END, prefix, "dim")
        self.console.insert(END, text, self._line_tag(text))
        self.shown += 1
        if self.shown > LOG_SHOWN_MAX:
            drop = self.shown - LOG_SHOWN_MAX + LOG_SHOWN_MAX // 10
            self.console.delete("1.0", f"{drop + 1}.0")
            self.shown -= drop
        return at_end

    def add_lines(self, entries):
        """Append (tile, step, text) lines; text ends with a newline."""
        follow = False
        for tile, step, text in entries:
            self.lines.append((tile, step, text))
            if self._matches(tile, step):
                follow = self._insert(tile, step, text) or follow
        if follow:
            self.console.see(END)

    def clear_log(self):
        self.lines.clear()
        self.console.delete("1.0", END)
        self.shown = 0

    def _set_filter(self, new):
        if new == self.filter:
            return
        self.filter = new
        if new is None:
            self.filter_label.config(text="Log: everything")
            self.show_all_button.pack_forget()
        else:
            tile, step = new
            label = tile + (" " + PROG.STEP_NAMES.get(step, step) if step else "")
            self.filter_label.config(text=f"Log: {label} only")
            self.show_all_button.pack(side="left", padx=6)
        self.console.delete("1.0", END)
        self.shown = 0
        # Consecutive lines with the same tag go in as one insert.
        chunk, chunk_tag = [], None

        def flush():
            if chunk:
                self.console.insert(END, "".join(chunk), chunk_tag)
                chunk.clear()

        kept = [entry for entry in self.lines if self._matches(entry[0], entry[1])]
        for tile, step, text in kept[-LOG_SHOWN_MAX:]:
            for piece, tag in (
                (log_prefix(tile, step) if text.strip() else "", "dim"),
                (text, self._line_tag(text)),
            ):
                if not piece:
                    continue
                if tag != chunk_tag:
                    flush()
                    chunk_tag = tag
                chunk.append(piece)
            self.shown += 1
        flush()
        self.console.see(END)

    def show_all(self):
        self.tree.selection_remove(self.tree.selection())
        self._set_filter(None)

    def _on_select(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        iid = selection[0]
        kind, _, rest = iid.partition(":")
        if kind == "t":
            self._set_filter((rest, None))
        elif kind in ("s", "p", "i"):
            tile, key = rest.split(":")[:2]
            self._set_filter((tile, key))
        else:
            self._set_filter(None)

    # ── Tree & Lanes ────────────────────────────────────────────────────────
    def _on_toggle(self, _event=None):
        iid = self.tree.focus()
        if iid:
            self.user_set.add(iid)

    def _on_sort_toggle(self):
        if self.snap is not None:
            self._draw(self.snap)

    def focus_step(self, tile_name, step_key=None):
        """Select a tile or step row in the tree and filter the log to it."""
        tid = f"t:{tile_name}"
        sid = f"s:{tile_name}:{step_key}" if step_key else None
        if self.tree.exists("run"):
            self.tree.item("run", open=True)
        if self.tree.exists(tid):
            self.tree.item(tid, open=True)
        target = sid if (sid and self.tree.exists(sid)) else tid
        if self.tree.exists(target):
            self.tree.selection_set(target)
            self.tree.see(target)
            self._on_select()

    def _draw_lanes(self, run):
        """Render the compact GPU / CPU active-worker strip above the tree."""
        if run is None or run.get("state") != PROG.RUNNING:
            if self._lanes_sig is not None:
                self._lanes_sig = None
                self.lanes_frame.grid_remove()
            return
        lanes = run.get("lanes") or {}
        gpu_items = lanes.get("gpu") or []
        cpu_items = lanes.get("cpu") or []
        post_items = lanes.get("post") or []
        gpu_waiting = int(lanes.get("gpu_waiting") or 0)
        prep_cap = int(lanes.get("prep_capacity") or 1)
        has_gpu_steps = any(
            s.get("lane") == "gpu"
            for t in run.get("tiles") or ()
            for s in t.get("steps") or ()
        )

        # Group concurrent GPU steps on the same tile (e.g. BLD + VEG together).
        gpu_chips = []
        by_tile = {}
        for item in gpu_items:
            by_tile.setdefault(item["tile"], []).append(item)
        for tname, entries in by_tile.items():
            summary = " · ".join(_short_step_summary(e) for e in entries)
            gpu_chips.append((tname, entries[0]["step"], f"▶ {tname} {summary}"))

        cpu_chips = []
        for item in cpu_items:
            cpu_chips.append(
                (item["tile"], item["step"], f"▶ {item['tile']} {_short_step_summary(item)}", "cpu")
            )
        for item in post_items:
            cpu_chips.append(
                (item["tile"], item["step"], f"▶ {item['tile']} {_short_step_summary(item)}", "post")
            )

        sig = (
            has_gpu_steps,
            tuple(gpu_chips),
            gpu_waiting,
            prep_cap,
            len(cpu_items),
            tuple(cpu_chips),
        )
        if sig == self._lanes_sig:
            return
        self._lanes_sig = sig

        for child in self.lanes_frame.winfo_children():
            child.destroy()

        bg = self.palette["panel_background"]
        chip_bg = self.palette["button_background"]
        chip_hover = self.palette["hover_background"]

        def _make_chip(parent, text, fg, tile_name, step_key):
            lbl = tk.Label(
                parent, text=text, bg=chip_bg, fg=fg,
                font="TkFixedFont", padx=6, pady=1, cursor="hand2",
            )
            lbl.pack(side="left", padx=(4, 0))
            lbl.bind("<Button-1>", lambda _e, t=tile_name, s=step_key: self.focus_step(t, s))
            lbl.bind("<Enter>", lambda _e, w=lbl: w.configure(bg=chip_hover))
            lbl.bind("<Leave>", lambda _e, w=lbl: w.configure(bg=chip_bg))

        if has_gpu_steps or gpu_chips or gpu_waiting:
            gpu_row = tk.Frame(self.lanes_frame, bg=bg)
            gpu_row.pack(fill="x", pady=(0, 2))
            tk.Label(
                gpu_row, text="GPU", width=9, anchor=W,
                bg=bg, fg=self.colors["gpu"], font=THEME.SMALL_FONT,
            ).pack(side="left")
            if gpu_chips:
                for tname, skey, text in gpu_chips:
                    _make_chip(gpu_row, text, self.colors["gpu"], tname, skey)
            else:
                tk.Label(
                    gpu_row, text="· idle", bg=bg, fg=self.colors["dim"],
                    font="TkFixedFont",
                ).pack(side="left", padx=(4, 0))
            if gpu_waiting:
                tk.Label(
                    gpu_row,
                    text=f"◷ {gpu_waiting} waiting for GPU",
                    bg=bg, fg=self.colors[PROG.WAITING],
                    font="TkFixedFont",
                ).pack(side="right", padx=(6, 2))

        cpu_row = tk.Frame(self.lanes_frame, bg=bg)
        cpu_row.pack(fill="x")
        tk.Label(
            cpu_row, text=f"CPU {len(cpu_items)}/{prep_cap}", width=9, anchor=W,
            bg=bg, fg=self.colors["cpu"], font=THEME.SMALL_FONT,
        ).pack(side="left")
        if cpu_chips:
            for tname, skey, text, lane_kind in cpu_chips:
                _make_chip(cpu_row, text, self.colors[lane_kind], tname, skey)
        else:
            tk.Label(
                cpu_row, text="· idle", bg=bg, fg=self.colors["dim"],
                font="TkFixedFont",
            ).pack(side="left", padx=(4, 0))

        self.lanes_frame.grid()

    def refresh(self):
        """Redraw when the run changed, and every second while it runs."""
        now_second = int(time.time())
        version = PROG.version()
        running = bool(self.snap and self.snap.get("run") and self.snap["run"]["state"] == PROG.RUNNING)
        if version == self.last_version and not (running and now_second != self.last_second):
            return
        self.last_version = version
        self.last_second = now_second
        self.snap = PROG.snapshot()
        self._draw(self.snap)

    def _draw(self, snap):
        run = snap.get("run")
        wanted = []   # (iid, parent, text, values, tags, open_by_default)
        if run is not None:
            if run["started"] != self.run_id:
                self._reset()
                self.run_id = run["started"]
            self._run_rows(run, wanted)
        self._draw_lanes(run)
        for nbr, pct in sorted(snap.get("loose", {}).items()):
            wanted.append((f"loose:{nbr}", "", "Working", (_measure(None, None, pct), ""), (PROG.RUNNING,), False))
        self._sync(wanted)

    def _reset(self):
        self.tree.delete(*self.tree.get_children(""))
        self.rows.clear()
        self.user_set.clear()
        self._lanes_sig = None

    def _ordered_tiles(self, tiles):
        if not self.active_first_var.get():
            return tiles
        def _rank(tile):
            if tile.get("phase") == "gpu":
                return 0
            st = tile["state"]
            if st == PROG.RUNNING:
                return 1
            if st == PROG.WAITING:
                return 2
            if st == PROG.QUEUED:
                return 3
            return 4
        return sorted(tiles, key=_rank)

    def _run_rows(self, run, wanted):
        tiles = run["tiles"]
        n = len(tiles)
        finished = sum(1 for t in tiles if t["state"] in (PROG.DONE, PROG.ISSUES, PROG.SKIPPED))
        running = sum(1 for t in tiles if t["state"] == PROG.RUNNING)
        waiting = sum(1 for t in tiles if t["state"] == PROG.WAITING)
        with_issues = sum(1 for t in tiles if t["state"] == PROG.ISSUES)
        failed = sum(1 for t in tiles if t["state"] == PROG.FAILED)
        counts = [f"{finished}/{n} tile{'s' if n != 1 else ''}"]
        if running:
            counts.append(f"{running} running")
        if waiting:
            counts.append(f"◷ {waiting} waiting")
        if with_issues:
            counts.append(f"⚠ {with_issues} with issues")
        if failed:
            counts.append(f"✗ {failed} failed")
        if run["state"] == PROG.STOPPED:
            counts.append("stopped")
        elif run["state"] == PROG.DONE:
            counts.append("finished")
        state = run["state"] if run["state"] != PROG.DONE else (
            PROG.FAILED if failed else PROG.ISSUES if with_issues else PROG.DONE
        )
        wanted.append((
            "run", "", run["title"],
            (f"{text_bar(finished / n if n else 1)}  " + " · ".join(counts),
             PROG.format_elapsed(run["elapsed"])),
            (state,), True,
        ))
        for tile in self._ordered_tiles(tiles):
            self._tile_rows(tile, wanted)

    def _tile_rows(self, tile, wanted):
        tid = f"t:{tile['name']}"
        chips = " ".join(f"{s['name']}{STATE_MARKS[s['state']]}" for s in tile["steps"])
        live = [
            _short_step_summary(s)
            for s in tile["steps"]
            if s["state"] == PROG.RUNNING
        ]
        if live:
            chips += "   [" + " · ".join(live) + "]"
        elif tile["state"] == PROG.WAITING and tile.get("wait_reason"):
            chips += f"   (waiting: {tile['wait_reason']})"
        issues = sum(len(s["issues"]) for s in tile["steps"])
        if issues:
            chips += f"   ⚠{issues}"
        mark = STATE_MARKS[tile["state"]]
        tag = "gpu" if tile.get("phase") == "gpu" else tile["state"]
        wanted.append((
            tid, "run", f"{mark} {tile['name']}",
            (chips, PROG.format_elapsed(tile["elapsed"])),
            (tag,), tile["state"] == PROG.RUNNING,
        ))
        for step in tile["steps"]:
            self._step_rows(tile["name"], tid, step, wanted)

    def _step_rows(self, tile_name, parent, step, wanted):
        sid = f"s:{tile_name}:{step['key']}"
        state = step["state"]
        measure = _measure(step["done"], step["total"], step["pct"])
        if state == PROG.RUNNING:
            progress = measure or "running"
        elif state == PROG.WAITING:
            reason = step.get("wait_reason") or ""
            progress = f"waiting ({reason})" if reason else "waiting"
        elif state == PROG.QUEUED:
            progress = ""
        elif state == PROG.SKIPPED:
            progress = "done earlier"
        else:
            progress = {PROG.DONE: "done", PROG.ISSUES: "done with issues",
                        PROG.FAILED: "failed", PROG.STOPPED: "stopped"}[state]
            if step["total"]:
                progress += f"  ({step['done'] or 0}/{step['total']})"
        if step["issues"]:
            progress += f"   ⚠{len(step['issues'])}"
        if step["note"] and state == PROG.RUNNING:
            progress += f"   {step['note']}"
        tag = "gpu" if (state == PROG.RUNNING and step.get("lane") == "gpu") else state
        wanted.append((
            sid, parent, f"{STATE_MARKS[state]} {step['name']}",
            (progress, PROG.format_elapsed(step["elapsed"])),
            (tag,), state == PROG.RUNNING,
        ))
        if state == PROG.RUNNING:
            for part in step["parts"]:
                wanted.append((
                    f"p:{tile_name}:{step['key']}:{part['label']}", sid, part["label"],
                    (_measure(part["done"], part["total"], part["pct"]), ""), ("note",), False,
                ))
        for index, (item, stage, message) in enumerate(step["issues"]):
            wanted.append((
                f"i:{tile_name}:{step['key']}:{index}", sid, f"⚠ {item}",
                (f"{stage}: {message}", ""), (PROG.ISSUES,), False,
            ))

    def _sync(self, wanted):
        keep = {row[0] for row in wanted}
        for iid in list(self.rows):
            if iid not in keep and self.tree.exists(iid):
                self.tree.delete(iid)
        for iid in list(self.rows):
            if iid not in keep:
                self.rows.pop(iid, None)
                self.user_set.discard(iid)
        index_in = collections.Counter()
        for iid, parent, text, values, tags, opened in wanted:
            index = index_in[parent]
            index_in[parent] += 1
            drawn = (text, values, tags)
            if iid not in self.rows or not self.tree.exists(iid):
                self.tree.insert(parent, index, iid=iid, text=text, values=values, tags=tags)
            else:
                if self.rows[iid] != drawn:
                    self.tree.item(iid, text=text, values=values, tags=tags)
                if self.tree.parent(iid) != parent or self.tree.index(iid) != index:
                    self.tree.move(iid, parent, index)
            self.rows[iid] = drawn
            if iid not in self.user_set and self.tree.item(iid, "open") != opened:
                self.tree.item(iid, open=opened)

    # ── Retry ───────────────────────────────────────────────────────────────
    def _retry_targets(self, iid):
        """{(lat, lon): [step keys]} the row's retry would run, or {}."""
        run = (self.snap or {}).get("run")
        if run is None:
            return {}
        targets = {}
        kind, _, rest = iid.partition(":")
        parts = rest.split(":") if rest else []
        for tile in run["tiles"]:
            if kind in ("t", "s", "i") and tile["name"] != parts[0]:
                continue
            for step in tile["steps"]:
                if kind in ("s", "i") and step["key"] != parts[1]:
                    continue
                if kind == "i" or step["state"] in RETRYABLE:
                    targets.setdefault((tile["lat"], tile["lon"]), []).append(step["key"])
        return targets

    def _on_right_click(self, event):
        iid = self.tree.identify_row(event.y)
        if not iid or iid.startswith(("loose", "p:")):
            return
        self.tree.selection_set(iid)
        targets = self._retry_targets(iid)
        run = (self.snap or {}).get("run") or {}
        busy = run.get("state") == PROG.RUNNING
        n_steps = sum(len(v) for v in targets.values())
        self.menu.delete(0, END)
        if not targets:
            self.menu.add_command(label="Nothing to retry here", state="disabled")
        else:
            label = {
                "run": f"Retry every failed step and issue ({n_steps} step{'s' if n_steps != 1 else ''})",
                "t": f"Retry this tile's failed steps and issues ({n_steps})",
                "s": "Retry this step",
                "i": "Retry this step (redoes this item)",
            }[iid.partition(":")[0]]
            self.menu.add_command(
                label=label + ("  - wait for the build to end" if busy else ""),
                state="disabled" if busy else "normal",
                command=lambda: self.on_retry(targets, dict(run.get("launch") or {})),
            )
        try:
            self.menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.menu.grab_release()
