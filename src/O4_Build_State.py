"""Per-run journals for batch tile builds.

A batch over a few dozen tiles runs for many hours, so it has to survive a
crash, a reboot, or the window being closed.  Pressing Stop is different: the
user is done with that batch, and its journal is dropped.  Every step that finishes is written to a small
JSON journal; a later run reads it back and skips the work that is already on
disk instead of starting from the top.  The journal records *steps*, not
tiles: a batch stopped after the mesh of the seventh tile resumes at that
tile's water masks, not at its vector data.

Several copies of Ortho4XP are commonly run side by side on different tiles,
so each run owns its own journal under ``build_state/`` rather than sharing
one file.  A journal names the process that owns it, and one whose owner is
still running is never offered for resume - otherwise a second instance would
cheerfully start rebuilding the tiles the first one is part-way through.

Ownership is established by the filename, which is handed over with a single
atomic rename, so two instances racing for the same abandoned journal cannot
both win.
"""

import json
import os
import threading
import time
import uuid

import O4_File_Names as FNAMES
import O4_UI_Utils as UI

VERSION = 2

# Ordered as build_tile_list runs them.
STEPS = (
    "osm",
    "mesh",
    "mask",
    "dsf",
    "color",
    "clouds",
    "ovl",
    "bld_overlay",
    "veg_overlay",
    "grass_overlay",
)

STEP_LABELS = {
    "osm": "Assemble vector data",
    "mesh": "Triangulate 3D mesh",
    "mask": "Draw water masks",
    "dsf": "Build imagery/DSF",
    "color": "Colour correction",
    "clouds": "Cloud removal",
    "ovl": "Extract overlays",
    "bld_overlay": "Building overlay",
    "veg_overlay": "Vegetation overlay",
    "grass_overlay": "Grass overlay",
}

# Step keys written by builds from before the overlay steps were renamed.
_RENAMED_STEPS = {
    "sfr_bld": "bld_overlay",
    "sfr_veg": "veg_overlay",
}

# The owner touches its journal on this cadence. Only consulted when psutil is
# missing and the owning process cannot be interrogated directly.
HEARTBEAT_S = 30
STALE_AFTER_S = 150

_PREFIX = "batch-"
_SUFFIX = ".json"
# Single-file journal written by the first version of this feature.
_LEGACY_FILE = ".batch_build_state.json"

_lock = threading.RLock()
_state = None
_state_path = None
_heartbeat_stop = None


################################################################################
def state_dir():
    return FNAMES.user_path("build_state")


def journal_path():
    """The journal this process owns, or None when no batch is running."""
    return _state_path


################################################################################
# Ownership.
#
# psutil answers "is that process still there" exactly, and the recorded
# creation time rules out a recycled pid. Without it we fall back to the
# owner's heartbeat, which is also what identifies a journal carried over from
# the single-file layout: those have no owner at all.

def _psutil():
    try:
        import psutil
        return psutil
    except Exception:
        return None


def _owner_block():
    owner = {"pid": os.getpid(), "created": None}
    ps = _psutil()
    if ps is not None:
        try:
            owner["created"] = ps.Process(os.getpid()).create_time()
        except Exception:
            pass
    return owner


def owner_is_alive(state, path):
    """True when a live process is still working through the journal.

    A run that ended - normally, on Stop, or on an error - releases its
    journal, so only one still marked "running" can have an owner. That covers
    the case of a batch stopped and resumed inside a single session, where the
    pid is very much alive but no longer building anything.
    """
    if state.get("status") != "running":
        return False
    owner = state.get("owner") or {}
    pid = owner.get("pid")
    created = owner.get("created")
    ps = _psutil()
    if ps is not None and pid:
        try:
            process = ps.Process(int(pid))
        except Exception:
            return False
        if created is None:
            return True
        try:
            return abs(process.create_time() - float(created)) < 1.0
        except Exception:
            return False
    try:
        return (time.time() - os.path.getmtime(path)) < STALE_AFTER_S
    except OSError:
        return False


def _heartbeat(path, stop):
    while not stop.wait(HEARTBEAT_S):
        try:
            os.utime(path, None)
        except OSError:
            return


def _start_heartbeat_locked():
    global _heartbeat_stop
    _heartbeat_stop = threading.Event()
    threading.Thread(
        target=_heartbeat,
        args=(_state_path, _heartbeat_stop),
        name="build-journal-heartbeat",
        daemon=True,
    ).start()


def _stop_heartbeat_locked():
    global _heartbeat_stop
    if _heartbeat_stop is not None:
        _heartbeat_stop.set()
        _heartbeat_stop = None


################################################################################
def _key(lat, lon):
    return FNAMES.short_latlon(lat, lon)


def _new_journal_path():
    return os.path.join(
        state_dir(),
        "%s%d-%s%s" % (_PREFIX, os.getpid(), uuid.uuid4().hex[:8], _SUFFIX),
    )


def _tile_steps_entry(tile_steps):
    """{(lat, lon): steps} as the journal keeps it, or None for one step set."""
    if tile_steps is None:
        return None
    return {
        _key(lat, lon): [step for step in STEPS if step in wanted]
        for (lat, lon), wanted in tile_steps.items()
    }


def tile_steps_of(state):
    """{(lat, lon): set of steps} of a batch that builds each tile its own
    steps (an airport batch), or None when every tile runs the batch's steps."""
    entry = (state or {}).get("tile_steps")
    if entry is None:
        return None
    return {
        (int(lat), int(lon)): set(entry.get(_key(lat, lon), ()))
        for lat, lon in state.get("tiles", [])
    }


def _steps_for(state, lat, lon):
    entry = state.get("tile_steps")
    if entry is None:
        return state.get("steps", [])
    return entry.get(_key(lat, lon), [])


def _blank(list_lat_lon, steps, custom_build_dir, override_cfg, tile_steps=None):
    return {
        "version": VERSION,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
        "owner": _owner_block(),
        "custom_build_dir": custom_build_dir or "",
        "override_cfg": bool(override_cfg),
        "steps": [step for step in STEPS if steps.get(step)],
        "tiles": [[int(lat), int(lon)] for (lat, lon) in list_lat_lon],
        "tile_steps": _tile_steps_entry(tile_steps),
        "progress": {},
    }


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
    except Exception:
        return None
    if not isinstance(state, dict) or state.get("version") != VERSION:
        return None
    if not state.get("tiles") or not state.get("steps"):
        return None
    return _rename_legacy_steps(state)


def _rename_legacy_steps(state):
    """Translate pre-rename step keys so an older journal can still resume."""
    state["steps"] = [_RENAMED_STEPS.get(step, step) for step in state["steps"]]
    progress = state.get("progress")
    if isinstance(progress, dict):
        for key, done in progress.items():
            if isinstance(done, list):
                progress[key] = [_RENAMED_STEPS.get(step, step) for step in done]
    return state


def _write(path, state):
    """Dump a journal atomically so a kill mid-write cannot corrupt it."""
    state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_path = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp_path, path)
    except Exception as exc:
        UI.vprint(2, "Could not write the build journal:", exc)


def _write_locked():
    if _state is not None and _state_path:
        _write(_state_path, _state)


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except Exception as exc:
        UI.vprint(2, "Could not remove the build journal:", exc)


################################################################################
def _migrate_legacy():
    """Move a single-file journal from the first version into the directory.

    It keeps no owner, so its heartbeat decides whether it is still live: an
    instance from before the upgrade that is still writing it stays hidden.
    """
    legacy = FNAMES.user_path(_LEGACY_FILE)
    if not os.path.isfile(legacy):
        return
    try:
        with open(legacy, encoding="utf-8") as f:
            state = json.load(f)
    except Exception:
        _remove(legacy)
        return
    if isinstance(state, dict) and state.get("tiles") and state.get("steps"):
        state["version"] = VERSION
        state.setdefault("owner", None)
        target = os.path.join(
            state_dir(), "%slegacy-%s%s" % (_PREFIX, uuid.uuid4().hex[:8], _SUFFIX)
        )
        _write(target, state)
    _remove(legacy)


def scan():
    """Every readable journal on disk as (path, state), newest batch first."""
    _migrate_legacy()
    entries = []
    try:
        names = os.listdir(state_dir())
    except OSError:
        return entries
    for name in names:
        if not name.startswith(_PREFIX) or not name.endswith(_SUFFIX):
            continue
        path = os.path.join(state_dir(), name)
        state = _read(path)
        if state is not None:
            entries.append((path, state))
    entries.sort(key=lambda item: item[1].get("started", ""), reverse=True)
    return entries


def resumable_all():
    """Journals with work left whose owning process is gone, newest first."""
    entries = []
    for path, state in scan():
        if _state_path and os.path.abspath(path) == os.path.abspath(_state_path):
            continue
        if state.get("status") == "completed":
            continue
        if not pending_tiles(state):
            continue
        if owner_is_alive(state, path):
            continue
        entries.append((path, state))
    return entries


def abandoned_all():
    """Every journal no live instance owns, newest first.

    A superset of resumable_all(): it also catches journals with nothing left
    to build that never got tidied away, so clearing leaves no debris behind.
    """
    entries = []
    for path, state in scan():
        if _state_path and os.path.abspath(path) == os.path.abspath(_state_path):
            continue
        if owner_is_alive(state, path):
            continue
        entries.append((path, state))
    return entries


def discard_abandoned():
    """Delete every journal no live instance owns; returns how many went.

    Journals another running instance is writing are never touched. One that
    gets claimed between the scan and the delete has already been renamed
    away, so its old path simply is not there to remove.
    """
    entries = abandoned_all()
    for path, _state in entries:
        discard(path)
    return len(entries)


def resumable():
    """The most recent resumable journal as (path, state), or None."""
    entries = resumable_all()
    return entries[0] if entries else None


def live_batches():
    """Journals another running instance is working on right now."""
    entries = []
    for path, state in scan():
        if _state_path and os.path.abspath(path) == os.path.abspath(_state_path):
            continue
        if state.get("status") == "completed":
            continue
        if owner_is_alive(state, path):
            entries.append((path, state))
    return entries


def busy_tiles():
    """Tiles another running instance still has to build."""
    tiles = set()
    for path, state in live_batches():
        tiles.update(pending_tiles(state))
    return tiles


def claim(path):
    """Take an abandoned journal over, returning its new path.

    The rename is the claim: only one instance can move a given file, so a
    second one racing for the same journal comes away with None rather than a
    duplicate build.
    """
    target = _new_journal_path()
    try:
        os.makedirs(state_dir(), exist_ok=True)
        os.replace(path, target)
    except OSError:
        return None
    state = _read(target)
    if state is None:
        _remove(target)
        return None
    state["owner"] = _owner_block()
    _write(target, state)
    return target


################################################################################
def pending_tiles(state):
    """Tiles in ``state`` with at least one step still to run."""
    progress = state.get("progress", {})
    steps = state.get("steps", [])
    pending = []
    for lat, lon in state.get("tiles", []):
        done = set(progress.get(_key(lat, lon), []))
        if [step for step in steps if step not in done]:
            pending.append((int(lat), int(lon)))
    return pending


def describe(state):
    """One short paragraph about a journal, for the resume dialogs."""
    tiles = state.get("tiles", [])
    pending = pending_tiles(state)
    labels = [STEP_LABELS.get(step, step) for step in state.get("steps", [])]
    lines = [
        "Batch started %s, last progress %s."
        % (state.get("started", "?"), state.get("updated", "?")),
        "%d of %d tile(s) still have work left." % (len(pending), len(tiles)),
        "Steps: " + (", ".join(labels) if labels else "none"),
    ]
    if state.get("custom_build_dir"):
        lines.append("Base folder: " + state["custom_build_dir"])
    return "\n".join(lines)


def summarize(state):
    """One line for a list of journals."""
    pending = pending_tiles(state)
    first = (
        FNAMES.short_latlon(*pending[0]) if pending else "-"
    )
    return "%s   %d tile(s) left (from %s)   %d step(s)" % (
        state.get("started", "?"),
        len(pending),
        first,
        len(state.get("steps", [])),
    )


def matches(state, list_lat_lon, steps, custom_build_dir, override_cfg,
            tile_steps=None):
    """True when a journal was written for exactly this batch."""
    if state is None:
        return False
    wanted = [step for step in STEPS if steps.get(step)]
    return (
        state.get("steps") == wanted
        and state.get("tile_steps") == _tile_steps_entry(tile_steps)
        and [tuple(t) for t in state.get("tiles", [])]
        == [(int(lat), int(lon)) for (lat, lon) in list_lat_lon]
        and (state.get("custom_build_dir") or "") == (custom_build_dir or "")
        and bool(state.get("override_cfg")) == bool(override_cfg)
    )


################################################################################
def begin(list_lat_lon, steps, custom_build_dir="", override_cfg=False,
          resume_path=None, tile_steps=None):
    """Open this run's journal, keeping earlier progress when resuming.

    tile_steps: {(lat, lon): steps} when each tile builds only its own steps
    (an airport batch); the journal keeps it so a resume does the same.
    """
    global _state, _state_path
    with _lock:
        _stop_heartbeat_locked()
        state = None
        path = None
        if resume_path:
            state = _read(resume_path)
            if state is not None and not matches(
                state, list_lat_lon, steps, custom_build_dir, override_cfg,
                tile_steps,
            ):
                # The journal describes a different batch - resuming against it
                # would skip steps that were never run for these tiles.
                UI.vprint(
                    1,
                    "Build journal does not match this batch; starting it "
                    "afresh.",
                )
                state = None
            if state is not None:
                path = resume_path
        if state is None:
            state = _blank(
                list_lat_lon, steps, custom_build_dir, override_cfg, tile_steps
            )
            path = _new_journal_path()
        state["owner"] = _owner_block()
        state["status"] = "running"
        _state = state
        _state_path = path
        _write_locked()
        _start_heartbeat_locked()
        _take_over_abandoned_locked()
    return _state


def _take_over_abandoned_locked():
    """Strike this batch's work off every abandoned journal.

    Interrupt a batch, then build some of its tiles in a new batch with a
    different selection, and the old journal never matches anything again: it kept
    announcing tiles that had since been built. From here on the newest batch
    answers for each tile and step it covers - if it is stopped in turn, its
    own journal says what is left. A journal with nothing left goes.

    Each journal is claimed before it is edited, so one another instance is
    resuming at the same moment is left alone. Only journals for the same base
    folder are touched; the same tile elsewhere is a different build.
    """
    ours = set(_state.get("steps", []))
    tiles = {(int(lat), int(lon)) for lat, lon in _state.get("tiles", [])}
    # In an airport batch a tile answers only for its own steps.
    ours_by_tile = {
        tile: set(_steps_for(_state, *tile)) for tile in tiles
    }
    folder = _state.get("custom_build_dir") or ""
    for path, state in abandoned_all():
        if (state.get("custom_build_dir") or "") != folder:
            continue
        overlap = ours.intersection(state.get("steps", []))
        if not overlap or not tiles.intersection(
            (int(lat), int(lon)) for lat, lon in state.get("tiles", [])
        ):
            continue
        claimed = claim(path)
        if claimed is None:
            continue
        state = _read(claimed)
        if state is None:
            continue
        progress = state.setdefault("progress", {})
        for lat, lon in state.get("tiles", []):
            if (int(lat), int(lon)) not in tiles:
                continue
            ours_here = ours_by_tile[(int(lat), int(lon))]
            done = progress.setdefault(_key(lat, lon), [])
            done.extend(step for step in state["steps"]
                        if step in overlap and step in ours_here
                        and step not in done)
        if not pending_tiles(state):
            _remove(claimed)
            continue
        if state.get("status") == "running":
            state["status"] = "stopped"
        state["owner"] = None
        _write(claimed, state)


def is_done(lat, lon, step):
    with _lock:
        if _state is None:
            return False
        return step in _state.get("progress", {}).get(_key(lat, lon), [])


def mark_done(lat, lon, step):
    with _lock:
        if _state is None:
            return
        done = _state.setdefault("progress", {}).setdefault(_key(lat, lon), [])
        if step not in done:
            done.append(step)
            _write_locked()


def leave_out(lat, lon, step):
    """Keep a step of a tile out of this run, as if it were built already.

    A retry runs only the steps it retries; the journal says the rest are
    done so that a resume of the retry does not run them either.
    """
    mark_done(lat, lon, step)


def set_status(status):
    with _lock:
        if _state is None:
            return
        _state["status"] = status
        _write_locked()


def complete():
    """The batch finished - its journal has nothing left to say."""
    global _state, _state_path
    with _lock:
        _stop_heartbeat_locked()
        if _state_path:
            _remove(_state_path)
        _state = None
        _state_path = None


def release():
    """Give up this run's journal without deleting it.

    Called however a batch ends, so an unfinished journal stops looking like
    live work the moment nothing is building it any more.
    """
    global _state, _state_path
    with _lock:
        _stop_heartbeat_locked()
        if _state is not None and _state_path:
            if _state.get("status") == "running":
                _state["status"] = "stopped"
            _state["owner"] = None
            _write_locked()
        _state = None
        _state_path = None


def close():
    """Forget the in-memory journal, leaving the file on disk."""
    release()


def discard(path=None):
    """Throw a journal away - the user chose to start over."""
    global _state, _state_path
    with _lock:
        target = path or _state_path
        if target and _state_path and os.path.abspath(target) == os.path.abspath(
            _state_path
        ):
            _stop_heartbeat_locked()
            _state = None
            _state_path = None
        if target:
            _remove(target)
