"""Named batch steps, optionally tied to an imagery provider."""

import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import O4_Build_State as BSTATE
import O4_File_Names as FNAMES


BUILTINS = {
    "Full build": BSTATE.STEPS,
    "Base tile": ("osm", "mesh", "mask", "dsf"),
    "Imagery + DSF": ("dsf",),
    "Colour + clouds": ("color", "clouds"),
    "All overlays": ("ovl", "bld_overlay", "veg_overlay", "grass_overlay"),
    "Generated overlays": ("bld_overlay", "veg_overlay", "grass_overlay"),
    "No steps": (),
}


def preset_path():
    return Path(FNAMES.user_path("airport_batch_presets.json"))


def check_name(name):
    if not name or not name.isprintable() or name != name.strip():
        raise ValueError("Enter a preset name on one line.")
    if name.casefold() in {key.casefold() for key in (*BUILTINS, "Custom")}:
        raise ValueError(f'"{name}" is reserved. Choose another preset name.')


def unpack(preset):
    """Plain step lists and built-ins leave the current imagery unchanged."""
    if isinstance(preset, dict):
        return preset["steps"], preset["provider"]
    return preset, None


def load():
    """Reject damaged data so editing another preset can't silently erase it."""
    try:
        data = json.loads(preset_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object with one entry per preset name.")
    seen = set()
    for name, preset in data.items():
        check_name(name)
        if name.casefold() in seen:
            raise ValueError(f'Duplicate preset name "{name}".')
        seen.add(name.casefold())
        if isinstance(preset, dict):
            provider = preset.get("provider")
            if (preset.keys() != {"steps", "provider"} or not isinstance(provider, str)
                    or not provider.strip() or provider != provider.strip()
                    or not provider.isprintable()):
                raise ValueError(f'Invalid imagery preset "{name}".')
        steps, _ = unpack(preset)
        if not isinstance(steps, list) or any(step not in BSTATE.STEPS for step in steps):
            raise ValueError(f'Invalid batch steps for "{name}".')
    return data


def save(previous, presets):
    """Keep edits from another open instance intact."""
    if load() != previous:
        raise ValueError("Presets changed on disk. Reopen Airports to reload them.")
    _write_json(preset_path(), presets)


def _write_json(path, data):
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(data, tmp, indent=2)
            tmp.write("\n")
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def usage_path():
    return preset_path().with_name("airport_batch_preset_usage.json")


def usage_counts():
    """Usage is optional and independent of the user's saved step definitions."""
    try:
        counts = json.loads(usage_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(counts, dict):
        return {}
    return {name: n for name, n in counts.items() if type(n) is int and n > 0}


def update_usage(name, *, deleted=False):
    # Re-read for each selection so another open window's counts are included.
    counts = usage_counts()
    if deleted:
        if name not in counts:
            return
        del counts[name]
    else:
        counts[name] = counts.get(name, 0) + 1
    try:
        _write_json(usage_path(), counts)
    except OSError as exc:
        logging.getLogger(__name__).warning("Cannot save preset usage: %s", exc)


def menu_groups(custom):
    """Rank used presets together. Keep the original order for ties and unused names."""
    counts = usage_counts()
    used = [name for name in (*BUILTINS, *custom) if name in counts]
    used.sort(key=counts.get, reverse=True)
    return (
        used,
        [name for name in BUILTINS if name not in counts],
        [name for name in custom if name not in counts],
    )
