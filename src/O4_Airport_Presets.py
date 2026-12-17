"""Named sets of batch steps for the Airports dialog."""

import json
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


def load():
    """Reject damaged data so editing another preset can't silently erase it."""
    try:
        data = json.loads(preset_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object with one entry per preset name.")
    seen = set()
    for name, steps in data.items():
        check_name(name)
        if name.casefold() in seen:
            raise ValueError(f'Duplicate preset name "{name}".')
        seen.add(name.casefold())
        if not isinstance(steps, list) or any(step not in BSTATE.STEPS for step in steps):
            raise ValueError(f'Invalid batch steps for "{name}".')
    return data


def save(previous, presets):
    """Keep edits from another open instance intact."""
    if load() != previous:
        raise ValueError("Presets changed on disk. Reopen Airports to reload them.")
    path = preset_path()
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            json.dump(presets, tmp, indent=2)
            tmp.write("\n")
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
