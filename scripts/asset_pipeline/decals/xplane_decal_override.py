"""Keep X-Plane's ortho decal pointed at the O4XP decal, for ortho packs we
don't build (X-Plane Map Enhancement, AutoOrtho-style streamers, vendor
orthos).

    python xplane_decal_override.py [--xplane <X-Plane 12 dir>] [--remove] [--quiet]

Those packs write ``DECAL_LIB lib/g10/decals/maquify_2_green_key.dcl`` (the
Ortho4XP default) into their terrain files, and some generate those files on
the fly, so they can't be edited.  No default X-Plane terrain uses that
decal, so the O4XP_Decal_Library pack can take the virtual path over with
``EXPORT_EXCLUDE``: X-Plane then loads ``ortho_detail.dcl`` wherever any pack
asks for the stock ortho decal.

Every run is idempotent and repairs what an update may have undone:

* the pack folder (restored from a backup copy if missing or damaged; the
  backup is taken from the installed pack on the first good run);
* the ``EXPORT_EXCLUDE`` line in its ``library.txt``;
* its ``SCENERY_PACK`` line in ``scenery_packs.ini`` (re-enabled or added).

It also warns when another pack exports the same path or when X-Plane Map
Enhancement has decals switched off.  ``--remove`` drops the override and
leaves the pack otherwise alone.

Note: with the override on, tiles built with ``terrain_decal = xplane`` also
get the O4XP decal.
"""

from __future__ import annotations

import argparse
import datetime
import filecmp
import json
import os
import shutil
import sys

DEFAULT_XPLANE = r"D:\SteamLibrary\steamapps\common\X-Plane 12"
PACK = "O4XP_Decal_Library"
BACKUP = r"G:\Ortho4XP_Review\_data\o4xp_decal_library_backup"
LOG = r"G:\Ortho4XP_Review\_data\xplane_decal_override.log"
XPME_SETTINGS = os.path.join(os.environ.get("APPDATA", ""), "xplane-map-enhancement", "AppSettings.json")

STOCK_ORTHO_DECAL = "lib/g10/decals/maquify_2_green_key.dcl"
OVERRIDE = f"EXPORT_EXCLUDE {STOCK_ORTHO_DECAL} ortho_detail.dcl"
PACK_FILES = ("library.txt", "ortho_detail.dcl",
              os.path.join("textures", "ortho_detail_a.dds"),
              os.path.join("textures", "ortho_detail_b.dds"))


def pack_ok(folder):
    return all(os.path.isfile(os.path.join(folder, f)) and os.path.getsize(os.path.join(folder, f)) > 0
               for f in PACK_FILES)


def ensure_pack(pack, notes):
    """Restore the pack from the backup if it's broken, or refresh the backup."""
    if pack_ok(pack):
        if not pack_ok(BACKUP) or any(
                not filecmp.cmp(os.path.join(pack, f), os.path.join(BACKUP, f), shallow=False)
                for f in PACK_FILES[1:]):
            shutil.copytree(pack, BACKUP, dirs_exist_ok=True)
            notes.append(f"backed up pack to {BACKUP}")
        return True
    if not pack_ok(BACKUP):
        notes.append(f"ERROR: {pack} is missing or incomplete and there is no backup; "
                     "rebuild it with build_decals.py")
        return False
    shutil.copytree(BACKUP, pack, dirs_exist_ok=True)
    notes.append(f"restored {pack} from backup")
    return True


def write_atomic(path, text, newline):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline=newline) as f:
        f.write(text)
    os.replace(tmp, path)


def ensure_library_line(pack, remove, notes):
    path = os.path.join(pack, "library.txt")
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    kept = [ln for ln in lines if STOCK_ORTHO_DECAL not in ln.split()]
    want = kept if remove else kept + [OVERRIDE]
    if want != lines:
        write_atomic(path, "\n".join(want) + "\n", "\n")
        notes.append(("removed" if remove else "added") + " the override in library.txt")


def ensure_scenery_pack(xplane, notes):
    path = os.path.join(xplane, "Custom Scenery", "scenery_packs.ini")
    with open(path, encoding="utf-8", newline="") as f:
        text = f.read()
    nl = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(nl)
    entry = f"SCENERY_PACK Custom Scenery/{PACK}/"
    hits = [i for i, ln in enumerate(lines) if ln.rstrip().endswith(f"/{PACK}/") or ln.rstrip().endswith(f"/{PACK}")]
    if any(lines[i].startswith("SCENERY_PACK ") for i in hits):
        return
    if hits:
        lines[hits[0]] = entry
        notes.append("re-enabled the pack in scenery_packs.ini")
    else:
        while lines and lines[-1] == "":
            lines.pop()
        lines += [entry, ""]
        notes.append("added the pack to scenery_packs.ini")
    shutil.copy2(path, path + ".o4xp_decal.bak")
    write_atomic(path, nl.join(lines), "")


def other_exporters(xplane):
    """Other Custom Scenery packs exporting the stock ortho decal."""
    root = os.path.join(xplane, "Custom Scenery")
    found = []
    for name in os.listdir(root):
        lib = os.path.join(root, name, "library.txt")
        if name == PACK or not os.path.isfile(lib):
            continue
        try:
            with open(lib, encoding="utf-8", errors="replace") as f:
                for ln in f:
                    parts = ln.split()
                    if len(parts) >= 2 and parts[0].startswith("EXPORT") and parts[1] == STOCK_ORTHO_DECAL:
                        found.append(name)
                        break
        except OSError:
            pass
    return found


def xpme_decals_off():
    try:
        with open(XPME_SETTINGS, encoding="utf-8-sig") as f:
            return bool(json.load(f).get("DisableDecals"))
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--xplane", default=DEFAULT_XPLANE, help="X-Plane 12 directory")
    ap.add_argument("--remove", action="store_true", help="drop the override")
    ap.add_argument("--quiet", action="store_true", help="print only when something changed")
    args = ap.parse_args()

    pack = os.path.join(args.xplane, "Custom Scenery", PACK)
    notes = []
    if not os.path.isdir(os.path.join(args.xplane, "Custom Scenery")):
        notes.append(f"ERROR: no Custom Scenery under {args.xplane}")
    elif ensure_pack(pack, notes):
        ensure_library_line(pack, args.remove, notes)
        if not args.remove:
            ensure_scenery_pack(args.xplane, notes)
            for name in other_exporters(args.xplane):
                notes.append(f"WARNING: {name} also exports {STOCK_ORTHO_DECAL}; "
                             "the higher pack in scenery_packs.ini wins")
            if xpme_decals_off():
                notes.append("WARNING: X-Plane Map Enhancement has Disable Decals on, so its terrain gets no decal")

    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    msg = "; ".join(notes) if notes else "override in place, nothing to do"
    if any(not n.startswith("WARNING") for n in notes):  # warnings repeat every run
        try:
            os.makedirs(os.path.dirname(LOG), exist_ok=True)
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(f"{stamp} {msg}\n")
        except OSError:
            pass
    if notes or not args.quiet:
        print(msg)
    return 1 if any(n.startswith("ERROR") for n in notes) else 0


if __name__ == "__main__":
    sys.exit(main())
