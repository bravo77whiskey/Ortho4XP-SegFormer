"""Creation and removal of Custom Scenery links pointing at Ortho4XP tiles.

X-Plane only sees a tile once its build directory shows up inside the sim's
``Custom Scenery`` folder.  Rather than copying gigabytes around, Ortho4XP puts
a link there: a symlink on Mac/Linux, a directory junction on Windows
(junctions need no administrator rights, unlike Windows symlinks).

Links are matched by *target*, not by name: a user is free to rename
``zOrtho4XP_+50+008`` to anything they like, and the tile must not be linked a
second time under the canonical name when that happens.
"""

import os
import stat
import subprocess
import time

import O4_File_Names as FNAMES
import O4_UI_Utils as UI
from O4_Scenery_Packs import resolve_custom_scenery_dir

LINK_PREFIX = "zOrtho4XP_"
OVERLAY_LINK_NAME = "yOrtho4XP_Overlays"

_WINDOWS = os.name == "nt"

# Statuses returned by ensure_link() / ensure_tile_link().
CREATED = "created"
ALREADY_LINKED = "already_linked"
NAME_TAKEN = "name_taken"
DUPLICATE_TILE = "duplicate_tile"
IN_PLACE = "in_place"
NO_SCENERY_DIR = "no_scenery_dir"
NO_TARGET = "no_target"
FAILED = "failed"

_OK_STATUSES = (CREATED, ALREADY_LINKED)


class LinkResult:
    """Outcome of a link request, with a message worth showing to the user."""

    def __init__(self, status, message, link=None, target=None):
        self.status = status
        self.message = message
        self.link = link
        self.target = target

    def __bool__(self):
        return self.status in _OK_STATUSES

    def __repr__(self):
        return f"LinkResult({self.status!r}, {self.message!r}, link={self.link!r})"


################################################################################
# Link primitives
################################################################################
def _strip_win_extended(path):
    if not _WINDOWS or not path:
        return path
    if path.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path[8:]
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def _win_long_path(path):
    """Prefix long absolute paths with \\\\?\\ on Windows to avoid MAX_PATH."""
    if not _WINDOWS or not path:
        return path
    abs_path = os.path.abspath(path)
    if abs_path.startswith("\\\\?\\"):
        return abs_path
    if len(abs_path) < 240:
        return abs_path
    if abs_path.startswith("\\\\"):
        return "\\\\?\\UNC\\" + abs_path[2:]
    return "\\\\?\\" + abs_path


def is_link(path):
    """True for a symlink or (on Windows) a directory junction."""
    if not path:
        return False
    path = os.path.normpath(path)
    try:
        if os.path.islink(path):
            return True
    except OSError:
        return False
    if not _WINDOWS:
        return False
    isjunction = getattr(os.path, "isjunction", None)  # Python 3.12+
    if isjunction is not None:
        try:
            return bool(isjunction(path))
        except OSError:
            return False
    try:
        attributes = os.lstat(path).st_file_attributes
    except (OSError, AttributeError):
        return False
    return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def is_broken_link(path):
    return is_link(path) and not os.path.exists(os.path.realpath(path))


def same_path(path_a, path_b):
    if not path_a or not path_b:
        return False
    try:
        return os.path.samefile(path_a, path_b)
    except OSError:
        norm_a = os.path.normcase(os.path.normpath(_strip_win_extended(path_a)))
        norm_b = os.path.normcase(os.path.normpath(_strip_win_extended(path_b)))
        return norm_a == norm_b


def _is_within(child, parent):
    child = os.path.normcase(os.path.realpath(child))
    parent = os.path.normcase(os.path.realpath(parent))
    return child == parent or child.startswith(parent.rstrip("\\/") + os.sep)


def make_link(link, target):
    """Create link -> target. Returns True on success."""
    link = os.path.abspath(link)
    target = os.path.abspath(target)
    if not _WINDOWS:
        try:
            os.symlink(target, link)
            return True
        except OSError as e:
            UI.lvprint(1, "ERROR: could not create symlink", link, ":", e)
            return False
    try:
        import _winapi

        _winapi.CreateJunction(target, link)
        return True
    except (ImportError, AttributeError, OSError, ValueError) as e:
        UI.vprint(2, f"CreateJunction failed for {link} ({e}), falling back to mklink.")
    try:
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", link, target],
            check=True,
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return True
    except (OSError, subprocess.CalledProcessError) as e:
        detail = getattr(e, "stderr", b"") or getattr(e, "stdout", b"")
        if isinstance(detail, bytes):
            detail = detail.decode(errors="ignore").strip()
        UI.lvprint(1, "ERROR: could not create junction", link, ":", detail or e)
        return False


def remove_link(path):
    """Remove a link without touching what it points at. True on success."""
    if not path:
        return False
    path = os.path.normpath(path)
    if not is_link(path):
        return False
    # POSIX symlinks (even to directories) go through unlink; Windows junctions
    # and directory symlinks refuse unlink and need rmdir, which drops only the
    # reparse point and leaves the target alone.
    last_err = None
    for attempt in range(4):
        for op in (os.unlink, os.rmdir):
            try:
                op(path)
                return True
            except FileNotFoundError:
                return True
            except OSError as e:
                last_err = e
        if not os.path.lexists(path):
            return True
        try:
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        if attempt < 3:
            time.sleep(0.05 * (2 ** attempt))
    UI.lvprint(1, "ERROR: could not remove link", path, ":", last_err)
    return False


################################################################################
# Robust directory removal & complete tile deletion
################################################################################
def _make_writable(path):
    if not path:
        return
    try:
        os.chmod(path, stat.S_IRWXU | stat.S_IWRITE | stat.S_IREAD)
    except OSError:
        pass


def _unlink_file(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        return
    except PermissionError:
        _make_writable(os.path.dirname(path))
        _make_writable(path)
        try:
            os.unlink(path)
        except FileNotFoundError:
            return


def _rmdir_empty(path):
    try:
        os.rmdir(path)
    except FileNotFoundError:
        return
    except PermissionError:
        _make_writable(os.path.dirname(path))
        _make_writable(path)
        try:
            os.rmdir(path)
        except FileNotFoundError:
            return


def _remove_tree_pass(root_path, errors):
    """One bottom-up pass deleting everything under root_path without following links."""
    lp = _win_long_path(root_path)
    if not os.path.lexists(lp):
        return
    if is_link(lp):
        if not remove_link(lp) and os.path.lexists(lp):
            errors.append((root_path, OSError(f"Could not remove link {root_path}")))
        return
    try:
        entries = list(os.scandir(lp))
    except FileNotFoundError:
        return
    except PermissionError:
        _make_writable(lp)
        try:
            entries = list(os.scandir(lp))
        except FileNotFoundError:
            return
        except OSError as exc:
            errors.append((root_path, exc))
            return
    except NotADirectoryError:
        try:
            _unlink_file(lp)
        except OSError as exc:
            errors.append((root_path, exc))
        return
    except OSError as exc:
        errors.append((root_path, exc))
        return

    for entry in entries:
        ep = entry.path
        display = _strip_win_extended(ep)
        if is_link(ep):
            if not remove_link(ep) and os.path.lexists(ep):
                errors.append((display, OSError(f"Could not remove link {display}")))
            continue
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            errors.append((display, exc))
            continue
        if is_dir:
            _remove_tree_pass(display, errors)
        else:
            try:
                _unlink_file(ep)
            except OSError as exc:
                errors.append((display, exc))

    try:
        _rmdir_empty(lp)
    except OSError as exc:
        errors.append((root_path, exc))


def rmtree_robust(path, *, retries=5, retry_delay=0.05):
    """Delete a file, link, or directory tree thoroughly.

    Clears read-only attributes, never follows symlinks/junctions into their
    targets, supports Windows long paths, and retries transient locks so
    half-deleted remnants are not left behind. Returns True when something
    existed and was removed, False when path did not exist, and raises OSError
    if anything still remains on disk.
    """
    if not path:
        return False
    norm = os.path.normpath(path)
    lp = _win_long_path(norm)
    if not os.path.lexists(lp):
        return False
    if is_link(lp):
        if remove_link(lp) and not os.path.lexists(lp):
            return True
        raise OSError(f"Could not remove link: {norm}")

    last_errors = []
    for attempt in range(retries + 1):
        errors = []
        _remove_tree_pass(norm, errors)
        if not os.path.lexists(lp):
            return True
        last_errors = errors
        if attempt < retries:
            time.sleep(min(0.5, retry_delay * (2 ** attempt)))

    if last_errors:
        sample_path, sample_exc = last_errors[0]
        raise OSError(
            f"Could not fully delete {norm} ({len(last_errors)} item(s) remaining, "
            f"e.g. {sample_path}: {sample_exc})"
        ) from sample_exc
    raise OSError(f"Could not fully delete {norm}: path still exists.")


class DeleteResult:
    """Outcome of deleting one tile from Custom Scenery and Tiles folders."""

    def __init__(self, removed_links=None, removed_dirs=None, errors=None):
        self.removed_links = list(removed_links or ())
        self.removed_dirs = list(removed_dirs or ())
        self.errors = list(errors or ())

    def __bool__(self):
        return bool(self.removed_links or self.removed_dirs)

    def __repr__(self):
        return (
            f"DeleteResult(removed_links={self.removed_links!r}, "
            f"removed_dirs={self.removed_dirs!r}, errors={self.errors!r})"
        )


def iter_links(custom_scenery_dir):
    """Yield (name, path, target) for every link inside the Custom Scenery dir."""
    custom_scenery_dir = resolve_custom_scenery_dir(custom_scenery_dir)
    if not custom_scenery_dir or not os.path.isdir(custom_scenery_dir):
        return
    try:
        entries = list(os.scandir(custom_scenery_dir))
    except OSError as e:
        UI.vprint(2, f"Could not list {custom_scenery_dir}: {e}")
        return
    for entry in entries:
        if not is_link(entry.path):
            continue
        yield (entry.name, entry.path, os.path.realpath(entry.path))


def linked_targets(custom_scenery_dir):
    """Normalised realpaths of everything Custom Scenery currently links to.

    Cheaper than repeated find_links_to() calls when many tiles are checked.
    """
    return {
        os.path.normcase(resolved)
        for (_name, _path, resolved) in iter_links(custom_scenery_dir)
    }


def in_linked_targets(targets, path):
    return os.path.normcase(os.path.realpath(path)) in targets


def find_links_to(custom_scenery_dir, target):
    """Every link in Custom Scenery resolving to target, whatever its name."""
    return [
        path
        for (_name, path, resolved) in iter_links(custom_scenery_dir)
        if same_path(resolved, target)
    ]


################################################################################
# Tile links
################################################################################
def tile_link_name(lat, lon):
    return FNAMES.tile_dir(lat, lon)


def group_link_name(build_dir):
    return LINK_PREFIX + os.path.basename(os.path.normpath(build_dir))


def link_name_for(build_dir, lat, lon, grouped=False):
    """Canonical Custom Scenery name for a tile (or for a grouped build dir)."""
    return group_link_name(build_dir) if grouped else tile_link_name(lat, lon)


def _is_tile_build(path, lat, lon):
    """True when path is an Ortho4XP build of this tile, not some other pack.

    Other scenery carries tile coordinates in its name too (VFR-Objects_GK_
    +52+013_D_Berlin): only a directory with the tile's build name, or with
    the tile config Ortho4XP writes into every build, is a second build.
    """
    if os.path.basename(os.path.normpath(path)) == FNAMES.tile_dir(lat, lon):
        return True
    return os.path.isfile(
        os.path.join(path, "Ortho4XP_" + FNAMES.short_latlon(lat, lon) + ".cfg")
    )


def _duplicate_tile_links(custom_scenery_dir, lat, lon, target):
    """Live links to another Ortho4XP build of the same tile.

    Same-tile links which dangle are cleared on the way: they name a build
    directory that no longer exists, so they are no reason to skip anything.
    """
    token = FNAMES.short_latlon(lat, lon)
    duplicates = []
    for (name, path, resolved) in list(iter_links(custom_scenery_dir)):
        if token not in name or same_path(resolved, target):
            continue
        if not os.path.exists(resolved):
            UI.vprint(1, "Removing broken link " + name + " from Custom Scenery.")
            remove_link(path)
            continue
        if _is_tile_build(resolved, lat, lon):
            duplicates.append(path)
    return duplicates


def ensure_link(custom_scenery_dir, target, link_name, duplicate_tile=None):
    """Make sure target is reachable from Custom Scenery exactly once.

    ``duplicate_tile`` is an optional (lat, lon) pair; when given, a link whose
    name carries those tile coordinates but resolves elsewhere is treated as a
    duplicate of this tile and no second link is made.
    """
    custom_scenery_dir = resolve_custom_scenery_dir(custom_scenery_dir)
    if not custom_scenery_dir:
        return LinkResult(NO_SCENERY_DIR, "Custom Scenery directory not set.")
    if not os.path.isdir(custom_scenery_dir):
        return LinkResult(
            NO_SCENERY_DIR,
            "Custom Scenery directory not found: " + custom_scenery_dir,
        )
    if not target or not os.path.isdir(target):
        return LinkResult(NO_TARGET, "Nothing to link, no such directory: " + str(target))

    target = os.path.realpath(target)
    if _is_within(target, custom_scenery_dir):
        return LinkResult(
            IN_PLACE,
            os.path.basename(target)
            + " already sits in Custom Scenery, no link needed.",
            target=target,
        )

    existing = find_links_to(custom_scenery_dir, target)
    if existing:
        return LinkResult(
            ALREADY_LINKED,
            "Already linked as " + os.path.basename(existing[0]) + ".",
            link=existing[0],
            target=target,
        )

    if duplicate_tile is not None:
        duplicates = _duplicate_tile_links(custom_scenery_dir, *duplicate_tile, target)
        if duplicates:
            names = ", ".join(os.path.basename(p) for p in duplicates)
            return LinkResult(
                DUPLICATE_TILE,
                names
                + " already links this tile from another build directory, skipping "
                + link_name
                + ".",
                link=duplicates[0],
                target=target,
            )

    link = os.path.join(custom_scenery_dir, link_name)
    if is_broken_link(link):
        UI.vprint(1, "Replacing broken link " + link_name + " in Custom Scenery.")
        remove_link(link)
    if os.path.lexists(link):
        return LinkResult(
            NAME_TAKEN,
            link_name
            + " already exists in Custom Scenery and points elsewhere, "
            + "leaving it untouched.",
            link=link,
            target=target,
        )

    if not make_link(link, target):
        return LinkResult(
            FAILED, "Could not link " + link_name + " in Custom Scenery.", link, target
        )
    return LinkResult(
        CREATED, "Linked " + link_name + " in Custom Scenery.", link, target
    )


def ensure_tile_link(custom_scenery_dir, build_dir, lat, lon, grouped=False):
    """Link one built tile (or the whole grouped build dir) into Custom Scenery."""
    link_name = link_name_for(build_dir, lat, lon, grouped)
    return ensure_link(
        custom_scenery_dir,
        build_dir,
        link_name,
        duplicate_tile=None if grouped else (lat, lon),
    )


def remove_links_to(custom_scenery_dir, target, link_name=None):
    """Drop every Custom Scenery link pointing at target. Returns removed paths.

    ``link_name`` names the canonical link: it is cleared as well when it dangles,
    which happens once the target directory has been deleted.
    """
    custom_scenery_dir = resolve_custom_scenery_dir(custom_scenery_dir)
    if not custom_scenery_dir or not os.path.isdir(custom_scenery_dir):
        return []
    removed = []
    for path in find_links_to(custom_scenery_dir, os.path.realpath(target)):
        if remove_link(path):
            removed.append(path)
    if link_name:
        link = os.path.join(custom_scenery_dir, link_name)
        if link not in removed and is_broken_link(link) and remove_link(link):
            removed.append(link)
    return removed


def remove_tile_link(custom_scenery_dir, build_dir, lat, lon, grouped=False):
    """Drop every Custom Scenery link pointing at this tile. Returns removed paths."""
    return remove_links_to(
        custom_scenery_dir, build_dir, link_name_for(build_dir, lat, lon, grouped)
    )


def _lexical_key(path):
    return os.path.normcase(os.path.abspath(_strip_win_extended(path)))


def _append_unique_dir(paths, seen_keys, path):
    if not path:
        return
    norm = os.path.normpath(path)
    key = _lexical_key(norm)
    if key not in seen_keys:
        seen_keys.add(key)
        paths.append(norm)


def _is_protected_root(path, protected_roots):
    norm = os.path.normpath(os.path.abspath(_strip_win_extended(path)))
    if os.path.dirname(norm) == norm:
        return True
    return any(same_path(norm, root) for root in protected_roots if root)


def delete_tile_files(
    custom_scenery_dir,
    lat,
    lon,
    tile_dirs=(),
    *,
    tiles_dir=None,
    retries=5,
    retry_delay=0.05,
):
    """Completely remove a tile from both Custom Scenery and Tiles folders.

    Links in Custom Scenery are removed first (while target directories still
    exist so target matching via ``samefile`` works even for renamed links).
    Real tile directories in Custom Scenery, the active build folder(s), and
    the program's ``Tiles`` folder are then removed using ``rmtree_robust``.
    """
    canonical_name = FNAMES.tile_dir(lat, lon)
    token = FNAMES.short_latlon(lat, lon)
    cs_dir = resolve_custom_scenery_dir(custom_scenery_dir)
    default_tiles_dir = FNAMES.Tile_dir if tiles_dir is None else tiles_dir

    protected_roots = [r for r in (cs_dir, default_tiles_dir) if r]
    candidate_dirs = []
    seen_keys = set()
    for path in tile_dirs or ():
        _append_unique_dir(candidate_dirs, seen_keys, path)
    if default_tiles_dir:
        _append_unique_dir(
            candidate_dirs, seen_keys, os.path.join(default_tiles_dir, canonical_name)
        )

    removed_links = []
    removed_dirs = []
    errors = []

    # 1. Remove matching links in Custom Scenery BEFORE deleting target folders.
    if cs_dir and os.path.isdir(cs_dir):
        target_checks = []
        for td in candidate_dirs:
            target_checks.append(td)
            rp = os.path.realpath(td)
            if rp and rp != td:
                target_checks.append(rp)

        for name, link_path, resolved in list(iter_links(cs_dir)):
            is_canonical = os.path.normcase(name) == os.path.normcase(canonical_name)
            points_to_candidate = any(
                same_path(resolved, tc) for tc in target_checks
            )
            is_other_tile_link = False
            if not is_canonical and not points_to_candidate and token in name:
                if os.path.exists(resolved):
                    is_other_tile_link = _is_tile_build(resolved, lat, lon)
                else:
                    resolved_base = os.path.basename(
                        os.path.normpath(_strip_win_extended(resolved))
                    )
                    is_other_tile_link = (
                        f"xp_{token}".lower() in name.lower()
                        or os.path.normcase(resolved_base)
                        == os.path.normcase(canonical_name)
                    )

            if not (is_canonical or points_to_candidate or is_other_tile_link):
                continue

            # If a Custom Scenery link pointed to a renamed build folder inside
            # the program's Tiles dir, make sure that folder is deleted too.
            if (
                default_tiles_dir
                and os.path.isdir(resolved)
                and _is_within(resolved, default_tiles_dir)
                and not same_path(resolved, default_tiles_dir)
                and _is_tile_build(resolved, lat, lon)
            ):
                _append_unique_dir(candidate_dirs, seen_keys, resolved)

            if remove_link(link_path) and not os.path.lexists(link_path):
                removed_links.append(link_path)
            elif os.path.lexists(link_path):
                errors.append((link_path, "Could not remove Custom Scenery link"))

        # 2. If a real (non-link) canonical tile folder sits in Custom Scenery,
        # queue it for full deletion as well.
        cs_tile_path = os.path.join(cs_dir, canonical_name)
        if os.path.lexists(_win_long_path(cs_tile_path)):
            _append_unique_dir(candidate_dirs, seen_keys, cs_tile_path)

    # 3. Delete every candidate tile directory (Tiles, custom_build_dir, and
    # any real directory in Custom Scenery).
    for path in candidate_dirs:
        if _is_protected_root(path, protected_roots):
            continue
        if not os.path.lexists(_win_long_path(path)):
            continue
        try:
            if rmtree_robust(path, retries=retries, retry_delay=retry_delay):
                removed_dirs.append(path)
        except OSError as exc:
            errors.append((path, str(exc)))

    return DeleteResult(
        removed_links=removed_links,
        removed_dirs=removed_dirs,
        errors=errors,
    )


def is_tile_linked(custom_scenery_dir, build_dir):
    """True when some Custom Scenery link resolves to this build directory."""
    if not build_dir or not os.path.isdir(build_dir):
        return False
    custom_scenery_dir = resolve_custom_scenery_dir(custom_scenery_dir)
    if not custom_scenery_dir or not os.path.isdir(custom_scenery_dir):
        return False
    if _is_within(build_dir, custom_scenery_dir):
        return True
    return bool(find_links_to(custom_scenery_dir, os.path.realpath(build_dir)))


def ensure_overlay_link(custom_scenery_dir, overlay_dir=None):
    """Link the shared yOrtho4XP_Overlays directory into Custom Scenery."""
    if overlay_dir is None:
        overlay_dir = FNAMES.Overlay_dir
    return ensure_link(custom_scenery_dir, overlay_dir, OVERLAY_LINK_NAME)


def remove_overlay_link(custom_scenery_dir, overlay_dir=None):
    """Drop the Custom Scenery link(s) to yOrtho4XP_Overlays. Returns removed paths."""
    if overlay_dir is None:
        overlay_dir = FNAMES.Overlay_dir
    return remove_links_to(custom_scenery_dir, overlay_dir, OVERLAY_LINK_NAME)


################################################################################
# Automatic linking after a build
################################################################################
def auto_link_enabled():
    # Imported lazily: O4_Config_Utils imports O4_Tile_Utils, which imports us.
    import O4_Config_Utils as CFG

    return bool(getattr(CFG, "auto_link_custom_scenery", False)) and bool(
        getattr(CFG, "custom_scenery_dir", "")
    )


def tile_has_dsf(build_dir, lat, lon):
    """True once the tile owns an activated DSF, i.e. X-Plane can load it."""
    return os.path.isfile(
        os.path.join(build_dir, "Earth nav data", FNAMES.long_latlon(lat, lon) + ".dsf")
    )


def auto_link_tile(tile):
    """Link a freshly built tile into Custom Scenery, if the user asked for it."""
    try:
        if not auto_link_enabled():
            return None
        if not tile_has_dsf(tile.build_dir, tile.lat, tile.lon):
            UI.vprint(2, "No DSF built yet, not linking into Custom Scenery.")
            return None
        import O4_Config_Utils as CFG

        result = ensure_tile_link(
            CFG.custom_scenery_dir,
            tile.build_dir,
            tile.lat,
            tile.lon,
            getattr(tile, "grouped", False),
        )
    except Exception as e:
        UI.lvprint(1, "ERROR: automatic Custom Scenery link failed:", e)
        return None
    if result.status == CREATED:
        UI.lvprint(1, result.message)
    elif result.status in (DUPLICATE_TILE, NAME_TAKEN, FAILED):
        UI.lvprint(1, "WARNING: " + result.message)
    else:
        UI.vprint(2, result.message)
    return result
