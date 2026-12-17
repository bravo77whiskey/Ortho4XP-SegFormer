# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for Ortho4XP-SegFormer.

Build command (run from repo root with the project venv active):
    python build.py          ← preferred (safe smart-merge into dist/)
    pyinstaller Ortho4XP.spec -y   ← raw PyInstaller (output in dist_build/)

Output:  dist/Ortho4XP/Ortho4XP.exe  (one-dir bundle)

NOTE: AI packages (torch, transformers, ultralytics) are NOT bundled into the
exe. The overlay code that needs them runs in the .venv python next to the exe
(created on first use by O4_Overlay_Pipeline). This keeps the bundle small and
lets users install the CUDA torch wheel that matches their GPU.

User data preserved on rebuild (never overwritten by build.py):
    Tiles, OSM_data, Orthophotos, Masks, yOrtho4XP_Overlays,
    yOrtho4XP_Veg_Overlays, yOrtho4XP_Grass_Overlays, yOrtho4XP_Bld_Overlays,
    Elevation_data, Geotiffs, tmp,
    Overlay_cache, Ortho4XP.cfg, .last_gui_params.txt, .venv/
"""

import os
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

# ── Paths ──────────────────────────────────────────────────────────────────────
SPEC_DIR = os.path.dirname(os.path.abspath(SPEC))

# ── Data files to bundle ───────────────────────────────────────────────────────
added_datas = [
    # Application resource directories (read-only; bundled inside _MEIPASS)
    (os.path.join(SPEC_DIR, "Utils"),     "Ortho4XP_Data/Utils"),
    (os.path.join(SPEC_DIR, "Providers"), "Ortho4XP_Data/Providers"),
    (os.path.join(SPEC_DIR, "Extents"),   "Ortho4XP_Data/Extents"),
    (os.path.join(SPEC_DIR, "Filters"),   "Ortho4XP_Data/Filters"),
    (os.path.join(SPEC_DIR, "Licence"),   "Ortho4XP_Data/Licence"),
    (os.path.join(SPEC_DIR, "community_server.txt"), "Ortho4XP_Data"),
    (os.path.join(SPEC_DIR, "Previews"),  "Ortho4XP_Data/Previews"),
    (os.path.join(SPEC_DIR, "Patches"),   "Ortho4XP_Data/Patches"),
]

# ── Overlay code shipped as loose files ───────────────────────────────────────
# The vegetation and building overlays need torch, which is not bundled: they
# run in the .venv python and import these modules as plain .py files from
# overlay_scripts/src, which keeps the repo's src/ layout so imports work the
# same from source and packaged runs. The packaged app also tar-syncs
# overlay_scripts/src to a remote GPU host. Every top-level O4_* import of a
# listed module must be listed too (tests/spec_bundles_modules_test.py).
OVERLAY_MODULES = [
    "O4_Addon_Orthos",
    "O4_Agri_Structures",
    "O4_Airport_Zones",
    "O4_Approach_Heights",
    "O4_Apt_Pavement",
    "O4_Asset_Inventory",
    "O4_Bld_Overlap_Facades",
    "O4_Bld_Seams",
    "O4_Bounds_Index",
    "O4_Building_Overlay",
    "O4_Canopy_Height",
    "O4_Canopy_Net",
    "O4_Climate_Regions",
    "O4_Color_Correction",
    "O4_DSF_Edit",
    "O4_Footprint_Polygons",
    "O4_Forest_Assets",
    "O4_Forest_Spacing",
    "O4_Forest_Stands",
    "O4_Forest_Heights",
    "O4_GPU_Budget",
    "O4_Grass_Overlay",
    "O4_Wild_Plants",
    "O4_Greenhouse_Map",
    "O4_Height_Model",
    "O4_Height_Priors",
    "O4_Height_Relief",
    "O4_Landcover_Inference",
    "O4_Leaf_Type",
    "O4_Library_Catalog",
    "O4_Persistent_Cache",
    "O4_Progress",
    "O4_Region_Boundaries",
    "O4_Remote_GPU",
    "O4_Roof_Color",
    "O4_Scenery_Packs",
    "O4_Stock_Yolo_Objects",
    "O4_TensorRT",
    "O4_Terrain_Materials",
    "O4_Texture_Selection",
    "O4_Tree_Sizes",
    "O4_Overlay_Logging",
    "O4_Veg_Replacement",
    "O4_Veg_Density",
    "O4_Veg_Lowzoom",
    "O4_Veg_Woody_Texture",
    "O4_Vegetation_Overlay",
]
OVERLAY_DATA_FILES = [
    "O4_Region_Overrides.json",
]
OVERLAY_SCRIPTS = [
    "__init__.py",
    "audit_building_assets.py",
    "generate_bld_overlay.py",
    "generate_veg_overlay.py",
    "install_gfv2_simheaven_redirects.py",
    "remote_gpu_worker.py",
    "veg_tile_replacement.py",
]
added_datas += [
    (os.path.join(SPEC_DIR, "src", name + ".py"), "overlay_scripts/src")
    for name in OVERLAY_MODULES
]
added_datas += [
    (os.path.join(SPEC_DIR, "src", name), "overlay_scripts/src")
    for name in OVERLAY_DATA_FILES
]
added_datas += [
    (os.path.join(SPEC_DIR, "src", "scripts", name), "overlay_scripts/src/scripts")
    for name in OVERLAY_SCRIPTS
]

# pyproj CRS data is collected automatically by the pyinstaller pyproj hook

# shapely and rtree ship their own DLLs; collect them as data so PyInstaller
# picks them up even if it misses them during the automatic analysis pass.
added_datas += collect_data_files("shapely")
added_datas += collect_data_files("rtree")

# ── Binaries (native DLLs needed at runtime) ──────────────────────────────────
# AI packages (torch, transformers, etc.) are NOT bundled — the overlay code
# that needs them runs in the .venv python.
added_binaries = []
added_binaries += collect_dynamic_libs("shapely")
added_binaries += collect_dynamic_libs("rtree")

# ── Hidden imports PyInstaller may miss ───────────────────────────────────────
hidden = [
    # tkinter (sometimes missed on Windows)
    "tkinter",
    "tkinter.ttk",
    "tkinter.filedialog",
    "tkinter.messagebox",
    # PIL / Pillow
    "PIL._tkinter_finder",
    # pyproj internals (hook handles CRS data automatically)
    "pyproj.datadir",
    # psutil: imported lazily by O4_UI_Utils to suspend/resume the external
    # worker trees (Triangle4XP, DSFTool, the overlay .venv python) on Pause.
    "psutil",
    # Shapely geometry types
    "shapely.geometry",
    "shapely.ops",
    "shapely.validation",
]
# The app's own modules (overlay modules are reached through OVERLAY_MODULES).
APP_MODULES = [
    "O4_UI_Utils",
    "O4_File_Names",
    "O4_Imagery_Utils",
    "O4_Vector_Map",
    "O4_Mesh_Utils",
    "O4_Mask_Utils",
    "O4_Tile_Utils",
    "O4_Airport_Presets",
    "O4_Build_State",
    "O4_GUI_Utils",
    "O4_Config_Utils",
    "O4_Cfg_Vars",
    "O4_DSF_Utils",
    "O4_Overlay_Utils",
    "O4_Overlay_Pipeline",
    "O4_Scenery_Links",
    "O4_Parallel_Utils",
    "O4_OSM_Utils",
    "O4_Geo_Utils",
    "O4_DEM_Utils",
    "O4_Vector_Utils",
    "O4_Version",
    "O4_Zone_Utils",
]
hidden += APP_MODULES + OVERLAY_MODULES

# ── Modules to exclude ────────────────────────────────────────────────────────
# Explicitly exclude AI packages — they live in the .venv, not the bundle.
# NOTE: do NOT exclude setuptools/distutils — PyInstaller hooks them internally.
excludes = [
    "torch",
    "torchvision",
    "transformers",
    "huggingface_hub",
    "timm",
    "safetensors",
    "wand",
    "matplotlib",
    "IPython",
    "notebook",
    "pytest",
]

# ── Analysis ──────────────────────────────────────────────────────────────────
a = Analysis(
    ["Ortho4XP.py"],
    pathex=[SPEC_DIR, os.path.join(SPEC_DIR, "src")],
    binaries=added_binaries,
    datas=added_datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,       # onedir: binaries go in the bundle folder
    name="Ortho4XP",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,                # match master: keep one attached console for the whole app session
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="Ortho4XP",
)
