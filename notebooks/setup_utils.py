"""
setup_utils.py
==============
Environment setup for the FRC Tool — Jupyter-only.
Locates src/ and Data/ relative to this file's own location.
"""

import sys
from pathlib import Path


def setup_environment():
    """
    Add src/ to sys.path and return folder paths.

    The expected layout (created by unpacking Floral_resource_calculator.zip) is::

        Floral_resource_calculator/
        ├── notebooks/   ← this file lives here
        │   └── setup_utils.py
        ├── src/
        └── Data/
            ├── Input_data/
            └── Output_data/

    Returns
    -------
    paths : dict
        Keys: src_path, notebooks_path, data_path, data_in, data_out.
    """
    # Resolve relative to this file, not the current working directory
    here          = Path(__file__).resolve().parent   # …/Floral_resource_calculator/notebooks
    frc_root      = here.parent                       # …/Floral_resource_calculator
    src_path      = frc_root / "src"
    notebooks_path = here
    data_path     = frc_root / "Data"
    data_in       = data_path / "Input_data"
    data_out      = data_path / "Output_data"

    data_out.mkdir(parents=True, exist_ok=True)

    # Add src to Python path
    src_abs = str(src_path.resolve())
    if src_abs not in sys.path:
        sys.path.insert(0, src_abs)

    # ── Checklist ──────────────────────────────────────────────────────────
    # Imported from env_utils rather than duplicated here, so this list
    # can never drift out of sync with what the loading logic actually
    # requires.
    from env_utils import REQUIRED_INPUT_FILES as required_files

    tick = lambda ok: "✅" if ok else "❌"

    print("━" * 56)
    print("  FRC Tool — Environment Setup")
    print("━" * 56)
    print(f"  Root    : {frc_root}")
    print(f"{tick(src_path.exists())}  src/    : {src_path}")
    print(f"{tick(data_in.exists())}  Input   : {data_in}")
    print(f"{tick(data_out.exists())}  Output  : {data_out}")

    print()
    print("  Required input files:")
    all_ok = True
    for fname in required_files:
        ok = (data_in / fname).exists()
        if not ok:
            all_ok = False
        print(f"  {tick(ok)}  {fname}")

    print("━" * 56)
    print("  ✅ Ready." if all_ok else "  ⚠️  Some files missing — see above.")
    print("━" * 56)

    return {
        "src_path":       src_path,
        "notebooks_path": notebooks_path,
        "data_path":      data_path,
        "data_in":        data_in,
        "data_out":       data_out,
    }
