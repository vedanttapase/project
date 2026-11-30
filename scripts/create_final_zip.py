"""
Packaging and Verification Script for SURAKSHA NETRA FINAL ZIP Archive.

Packages the entire project into SURAKSHA-NETRA-FINAL.zip with strict
inclusion and exclusion rules, validates ZIP integrity with testzip(),
verifies file counts, sizes, and checklists, and places a copy on Desktop.
"""

from __future__ import annotations

import os
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Users\Vedant Tapase\.gemini\antigravity\scratch\suraksha-netra").resolve()
ARCHIVE_NAME = "SURAKSHA-NETRA-FINAL.zip"
OUTPUT_PROJECT_ZIP = PROJECT_ROOT / ARCHIVE_NAME

DESKTOP_DIRS = [
    Path(r"C:\Users\Vedant Tapase\OneDrive\Desktop").resolve(),
    Path(r"C:\Users\Vedant Tapase\Desktop").resolve(),
]

# Directories to exclude anywhere in the path
EXCLUDE_DIRS = {
    "node_modules",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".next",
    ".turbo",
    ".idea",
    ".vscode",
    "scratch",
    "backups",
}

# Specific filenames to exclude
EXCLUDE_FILES = {
    ".env",                # Contains real keys / local runtime secrets
    ".env.local",          # Local development overrides
    "suraksha_netra.db",   # Local active runtime database
    "suraksha_netra.db-journal",
    ARCHIVE_NAME,
    "SURAKSHA-NETRA-COMPLETE.zip",
}

# File extensions to exclude
EXCLUDE_EXTS = {
    ".pyc",
    ".pyo",
    ".log",
    ".tmp",
}


def should_exclude(path: Path) -> bool:
    rel_parts = path.relative_to(PROJECT_ROOT).parts

    # Check directory components
    for part in rel_parts[:-1]:
        if part in EXCLUDE_DIRS:
            return True

    # Check file itself
    if path.is_file():
        if path.name in EXCLUDE_FILES:
            return True
        if path.suffix.lower() in EXCLUDE_EXTS:
            return True
        if path.name.endswith(".zip"):
            return True

    return False


def collect_files():
    included_files = []
    for root, dirs, files in os.walk(PROJECT_ROOT):
        # Prune excluded directories in-place for speed
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]

        for file in files:
            full_path = Path(root) / file
            if not should_exclude(full_path):
                rel_path = full_path.relative_to(PROJECT_ROOT)
                # Archive root prefix: suraksha-netra/
                arc_name = Path("suraksha-netra") / rel_path
                included_files.append((full_path, str(arc_name).replace("\\", "/")))

    return sorted(included_files, key=lambda x: x[1])


def main():
    print("=" * 70)
    print(" SURAKSHA NETRA — PRODUCTION PACKAGING & VERIFICATION PIPELINE")
    print("=" * 70)
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Target Archive: {OUTPUT_PROJECT_ZIP}")

    files_to_zip = collect_files()
    print(f"\nTotal eligible project files: {len(files_to_zip)}")

    # Ensure stale archive is deleted
    if OUTPUT_PROJECT_ZIP.exists():
        OUTPUT_PROJECT_ZIP.unlink()

    print(f"\nPackaging files into {ARCHIVE_NAME} with DEFLATED compression (level 6)...")
    with zipfile.ZipFile(OUTPUT_PROJECT_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for idx, (full_path, arc_name) in enumerate(files_to_zip, 1):
            zf.write(full_path, arc_name)
            if idx % 50 == 0 or idx == len(files_to_zip):
                print(f"  Processed [{idx}/{len(files_to_zip)}] files...", end="\r")

    print(f"\nZIP file successfully created at: {OUTPUT_PROJECT_ZIP}")

    # Integrity verification
    print("\nRunning archive integrity testing (testzip())...")
    with zipfile.ZipFile(OUTPUT_PROJECT_ZIP, mode="r") as zf:
        bad_file = zf.testzip()
        if bad_file:
            print(f"FATAL: Archive contains corrupted entry: {bad_file}")
            sys.exit(1)

        namelist = zf.namelist()
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        total_compressed = sum(info.compress_size for info in zf.infolist())

    archive_size_mb = OUTPUT_PROJECT_ZIP.stat().st_size / (1024 * 1024)
    print("Archive Integrity Check: PASSED (0 CRC errors, 0 corrupted files)")
    print(f"Total Archive Entries: {len(namelist)} items")
    print(f"Uncompressed Content: {total_uncompressed / (1024 * 1024):.2f} MB")
    print(f"Compressed Archive:   {archive_size_mb:.2f} MB")

    # Essential files checklist
    essential_checks = [
        "suraksha-netra/README.md",
        "suraksha-netra/WINDOWS_SETUP.md",
        "suraksha-netra/PROJECT_AUDIT.md",
        "suraksha-netra/PROJECT_STATUS.md",
        "suraksha-netra/AI-MODEL-STATUS.md",
        "suraksha-netra/verification-results/acceptance_tests_results.json",
        "suraksha-netra/backend/requirements.txt",
        "suraksha-netra/backend/.env.example",
        "suraksha-netra/backend/app.py",
        "suraksha-netra/backend/main.py",
        "suraksha-netra/backend/risk_engine.py",
        "suraksha-netra/backend/models/risk_model.joblib",
        "suraksha-netra/backend/models/risk_model_metadata.json",
        "suraksha-netra/backend/suraksha_netra_cv/suraksha_netra_cv/detector.py",
        "suraksha-netra/backend/suraksha_netra_cv/suraksha_netra_cv/bytetrack.py",
        "suraksha-netra/backend/suraksha_netra_cv/suraksha_netra_cv/pose.py",
        "suraksha-netra/backend/suraksha_netra_cv/suraksha_netra_cv/videomae.py",
        "suraksha-netra/backend/suraksha_netra_cv/suraksha_netra_cv/behavior.py",
        "suraksha-netra/backend/tests/test_camera_worker.py",
        "suraksha-netra/frontend/package.json",
        "suraksha-netra/frontend/.env.example",
        "suraksha-netra/frontend/src/app/(dashboard)/page.tsx",
        "suraksha-netra/frontend/src/app/(dashboard)/settings/page.tsx",
        "suraksha-netra/frontend/src/app/(dashboard)/alerts/page.tsx",
        "suraksha-netra/frontend/src/app/(dashboard)/incidents/page.tsx",
        "suraksha-netra/frontend/src/components/cameras/cctv-viewport.tsx",
        "suraksha-netra/scripts/verify-windows.ps1",
        "suraksha-netra/scripts/create_final_zip.py",
        "suraksha-netra/scripts/datasets/prepare_ucf_crime.py",
        "suraksha-netra/scripts/datasets/prepare_ntu_cctv_fights.py",
    ]

    print("\nVerifying essential project files:")
    all_found = True
    for item in essential_checks:
        if item in namelist:
            print(f"  [OK] {item}")
        else:
            print(f"  [MISSING] {item}")
            all_found = False

    if not all_found:
        print("ERROR: One or more essential files missing from final archive!")
        sys.exit(1)

    # Verification of strict exclusions
    forbidden_tokens = ["node_modules", ".venv", "__pycache__", ".next", ".git"]
    leaks = [entry for entry in namelist if any(token in entry for token in forbidden_tokens)]
    if leaks:
        print(f"ERROR: Found forbidden excluded entries! Examples: {leaks[:5]}")
        sys.exit(1)
    else:
        print("\nExclusion Enforcement: PASSED (zero node_modules, .venv, __pycache__, .next, .git)")

    # Copy to Desktop locations
    for desktop in DESKTOP_DIRS:
        if desktop.exists():
            dest = desktop / ARCHIVE_NAME
            print(f"\nCopying verified archive to Desktop: {dest}")
            shutil.copy2(OUTPUT_PROJECT_ZIP, dest)
            print(f"  Desktop Copy Verified: {dest.stat().st_size / (1024 * 1024):.2f} MB")

    print("\n" + "=" * 70)
    print(" SURAKSHA-NETRA-FINAL.zip CREATED AND VERIFIED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
