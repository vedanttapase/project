import os
import sys
import zipfile
import shutil
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Users\Vedant Tapase\.gemini\antigravity\scratch\suraksha-netra").resolve()
ARCHIVE_NAME = "SURAKSHA-NETRA-COMPLETE.zip"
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
    ".env",                # Contains real Fernet keys/secrets
    ".env.local",          # Local environment overrides
    "suraksha_netra.db",   # Active local SQLite database
    "suraksha_netra.db-journal",
    ARCHIVE_NAME,          # Don't zip itself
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
            
    return False

def collect_files():
    included_files = []
    for root, dirs, files in os.walk(PROJECT_ROOT):
        # Prune excluded directories in-place for fast traversal
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        
        for file in files:
            full_path = Path(root) / file
            if not should_exclude(full_path):
                rel_path = full_path.relative_to(PROJECT_ROOT)
                # Ensure archive root is 'suraksha-netra/'
                arc_name = Path("suraksha-netra") / rel_path
                included_files.append((full_path, str(arc_name).replace("\\", "/")))
    return included_files

def main():
    print(f"Collecting files from: {PROJECT_ROOT}")
    files_to_zip = collect_files()
    print(f"Total files eligible for inclusion: {len(files_to_zip)}")
    
    # Ensure any previous zip is removed before building
    if OUTPUT_PROJECT_ZIP.exists():
        OUTPUT_PROJECT_ZIP.unlink()
        
    print(f"Writing ZIP archive to: {OUTPUT_PROJECT_ZIP}")
    with zipfile.ZipFile(OUTPUT_PROJECT_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for full_path, arc_name in files_to_zip:
            zf.write(full_path, arc_name)
            
    print(f"ZIP created successfully!")
    
    # Verification
    print("Verifying archive integrity with testzip()...")
    with zipfile.ZipFile(OUTPUT_PROJECT_ZIP, mode="r") as zf:
        bad_file = zf.testzip()
        if bad_file:
            print(f"ERROR: Corrupted file in archive: {bad_file}")
            sys.exit(1)
        namelist = zf.namelist()
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        total_compressed = sum(info.compress_size for info in zf.infolist())
        
    file_size_mb = OUTPUT_PROJECT_ZIP.stat().st_size / (1024 * 1024)
    print(f"Integrity Check: PASSED (0 corrupted files)")
    print(f"Archive entry count: {len(namelist)} files")
    print(f"Uncompressed size: {total_uncompressed / (1024 * 1024):.2f} MB")
    print(f"Compressed size: {file_size_mb:.2f} MB")
    
    # Essential files checklist verification
    essential_checks = [
        "suraksha-netra/README.md",
        "suraksha-netra/WINDOWS_SETUP.md",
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
        "suraksha-netra/frontend/src/components/cameras/cctv-viewport.tsx",
        "suraksha-netra/scripts/verify-windows.ps1",
        "suraksha-netra/scripts/datasets/prepare_ucf_crime.py",
        "suraksha-netra/scripts/datasets/prepare_ntu_cctv_fights.py",
    ]
    
    print("\nVerifying essential project files:")
    all_found = True
    for essential in essential_checks:
        if essential in namelist:
            print(f"  [OK] {essential}")
        else:
            print(f"  [MISSING] {essential}")
            all_found = False
            
    if not all_found:
        print("ERROR: One or more essential files are missing from archive!")
        sys.exit(1)
        
    # Check that excluded patterns are really excluded
    forbidden_substrings = ["node_modules", ".venv", "__pycache__", ".next"]
    leaked = [name for name in namelist if any(sub in name for sub in forbidden_substrings)]
    if leaked:
        print(f"ERROR: Found excluded items in archive! Example: {leaked[:5]}")
        sys.exit(1)
    else:
        print("Exclusion check: PASSED (zero node_modules, .venv, __pycache__, or .next files)")

    # Copy to Desktop locations
    for desktop in DESKTOP_DIRS:
        if desktop.exists():
            dest = desktop / ARCHIVE_NAME
            print(f"\nCopying archive to Desktop: {dest}")
            shutil.copy2(OUTPUT_PROJECT_ZIP, dest)
            print(f"Desktop copy verified! Size: {dest.stat().st_size / (1024 * 1024):.2f} MB")
        
    print("\nALL TASKS COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
