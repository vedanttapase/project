import os
import zipfile
import hashlib
import time
import shutil

source_dir = r"C:\dev\suraksha-netra"
desktop_zip = r"C:\Users\Vedant Tapase\Desktop\SURAKSHA-NETRA-FINAL.zip"
onedrive_zip = r"C:\Users\Vedant Tapase\OneDrive\Desktop\SURAKSHA-NETRA-FINAL.zip"

exclude_dirs = {".venv", "node_modules", ".next", "__pycache__", ".pytest_cache", ".git"}
exclude_files = {"suraksha_netra.db-journal", "desktop.ini"}

t0 = time.time()
total_uncompressed = 0
file_count = 0

print("Packaging final deliverable archive...")
with zipfile.ZipFile(desktop_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for root, dirs, files in os.walk(source_dir):
        dirs[:] = [d for d in dirs if d not in exclude_dirs]
        for f in files:
            if f in exclude_files:
                continue
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, source_dir)
            zf.write(full_path, arcname=f"suraksha-netra/{rel_path}")
            total_uncompressed += os.path.getsize(full_path)
            file_count += 1

elapsed = time.time() - t0
zip_size = os.path.getsize(desktop_zip)

# Verify CRC integrity
with zipfile.ZipFile(desktop_zip, "r") as zf:
    bad_file = zf.testzip()

# Compute SHA256
h = hashlib.sha256()
with open(desktop_zip, "rb") as f:
    while chunk := f.read(65536):
        h.update(chunk)
sha256 = h.hexdigest()

test_res = "PASSED (0 errors)" if bad_file is None else f"FAILED on {bad_file}"
print(f"PACKAGING COMPLETE in {elapsed:.2f}s")
print(f"Items packaged: {file_count}")
print(f"Uncompressed size: {total_uncompressed / (1024*1024):.2f} MB")
print(f"Compressed ZIP size: {zip_size / (1024*1024):.2f} MB ({zip_size} bytes)")
print(f"Integrity testzip(): {test_res}")
print(f"SHA256: {sha256}")

# Mirror to OneDrive Desktop if directory exists
onedrive_dir = os.path.dirname(onedrive_zip)
if os.path.exists(onedrive_dir):
    shutil.copy2(desktop_zip, onedrive_zip)
    print("Mirrored to OneDrive Desktop")
