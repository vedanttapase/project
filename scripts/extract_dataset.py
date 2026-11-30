import os
import sys
import zipfile
import shutil
import time

def extract_archive():
    zip_path = r"C:\Users\Vedant Tapase\Downloads\archive (1).zip"
    dest_dir = r"C:\DATASETS\UCF-CRIME"
    
    print(f"Source ZIP: {zip_path}")
    print(f"Target Destination: {dest_dir}")
    
    if not os.path.exists(zip_path):
        print(f"ERROR: {zip_path} does not exist!")
        sys.exit(1)
        
    os.makedirs(dest_dir, exist_ok=True)
    
    # Check disk space
    total, used, free = shutil.disk_usage("C:\\")
    print(f"Available disk space on C:\\: {free / (1024**3):.2f} GB")
    
    # Inspect zip entries
    with zipfile.ZipFile(zip_path, "r") as z:
        entries = z.infolist()
        print(f"Total entries to extract: {len(entries)}")
        total_uncompressed = sum(e.file_size for e in entries)
        print(f"Total uncompressed size: {total_uncompressed / (1024**3):.2f} GB ({total_uncompressed} bytes)")
        
        for entry in entries:
            target_path = os.path.join(dest_dir, entry.filename)
            if os.path.exists(target_path):
                print(f"Skipping existing file: {entry.filename} ({os.path.getsize(target_path)} bytes)")
            else:
                print(f"Extracting {entry.filename} ({entry.file_size / (1024*1024):.2f} MB)...")
                t0 = time.time()
                z.extract(entry, dest_dir)
                t1 = time.time()
                print(f"Extracted {entry.filename} in {t1 - t0:.2f}s!")
                
    print("\nExtraction complete. Files in C:\\DATASETS\\UCF-CRIME:")
    for f in os.listdir(dest_dir):
        p = os.path.join(dest_dir, f)
        print(f"  {f} - {os.path.getsize(p) / (1024*1024):.2f} MB")

if __name__ == "__main__":
    extract_archive()
