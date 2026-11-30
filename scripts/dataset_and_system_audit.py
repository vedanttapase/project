import os
import sys
import zipfile
import collections
import re
import shutil
import psutil
import time

def audit_system_resources():
    print("=== 1. SYSTEM RESOURCES AUDIT ===")
    # CPU
    cpu_count_logical = os.cpu_count()
    cpu_percent = psutil.cpu_percent(interval=0.5)
    print(f"CPU: {cpu_count_logical} logical cores | Current CPU usage: {cpu_percent}%")
    
    # RAM
    vm = psutil.virtual_memory()
    print(f"RAM: Total={vm.total / (1024**3):.2f} GB | Available={vm.available / (1024**3):.2f} GB | Used={vm.used / (1024**3):.2f} GB ({vm.percent}%)")
    
    # Disk Space
    total, used, free = shutil.disk_usage("C:\\")
    print(f"Disk C:\\: Total={total / (1024**3):.2f} GB | Free={free / (1024**3):.2f} GB | Used={used / (1024**3):.2f} GB")
    
    # GPU / PyTorch
    try:
        import torch
        cuda_avail = torch.cuda.is_available()
        cuda_dev = torch.cuda.get_device_name(0) if cuda_avail else "None (CPU only)"
        print(f"PyTorch Version: {torch.__version__} | CUDA Available: {cuda_avail} | Device: {cuda_dev}")
    except Exception as e:
        print(f"PyTorch CUDA check failed: {e}")

def audit_archive_1():
    print("\n=== 2. AUDIT ARCHIVE (1).ZIP (540 MB) ===")
    p1 = r"C:\Users\Vedant Tapase\Downloads\archive (1).zip"
    if not os.path.exists(p1):
        print(f"Missing: {p1}")
        return
    print(f"Path: {p1} ({os.path.getsize(p1) / (1024*1024):.2f} MB)")
    with zipfile.ZipFile(p1, "r") as z:
        for info in z.infolist():
            print(f"  {info.filename}: uncompressed={info.file_size / (1024*1024):.2f} MB, compressed={info.compress_size / (1024*1024):.2f} MB")
    
    extracted_dir = r"C:\DATASETS\UCF-CRIME"
    if os.path.exists(extracted_dir):
        print(f"Extracted files in {extracted_dir}:")
        for f in os.listdir(extracted_dir):
            fp = os.path.join(extracted_dir, f)
            print(f"  {f} ({os.path.getsize(fp) / (1024*1024):.2f} MB)")

def audit_archive_ucf():
    print("\n=== 3. AUDIT ARCHIVE.ZIP (11.28 GB) — UCF-CRIME DATASET ===")
    p2 = r"C:\Users\Vedant Tapase\Downloads\archive.zip"
    if not os.path.exists(p2):
        print(f"Missing: {p2}")
        return
    print(f"Path: {p2} ({os.path.getsize(p2) / (1024*1024):.2f} MB)")
    
    # Count distinct video IDs per category in Train and Test
    train_videos = collections.defaultdict(set)
    test_videos = collections.defaultdict(set)
    train_frames = collections.defaultdict(int)
    test_frames = collections.defaultdict(int)
    
    # Video name regex: e.g. "Abuse028_x264_100.png" -> video_id: "Abuse028_x264"
    video_regex = re.compile(r"^(.+)_\d+\.png$", re.IGNORECASE)
    
    t0 = time.time()
    with zipfile.ZipFile(p2, "r") as z:
        names = z.namelist()
        total_files = len(names)
        print(f"Total entries in archive.zip: {total_files}")
        
        for name in names:
            parts = name.split("/")
            if len(parts) >= 3:
                split, cat, filename = parts[0], parts[1], parts[2]
                m = video_regex.match(filename)
                vid_id = m.group(1) if m else filename
                if split == "Train":
                    train_videos[cat].add(vid_id)
                    train_frames[cat] += 1
                elif split == "Test":
                    test_videos[cat].add(vid_id)
                    test_frames[cat] += 1

    t1 = time.time()
    print(f"Indexed {total_files} files in {t1 - t0:.2f} seconds.")
    
    print("\n--- UCF-Crime Categories & Video Counts ---")
    all_cats = sorted(set(list(train_videos.keys()) + list(test_videos.keys())))
    print(f"{'Category':<16} | {'Train Videos':<13} | {'Train Frames':<13} | {'Test Videos':<12} | {'Test Frames':<12}")
    print("-" * 75)
    for cat in all_cats:
        tr_v = len(train_videos[cat])
        tr_f = train_frames[cat]
        te_v = len(test_videos[cat])
        te_f = test_frames[cat]
        print(f"{cat:<16} | {tr_v:<13} | {tr_f:<13} | {te_v:<12} | {te_f:<12}")
    
    total_tr_videos = sum(len(v) for v in train_videos.values())
    total_te_videos = sum(len(v) for v in test_videos.values())
    print("-" * 75)
    print(f"{'TOTAL':<16} | {total_tr_videos:<13} | {sum(train_frames.values()):<13} | {total_te_videos:<12} | {sum(test_frames.values()):<12}")
    
    # Check Data Leakage between Train and Test
    print("\n=== 4. DATA LEAKAGE CHECK (Train vs Test Video IDs) ===")
    leakage_found = False
    for cat in all_cats:
        intersection = train_videos[cat].intersection(test_videos[cat])
        if intersection:
            print(f"WARNING: Video ID leakage in {cat}: {intersection}")
            leakage_found = True
    if not leakage_found:
        print("RESULT: ZERO DATA LEAKAGE. All training and testing video sequences are completely disjoint across all 14 categories.")

if __name__ == "__main__":
    audit_system_resources()
    audit_archive_1()
    audit_archive_ucf()
