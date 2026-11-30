import zipfile
import collections

archive_path = r"C:\Users\Vedant Tapase\Downloads\archive.zip"
print(f"Reading index of {archive_path}...")

train_categories = collections.defaultdict(int)
test_categories = collections.defaultdict(int)
other_files = []

with zipfile.ZipFile(archive_path, "r") as z:
    for name in z.namelist():
        parts = name.split("/")
        if len(parts) >= 3:
            split = parts[0]
            cat = parts[1]
            if split == "Train":
                train_categories[cat] += 1
            elif split == "Test":
                test_categories[cat] += 1
            else:
                other_files.append(name)
        else:
            other_files.append(name)

print("\n=== UCF-CRIME Train Categories & Frame Counts ===")
for cat, count in sorted(train_categories.items()):
    print(f"  {cat}: {count} frames")

print("\n=== UCF-CRIME Test Categories & Frame Counts ===")
for cat, count in sorted(test_categories.items()):
    print(f"  {cat}: {count} frames")

print(f"\nTotal Train frames: {sum(train_categories.values())}")
print(f"Total Test frames: {sum(test_categories.values())}")
print(f"Other items: {other_files}")
