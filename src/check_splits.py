import os

splits = ["train", "val", "test"]
base_path = "data"

for split in splits:
    print(f"\n{split.upper()} SET:")
    split_path = os.path.join(base_path, split)
    for cls in os.listdir(split_path):
        cls_path = os.path.join(split_path, cls)
        if os.path.isdir(cls_path):
            count = len(os.listdir(cls_path))
            print(f"  {cls}: {count} images")