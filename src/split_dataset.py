"""Create stratified train/val/test folders from class-folder image data."""
from pathlib import Path
import argparse
import random
import shutil

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def find_class_folders(source: Path):
    # Supports either source/class_name/images or source/PlantVillage/class_name/images.
    candidates = []
    for folder in source.rglob("*"):
        if folder.is_dir() and any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in folder.iterdir()
        ):
            candidates.append(folder)
    # Keep only leaf directories containing images directly.
    return sorted(candidates)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Root containing one folder per disease class")
    parser.add_argument("--output", default="data/split")
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.train <= 0 or args.val <= 0 or args.train + args.val >= 1:
        raise ValueError("train and val must be > 0 and sum to less than 1.")

    source, output = Path(args.source), Path(args.output)
    if not source.exists():
        raise FileNotFoundError(source)

    class_dirs = find_class_folders(source)
    if not class_dirs:
        raise RuntimeError("No class folders with image files found.")

    rng = random.Random(args.seed)
    total = 0
    for class_dir in class_dirs:
        images = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        if len(images) < 3:
            print(f"Skipping {class_dir.name}: fewer than 3 images")
            continue

        rng.shuffle(images)
        n = len(images)
        n_train = max(1, int(n * args.train))
        n_val = max(1, int(n * args.val))
        if n_train + n_val >= n:
            n_train, n_val = n - 2, 1
        splits = {
            "train": images[:n_train],
            "val": images[n_train:n_train+n_val],
            "test": images[n_train+n_val:],
        }

        for split, paths in splits.items():
            dest = output / split / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for idx, src in enumerate(paths):
                # Unique names avoid collisions when source folders share filenames.
                target = dest / f"{class_dir.name}_{idx:05d}{src.suffix.lower()}"
                shutil.copy2(src, target)
                total += 1

        print(f"{class_dir.name}: train={len(splits['train'])}, "
              f"val={len(splits['val'])}, test={len(splits['test'])}")

    print(f"\nFinished. Copied {total} images to {output.resolve()}")

if __name__ == "__main__":
    main()
