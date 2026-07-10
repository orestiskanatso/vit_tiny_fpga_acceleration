"""
build_labels.py — generate the --accuracy_labels file for vit_inference.py
from a downloaded Imagenette validation set.

Usage (on the KV260 board, after downloading + extracting imagenette2-320.tgz):
    python3 build_labels.py
    python3 vit_inference.py --accuracy_dir imagenette2-320/val \
        --accuracy_labels imagenette_labels.txt --accuracy_limit 500 ...
"""
import os

# Imagenette's 10 classes -> standard ImageNet-1k index (0-999), same
# ordering DeiT-Tiny's classifier head uses.
SYNSET_TO_IDX = {
    "n01440764": 0,    # tench
    "n02102040": 217,  # English springer
    "n02979186": 482,  # cassette player
    "n03000684": 491,  # chain saw
    "n03028079": 497,  # church
    "n03394916": 566,  # French horn
    "n03417042": 569,  # garbage truck
    "n03425413": 571,  # gas pump
    "n03445777": 574,  # golf ball
    "n03888257": 701,  # parachute
}

VAL_DIR = "imagenette2-320/val"
OUT_FILE = "imagenette_labels.txt"
IMAGE_EXTS = (".jpeg", ".jpg", ".png")


def main():
    if not os.path.isdir(VAL_DIR):
        raise FileNotFoundError(
            f"{VAL_DIR} not found — download+extract imagenette2-320.tgz first:\n"
            f"  wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz\n"
            f"  tar -xzf imagenette2-320.tgz"
        )

    n_written = 0
    with open(OUT_FILE, "w") as f:
        for synset, idx in SYNSET_TO_IDX.items():
            d = os.path.join(VAL_DIR, synset)
            if not os.path.isdir(d):
                print(f"  WARNING: missing synset dir {d}, skipping")
                continue
            for fn in sorted(os.listdir(d)):
                if fn.lower().endswith(IMAGE_EXTS):
                    f.write(f"{synset}/{fn},{idx}\n")
                    n_written += 1

    print(f"wrote {OUT_FILE} ({n_written} labeled images across {len(SYNSET_TO_IDX)} classes)")


if __name__ == "__main__":
    main()
