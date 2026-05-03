import argparse
import glob
import os
import random
import sys

from make_tiles import (
    DATA_DIR, NAIP_DIR, OUT_DIR,
    load_all_footprints, prep_out_dirs, process_raster, write_chip,
)

EDA_STRIDE = 384
MAX_EDA_CHIPS = 1500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=EDA_STRIDE)
    ap.add_argument("--max-chips", type=int, default=MAX_EDA_CHIPS)
    args = ap.parse_args()

    naip_paths = sorted(glob.glob(os.path.join(NAIP_DIR, "*.tif")))
    if not naip_paths:
        sys.exit(f"no NAIP tif in {NAIP_DIR} — run download_naip.py first")
    print(f"found {len(naip_paths)} NAIP raster(s)")

    print("loading footprints")
    all_footprints = load_all_footprints()

    prep_out_dirs(splits=("eda",))
    rng = random.Random(args.seed)
    footprints_by_crs = {}

    all_candidates = []
    total_skipped = 0
    for p in naip_paths:
        cands, s = process_raster(p, footprints_by_crs, all_footprints,
                                  stride=args.stride)
        all_candidates.extend(cands)
        total_skipped += s

    print(f"\nfound {len(all_candidates)} filter-passing candidates "
          f"across {len(naip_paths)} rasters; skipped={total_skipped}")

    rng.shuffle(all_candidates)
    chosen = all_candidates[:args.max_chips]
    print(f"writing {len(chosen)} chips to data/chips/eda/ (cap={args.max_chips})")

    for c in chosen:
        write_chip(c, "eda")

    n = len(os.listdir(os.path.join(OUT_DIR, "eda", "images")))
    print(f"  eda: {n} chips")


if __name__ == "__main__":
    main()
