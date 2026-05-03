import argparse
import glob
import os
import random
import sys

try:
    import numpy as np
    import rasterio
    from rasterio.features import rasterize
    from rasterio.windows import Window
    import geopandas as gpd
    import pandas as pd
    from PIL import Image
except ImportError:
    sys.exit("missing deps: pip install rasterio geopandas pandas pillow numpy")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
NAIP_DIR = os.path.join(DATA_DIR, "naip")
FOOTPRINT_DIR = os.path.join(DATA_DIR, "footprints")
OUT_DIR = os.path.join(DATA_DIR, "chips")

TILE = 1024
STRIDE = 1024
MIN_BUILDING_FRAC = 0.001
MAX_BUILDING_FRAC = 0.10
MAX_NODATA_FRAC = 0.10
MAX_CHIPS = 100
VAL_FRAC = 0.2


def load_all_footprints():
    """Concatenate every GeoJSON in FOOTPRINT_DIR into one GDF (in source CRS, EPSG:4326)."""
    paths = sorted(glob.glob(os.path.join(FOOTPRINT_DIR, "*.geojson")))
    if not paths:
        sys.exit(f"no .geojson in {FOOTPRINT_DIR} — run download_footprints.py first")
    frames = []
    for p in paths:
        gdf = gpd.read_file(p)
        frames.append(gdf)
        print(f"  {os.path.basename(p)}: {len(gdf)} rows")
    combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    print(f"  combined: {len(combined)} footprints")
    return combined


def prep_out_dirs(splits=("train", "val"), root=None):
    base = root if root is not None else OUT_DIR
    for split in splits:
        for kind in ("images", "features", "nir", "masks"):
            os.makedirs(os.path.join(base, split, kind), exist_ok=True)


def compute_features(rgb_chw, nir_hw):
    """Return an (H, W, 3) uint8 array stacking [NDVI, shadow, edge]."""
    r = rgb_chw[0].astype(np.float32)
    g = rgb_chw[1].astype(np.float32)
    b = rgb_chw[2].astype(np.float32)
    nir = nir_hw.astype(np.float32)

    ndvi = (nir - r) / (nir + r + 1e-6)
    ndvi_u8 = np.clip((ndvi + 1.0) * 127.5, 0, 255).astype(np.uint8)

    visible = (r + g + b) / 3.0
    shadow = 255.0 - 0.5 * (visible + nir)
    shadow_u8 = np.clip(shadow, 0, 255).astype(np.uint8)

    gray = visible
    gy, gx = np.gradient(gray)
    edge = np.sqrt(gx * gx + gy * gy)
    edge_u8 = np.clip(edge, 0, 255).astype(np.uint8)

    return np.stack([ndvi_u8, shadow_u8, edge_u8], axis=-1)


def process_raster(naip_path, footprints_by_crs, all_footprints, stride=STRIDE):
    stem = os.path.splitext(os.path.basename(naip_path))[0]
    print(f"\nNAIP: {naip_path}")
    with rasterio.open(naip_path) as src:
        if src.count < 4:
            sys.exit(f"  expected 4-band NAIP (R,G,B,NIR) but got {src.count} bands in {naip_path}")
        raster_crs = src.crs
        raster_bounds = src.bounds
        height, width = src.height, src.width
        transform = src.transform
        print(f"  size={width}x{height} crs={raster_crs}")

        crs_key = str(raster_crs)
        if crs_key not in footprints_by_crs:
            print(f"  reprojecting footprints to {crs_key}")
            footprints_by_crs[crs_key] = all_footprints.to_crs(raster_crs)
        gdf = footprints_by_crs[crs_key]

        clipped = gdf.cx[raster_bounds.left:raster_bounds.right,
                         raster_bounds.bottom:raster_bounds.top]
        print(f"  {len(clipped)} footprints inside raster extent")
        if len(clipped) == 0:
            print("  no footprints — skipping raster")
            return [], 0

        shapes = ((g, 1) for g in clipped.geometry if g is not None and not g.is_empty)
        full_mask = rasterize(
            shapes=shapes,
            out_shape=(height, width),
            transform=transform,
            fill=0,
            dtype="uint8",
        )
        print(f"  mask coverage: {full_mask.mean() * 100:.2f}%")

        candidates = []
        skipped = 0
        for row in range(0, height - TILE + 1, stride):
            for col in range(0, width - TILE + 1, stride):
                win = Window(col, row, TILE, TILE)
                bands = src.read([1, 2, 3, 4], window=win)  # (4, H, W)
                rgb = bands[:3]
                nir = bands[3]
                mask = full_mask[row:row + TILE, col:col + TILE]

                nodata_frac = float(((rgb == 0).all(axis=0)).mean())
                if nodata_frac > MAX_NODATA_FRAC:
                    skipped += 1
                    continue
                bf = mask.mean()
                if bf < MIN_BUILDING_FRAC or bf > MAX_BUILDING_FRAC:
                    skipped += 1
                    continue

                candidates.append({
                    "name": f"{stem}_{row}_{col}.png",
                    "image": np.transpose(rgb, (1, 2, 0)),
                    "features": compute_features(rgb, nir),
                    "nir": nir.astype("uint8"),
                    "mask": (mask * 255).astype("uint8"),
                })

        print(f"  candidates={len(candidates)} skipped={skipped}")
        return candidates, skipped


def write_chip(cand, split, root=None):
    base = root if root is not None else OUT_DIR
    name = cand["name"]
    Image.fromarray(cand["image"], mode="RGB").save(
        os.path.join(base, split, "images", name)
    )
    Image.fromarray(cand["features"], mode="RGB").save(
        os.path.join(base, split, "features", name)
    )
    Image.fromarray(cand["nir"], mode="L").save(
        os.path.join(base, split, "nir", name)
    )
    Image.fromarray(cand["mask"], mode="L").save(
        os.path.join(base, split, "masks", name)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    naip_paths = sorted(glob.glob(os.path.join(NAIP_DIR, "*.tif")))
    if not naip_paths:
        sys.exit(f"no NAIP tif in {NAIP_DIR} — run download_naip.py first")
    print(f"found {len(naip_paths)} NAIP raster(s)")

    print("loading footprints")
    all_footprints = load_all_footprints()

    prep_out_dirs()
    rng = random.Random(args.seed)
    footprints_by_crs = {}

    all_candidates = []
    total_skipped = 0
    for p in naip_paths:
        cands, s = process_raster(p, footprints_by_crs, all_footprints)
        all_candidates.extend(cands)
        total_skipped += s

    print(f"\nfound {len(all_candidates)} filter-passing candidates "
          f"across {len(naip_paths)} rasters; skipped={total_skipped}")

    rng.shuffle(all_candidates)
    chosen = all_candidates[:MAX_CHIPS]
    n_val = int(round(len(chosen) * VAL_FRAC))
    val_chips = chosen[:n_val]
    train_chips = chosen[n_val:]
    print(f"writing: train={len(train_chips)} val={len(val_chips)} "
          f"(cap={MAX_CHIPS})")

    for c in train_chips:
        write_chip(c, "train")
    for c in val_chips:
        write_chip(c, "val")

    for split in ("train", "val"):
        n = len(os.listdir(os.path.join(OUT_DIR, split, "images")))
        print(f"  {split}: {n} chips")


if __name__ == "__main__":
    main()
