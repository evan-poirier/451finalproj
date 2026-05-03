import argparse
import os
import sys
import time

try:
    import geopandas as gpd
    import pandas as pd
    import mercantile
    from pystac_client import Client
    from pystac_client.exceptions import APIError
    import planetary_computer as pc
    from adlfs import AzureBlobFileSystem
except ImportError as e:
    sys.exit(f"missing deps ({e.name}): pip install geopandas pandas mercantile "
             "pystac-client planetary-computer adlfs pyarrow")


def _retry(fn, what, tries=4, base_delay=3.0):
    """Retry fn() on transient API errors with exponential backoff."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except (APIError, TimeoutError) as e:
            if attempt == tries:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            print(f"  {what} failed ({type(e).__name__}: {e}); retry {attempt}/{tries - 1} in {delay:.0f}s")
            time.sleep(delay)

DEFAULT_BBOX = [-111.08, 45.64, -110.99, 45.71]
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "footprints")
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
ZOOM = 9


def download(bbox, region="United States", out_dir=OUT_DIR):
    """Download ms-buildings footprints clipped to bbox. Returns path or None."""
    os.makedirs(out_dir, exist_ok=True)
    bbox_tag = "_".join(f"{v:.3f}" for v in bbox)
    out_path = os.path.join(out_dir, f"buildings_{bbox_tag}.geojson")
    if os.path.exists(out_path):
        print(f"already exists: {out_path}")
        return out_path

    print(f"finding ms-buildings items for bbox {bbox}")
    catalog = Client.open(STAC_URL)
    search = catalog.search(collections=["ms-buildings"], bbox=bbox)
    all_items = _retry(lambda: list(search.items()), "STAC search")
    items = [it for it in all_items if region in it.id]
    if not items:
        print(f"  no ms-buildings items for region {region!r} + bbox {bbox}")
        return None
    items.sort(key=lambda it: it.datetime, reverse=True)
    item = pc.sign(items[0])
    print(f"using item {item.id}")

    asset = item.assets["data"]
    base_path = asset.href.replace("abfs://", "")
    storage_opts = asset.extra_fields["table:storage_options"]
    fs = AzureBlobFileSystem(
        account_name=storage_opts["account_name"],
        credential=storage_opts["credential"],
    )

    quadkeys = sorted({mercantile.quadkey(t)
                       for t in mercantile.tiles(*bbox, zooms=ZOOM)})
    print(f"intersecting quadkeys at zoom {ZOOM}: {quadkeys}")

    frames = []
    for qk in quadkeys:
        qk_path = f"{base_path}/quadkey={qk}"
        if not fs.exists(qk_path):
            print(f"  skip {qk} (no partition)")
            continue
        for f in fs.ls(qk_path):
            with fs.open(f, "rb") as fp:
                gdf = gpd.read_parquet(fp)
            frames.append(gdf)
            print(f"  {qk}/{os.path.basename(f)}: {len(gdf)} rows")

    if not frames:
        print(f"  no parquet partitions matched bbox {bbox}")
        return None

    gdf_all = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    minlon, minlat, maxlon, maxlat = bbox
    clipped = gdf_all.cx[minlon:maxlon, minlat:maxlat]
    print(f"total {len(gdf_all)} rows, {len(clipped)} inside bbox")

    clipped.to_file(out_path, driver="GeoJSON")
    print(f"wrote {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", type=float, nargs=4, default=DEFAULT_BBOX,
                    metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"))
    ap.add_argument("--region", default="United States",
                    help="STAC item region name (default: United States)")
    args = ap.parse_args()

    out = download(args.bbox, args.region, OUT_DIR)
    if out is None:
        sys.exit("no footprint coverage for AOI")


if __name__ == "__main__":
    main()
