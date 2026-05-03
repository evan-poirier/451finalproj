import argparse
import os
import sys
import time
import urllib.request

try:
    from pystac_client import Client
    from pystac_client.exceptions import APIError
    import planetary_computer as pc
except ImportError:
    sys.exit("missing deps: pip install pystac-client planetary-computer")


def _retry(fn, what, tries=4, base_delay=3.0):
    """Retry fn() on transient API/network errors with exponential backoff."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except (APIError, urllib.error.URLError, TimeoutError) as e:
            if attempt == tries:
                raise
            delay = base_delay * (2 ** (attempt - 1))
            print(f"  {what} failed ({type(e).__name__}: {e}); retry {attempt}/{tries - 1} in {delay:.0f}s")
            time.sleep(delay)

DEFAULT_BBOX = [-111.08, 45.64, -110.99, 45.71]

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "naip")
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def download(bbox, year_range="2018/2024", out_dir=OUT_DIR):
    """Download the most recent NAIP COG covering bbox. Returns path or None."""
    os.makedirs(out_dir, exist_ok=True)

    print(f"searching NAIP for bbox {bbox}")
    catalog = Client.open(STAC_URL)
    search = catalog.search(
        collections=["naip"],
        bbox=bbox,
        datetime=year_range,
    )
    items = _retry(lambda: list(search.items()), "STAC search")
    if not items:
        print(f"  no NAIP items for bbox {bbox} in {year_range}")
        return None

    items.sort(key=lambda it: it.datetime, reverse=True)
    item = items[0]
    print(f"selected item {item.id} dated {item.datetime.date()}")

    out_path = os.path.join(out_dir, f"{item.id}.tif")
    if os.path.exists(out_path):
        print(f"already exists: {out_path}")
        return out_path

    signed = pc.sign(item)
    url = signed.assets["image"].href
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, out_path)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"wrote {out_path} ({size_mb:.1f} MB)")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", type=float, nargs=4, default=DEFAULT_BBOX,
                    metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"))
    ap.add_argument("--year-range", default="2018/2024",
                    help="STAC datetime range, e.g. 2020/2024")
    args = ap.parse_args()

    out = download(args.bbox, args.year_range, OUT_DIR)
    if out is None:
        sys.exit("no NAIP items for AOI/time range")


if __name__ == "__main__":
    main()
