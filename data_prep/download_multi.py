import argparse
import sys
import traceback

from aois import AOIS
import download_naip
import download_footprints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year-range", default="2018/2024")
    ap.add_argument("--only", nargs="*", default=None,
                    help="optional AOI name allowlist (default: all)")
    args = ap.parse_args()

    selected = AOIS if not args.only else [a for a in AOIS if a["name"] in args.only]
    if not selected:
        sys.exit(f"no AOIs match --only {args.only}")

    summary = []
    for aoi in selected:
        name, bbox = aoi["name"], aoi["bbox"]
        print(f"\n=== {name} {bbox} ===")
        naip_path = fp_path = None
        try:
            naip_path = download_naip.download(bbox, args.year_range)
        except Exception:
            print(f"  NAIP download failed for {name}:")
            traceback.print_exc()
        try:
            fp_path = download_footprints.download(bbox)
        except Exception:
            print(f"  footprint download failed for {name}:")
            traceback.print_exc()
        summary.append((name, naip_path is not None, fp_path is not None))

    print("\n=== summary ===")
    for name, n_ok, f_ok in summary:
        print(f"  {name:14s} naip={'ok' if n_ok else 'MISS'}  footprints={'ok' if f_ok else 'MISS'}")
    n_full = sum(1 for _, n, f in summary if n and f)
    print(f"\n{n_full}/{len(summary)} AOIs fully downloaded")


if __name__ == "__main__":
    main()
