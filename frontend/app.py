import os
import sys
import time

import folium
import numpy as np
import planetary_computer as pc
import rasterio
import streamlit as st
import torch
import yaml
from PIL import Image
from pystac_client import Client
from pystac_client.exceptions import APIError
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window, bounds as win_bounds
from streamlit_folium import st_folium
from torchvision import transforms

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "RSAM-Seg-main"))
sys.path.insert(0, REPO_ROOT)

import models
from data_prep.make_tiles import compute_features  # noqa: E402

# (west, south, east, north)
MT_BBOX = (-116.05, 44.36, -104.04, 49.00)
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
TILE = 1024
THRESHOLD = 0.9


MODEL_OPTIONS = {
    "3-channel (RGB)": (
        "RSAM-Seg-main/configs/buildings-mt-3ch.yaml",
        "trained_models/3-chan-best.pth",
    ),
    "4-channel (RGB + NIR)": (
        "RSAM-Seg-main/configs/buildings-mt-4ch.yaml",
        "trained_models/4-chan-best.pth",
    ),
    "6-channel (RGB + features)": (
        "RSAM-Seg-main/configs/buildings-mt.yaml",
        "trained_models/6-chan-best.pth",
    ),
}


@st.cache_resource(show_spinner=False)
def load_model(config_path: str, checkpoint_path: str):
    with open(config_path) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.make(cfg["model"]).to(device)
    model.device = device
    sd = torch.load(checkpoint_path, map_location=device)
    if any(k.startswith("module.") for k in sd):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    return model, cfg, device, len(missing), len(unexpected)


@st.cache_resource(show_spinner=False)
def stac_client():
    return Client.open(STAC_URL)


def _search_naip(lat: float, lon: float, datetime_range: str, max_attempts: int = 4):
    """STAC search with retries — Planetary Computer often times out on the first call."""
    catalog = stac_client()
    delta = 0.0005  # ~50m bbox; bbox queries are faster than `intersects` on a point
    bbox = [lon - delta, lat - delta, lon + delta, lat + delta]
    last_err = None
    for attempt in range(max_attempts):
        try:
            search = catalog.search(
                collections=["naip"],
                bbox=bbox,
                datetime=datetime_range,
                max_items=1,
                limit=1,
            )
            return list(search.items())
        except APIError as e:
            last_err = e
            time.sleep(1.0 * (2 ** attempt))
    raise last_err


def fetch_chip_at(lat: float, lon: float):
    """Find a NAIP item at (lat, lon) and pull a 1024² window centered there."""
    items = _search_naip(lat, lon, "2018/2024")
    if not items:
        raise RuntimeError(f"no NAIP item at ({lat:.4f}, {lon:.4f})")
    item = pc.sign(items[0])
    url = item.assets["image"].href
    with rasterio.open(url) as src:
        if src.width < TILE or src.height < TILE:
            raise RuntimeError("source image smaller than tile size")
        xs, ys = warp_transform("EPSG:4326", src.crs, [lon], [lat])
        row, col = src.index(xs[0], ys[0])
        col_off = max(0, min(col - TILE // 2, src.width - TILE))
        row_off = max(0, min(row - TILE // 2, src.height - TILE))
        win = Window(col_off, row_off, TILE, TILE)
        bands = src.read([1, 2, 3, 4] if src.count >= 4 else [1, 2, 3], window=win)
        w_bounds = win_bounds(win, src.transform)
        src_crs = src.crs
    rgb_chw = bands[:3]
    nir_hw = bands[3] if bands.shape[0] >= 4 else None
    rgb = np.transpose(rgb_chw, (1, 2, 0))
    return rgb, nir_hw, {
        "item_id": items[0].id,
        "date": str(items[0].datetime.date()),
        "lat": lat,
        "lon": lon,
        "win_bounds": w_bounds,
        "src_crs": str(src_crs),
    }


RGB_MEAN = [0.485, 0.456, 0.406]
RGB_STD = [0.229, 0.224, 0.225]
FEAT_MEAN = [0.5, 0.5, 0.5]
FEAT_STD = [0.5, 0.5, 0.5]
NIR_MEAN = [0.5]
NIR_STD = [0.5]


def predict(model, device, img_rgb, nir_hw, inp_size, in_chans, threshold, use_fp16):
    rgb_pil = Image.fromarray(img_rgb)
    rgb_tf = transforms.Compose([
        transforms.Resize((inp_size, inp_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=RGB_MEAN, std=RGB_STD),
    ])
    rgb_t = rgb_tf(rgb_pil)  # (3, H, W)

    if in_chans == 6:
        if nir_hw is None:
            raise RuntimeError("model expects 6 channels but NAIP tile has no NIR band")
        rgb_chw = np.transpose(img_rgb, (2, 0, 1))
        feats_hw3 = compute_features(rgb_chw, nir_hw)  # (H, W, 3) uint8
        feat_pil = Image.fromarray(feats_hw3, mode="RGB")
        feat_tf = transforms.Compose([
            transforms.Resize((inp_size, inp_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
            transforms.Normalize(mean=FEAT_MEAN, std=FEAT_STD),
        ])
        feat_t = feat_tf(feat_pil)
        x = torch.cat([rgb_t, feat_t], dim=0).unsqueeze(0).to(device)
    elif in_chans == 4:
        if nir_hw is None:
            raise RuntimeError("model expects 4 channels but NAIP tile has no NIR band")
        nir_pil = Image.fromarray(nir_hw, mode="L")
        nir_tf = transforms.Compose([
            transforms.Resize((inp_size, inp_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=NIR_MEAN, std=NIR_STD),
        ])
        nir_t = nir_tf(nir_pil)  # (1, H, W)
        x = torch.cat([rgb_t, nir_t], dim=0).unsqueeze(0).to(device)
    else:
        x = rgb_t.unsqueeze(0).to(device)

    with torch.no_grad():
        if use_fp16 and device.type == "cuda":
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = model.infer(x)
        else:
            logits = model.infer(x)
        prob = torch.sigmoid(logits.float()).squeeze().cpu().numpy()
    mask = (prob >= threshold).astype(np.uint8) * 255
    return prob, mask


def overlay(img_rgb, mask):
    out = img_rgb.astype(np.float32)
    red = np.zeros_like(out)
    red[..., 0] = 255.0
    alpha = (mask > 0)[..., None].astype(np.float32) * 0.45
    out = out * (1 - alpha) + red * alpha
    return out.astype(np.uint8)


def main():
    st.set_page_config(page_title="Building Segmentation Model", layout="wide")
    st.title("Click a point in Montana to segment buildings")

    with st.sidebar:
        st.header("Model")
        model_choice = st.selectbox("Variant", list(MODEL_OPTIONS.keys()), index=2)
        config_rel, checkpoint_rel = MODEL_OPTIONS[model_choice]
        config = os.path.join(REPO_ROOT, config_rel)
        checkpoint = os.path.join(REPO_ROOT, checkpoint_rel)
        use_fp16 = True

    if not os.path.exists(checkpoint):
        st.error(f"Checkpoint not found:\n`{checkpoint}`")
        st.stop()
    if not os.path.exists(config):
        st.error(f"Config not found:\n`{config}`")
        st.stop()

    try:
        model, cfg, device, n_missing, n_unexpected = load_model(config, checkpoint)
    except Exception as e:
        st.exception(e)
        st.stop()
    st.caption(
        f"Loaded `{os.path.basename(checkpoint)}` on **{device}**  ·  "
        f"missing keys: {n_missing}  ·  unexpected keys: {n_unexpected}"
    )

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Pick a location")
        m = folium.Map(location=[47.0, -110.0], zoom_start=6, tiles="OpenStreetMap")
        folium.Rectangle(
            bounds=[[MT_BBOX[1], MT_BBOX[0]], [MT_BBOX[3], MT_BBOX[2]]],
            color="#3388ff", weight=2, fill=False, tooltip="Montana bbox",
        ).add_to(m)
        if "click" in st.session_state:
            folium.Marker(
                [st.session_state.click["lat"], st.session_state.click["lon"]],
                tooltip="selected",
            ).add_to(m)
        map_data = st_folium(
            m, width=None, height=500, key="mt_map",
            returned_objects=["last_clicked"],
        )

    if map_data and map_data.get("last_clicked"):
        lat = map_data["last_clicked"]["lat"]
        lon = map_data["last_clicked"]["lng"]
        in_mt = (MT_BBOX[0] <= lon <= MT_BBOX[2]
                 and MT_BBOX[1] <= lat <= MT_BBOX[3])
        if in_mt:
            st.session_state.click = {"lat": lat, "lon": lon}
        else:
            st.warning(f"Click ({lat:.3f}, {lon:.3f}) is outside Montana — ignored.")

    with right:
        st.subheader("Run model")
        if "click" not in st.session_state:
            st.info("Click somewhere on the map to pick a tile center.")
            return
        lat = st.session_state.click["lat"]
        lon = st.session_state.click["lon"]
        st.write(f"Selected: **{lat:.4f}, {lon:.4f}**")
        run = st.button("Fetch NAIP chip + predict", type="primary")

    if run:
        with st.spinner("Fetching NAIP tile..."):
            try:
                img, nir, meta = fetch_chip_at(lat, lon)
            except Exception as e:
                st.exception(e)
                st.stop()
        with st.spinner("Running model..."):
            in_chans = cfg["model"]["args"]["encoder_mode"].get("in_chans", 3)
            prob, mask = predict(
                model, device, img, nir,
                cfg["model"]["args"]["inp_size"],
                in_chans, THRESHOLD, use_fp16,
            )
        st.session_state.result = {
            "img": img, "mask": mask, "prob": prob, "meta": meta,
        }

    result = st.session_state.get("result")
    if not result:
        return

    img, mask, prob, meta = result["img"], result["mask"], result["prob"], result["meta"]
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("NAIP RGB")
        st.image(img, use_container_width=True)
    with c2:
        st.subheader("Predicted mask")
        st.image(mask, use_container_width=True)
    with c3:
        st.subheader("Overlay")
        st.image(overlay(img, mask), use_container_width=True)

    cov = (mask > 0).mean() * 100
    st.markdown(
        f"**Item:** `{meta['item_id']}`  \n"
        f"**Date:** {meta['date']}  \n"
        f"**Clicked point:** {meta['lat']:.4f}, {meta['lon']:.4f}  \n"
        f"**NAIP CRS:** {meta['src_crs']}  \n"
        f"**Predicted building coverage:** {cov:.2f}%"
    )

    with st.expander("Raw probability map"):
        st.image((prob * 255).astype(np.uint8), use_container_width=True)


if __name__ == "__main__":
    main()
