import argparse
import os
import sys

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(THIS_DIR, "RSAM-Seg-main"))

import models


def build_model(config, device):
    model = models.make(config["model"])
    model = model.to(device)
    model.device = device
    return model


def load_checkpoint(model, checkpoint_path, device):
    sd = torch.load(checkpoint_path, map_location=device)
    # checkpoints may have DDP 'module.' prefix
    if any(k.startswith("module.") for k in sd):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  {len(missing)} missing keys (first 3: {missing[:3]})")
    if unexpected:
        print(f"  {len(unexpected)} unexpected keys (first 3: {unexpected[:3]})")


RGB_MEAN = [0.485, 0.456, 0.406]
RGB_STD = [0.229, 0.224, 0.225]
FEAT_MEAN = [0.5, 0.5, 0.5]
FEAT_STD = [0.5, 0.5, 0.5]


def _default_features_path(image_path):
    parts = image_path.rsplit(os.sep + "images" + os.sep, 1)
    if len(parts) != 2:
        return None
    return parts[0] + os.sep + "features" + os.sep + parts[1]


def preprocess(image_path, inp_size, in_chans, features_path=None):
    img = Image.open(image_path).convert("RGB")
    original_size = img.size  # (W, H)
    rgb_tf = transforms.Compose([
        transforms.Resize((inp_size, inp_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=RGB_MEAN, std=RGB_STD),
    ])
    rgb_t = rgb_tf(img)  # (3, H, W)

    if in_chans == 3:
        return rgb_t.unsqueeze(0), original_size

    if in_chans != 6:
        raise ValueError(f"unsupported in_chans={in_chans}; only 3 or 6 are wired up")

    if features_path is None:
        features_path = _default_features_path(image_path)
    if features_path is None or not os.path.exists(features_path):
        raise FileNotFoundError(
            f"in_chans=6 requires a features PNG; tried {features_path!r}. "
            "Pass --features explicitly or place chips under data/chips/<split>/features/"
        )
    feats = Image.open(features_path).convert("RGB")
    feat_tf = transforms.Compose([
        transforms.Resize((inp_size, inp_size), interpolation=Image.NEAREST),
        transforms.ToTensor(),
        transforms.Normalize(mean=FEAT_MEAN, std=FEAT_STD),
    ])
    feat_t = feat_tf(feats)  # (3, H, W)
    return torch.cat([rgb_t, feat_t], dim=0).unsqueeze(0), original_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--features", default=None,
                    help="path to engineered-features PNG (auto-derived from --image when omitted)")
    ap.add_argument("--out", default="pred.png")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--fp32", action="store_true", help="disable fp16 autocast")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"device: {device}")

    print("building model")
    model = build_model(config, device)
    print(f"loading checkpoint: {args.checkpoint}")
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    inp_size = config["model"]["args"]["inp_size"]
    in_chans = config["model"]["args"]["encoder_mode"].get("in_chans", 3)
    print(f"preprocessing {args.image} to {inp_size}x{inp_size} (in_chans={in_chans})")
    inp, original_size = preprocess(args.image, inp_size, in_chans, args.features)
    inp = inp.to(device)

    use_amp = device.type == "cuda" and not args.fp32
    print(f"inference (amp={use_amp})")
    with torch.no_grad():
        if use_amp:
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = model.infer(inp)
        else:
            logits = model.infer(inp)
        prob = torch.sigmoid(logits.float()).squeeze().cpu().numpy()

    mask = (prob >= args.threshold).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode="L").resize(original_size, Image.NEAREST)
    mask_img.save(args.out)
    print(f"wrote {args.out}  (building frac: {(mask > 0).mean() * 100:.2f}%)")

    prob_path = os.path.splitext(args.out)[0] + "_prob.png"
    prob_img = Image.fromarray((prob * 255).astype(np.uint8), mode="L").resize(
        original_size, Image.BILINEAR
    )
    prob_img.save(prob_path)
    print(f"wrote {prob_path}")


if __name__ == "__main__":
    main()
