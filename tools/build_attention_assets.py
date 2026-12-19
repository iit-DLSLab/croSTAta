"""Build the web assets of the interactive attention viewer.

Each assembled frame of a rollout (``<x>/<x>_trajectory/assembled/assembled_NNN.png``) stacks the
simulator screenshot on top of four layer rows (layer 0 first). Every layer row holds the per-head
plot of the state-transition scores summed over tokens and the token x timestep heatmap. This
script slices each frame into the sim view and the four layer rows, resizes them and writes WebP files plus a manifest read by ``static/js/viewer.js``.

Usage: python3 tools/build_attention_assets.py /path/to/raw_images/ablation [--out static/attention]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

TASKS = [  # (source folder letter, slug, display name)
    ("a", "peg", "PegInsertionSide"),
    ("b", "stack", "StackCube"),
    ("c", "tworobot", "TwoRobotStackCube"),
    ("d", "g1", "UnitreeG1TransportBox"),
]
N_LAYERS = 4
ROW_H = 1475  # height of one layer row in the assembled frames (= height of the l{i} PNGs)
SIM_W = 960
LAYER_W = 1400
QUALITY = 78


def resize_w(im, w):
    return im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)


def process(job):
    src, out_dir, idx = job
    im = Image.open(src).convert("RGB")
    W, H = im.size
    top = H - N_LAYERS * ROW_H
    resize_w(im.crop((0, 0, W, top)), SIM_W).save(out_dir / f"frame_{idx:03d}.webp", quality=QUALITY, method=6)
    sizes = []
    for k in range(N_LAYERS):
        # no per-frame trim: rows are already tight (savefig bbox_inches='tight') and a fixed
        # geometry keeps the panels from jumping while scrubbing
        row = resize_w(im.crop((0, top + k * ROW_H, W, top + (k + 1) * ROW_H)), LAYER_W)
        row.save(out_dir / f"l{k}_{idx:03d}.webp", quality=QUALITY, method=6)
        sizes.append(row.size)
    return idx, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="raw_images/ablation folder")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "static" / "attention")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    manifest = {"layers": N_LAYERS, "tasks": []}
    for letter, slug, name in TASKS:
        frames = sorted((args.root / letter / f"{letter}_trajectory" / "assembled").glob("assembled_*.png"))
        if not frames:
            sys.exit(f"no assembled frames for {name} in {args.root / letter}")
        out_dir = args.out / slug
        out_dir.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers) as ex:
            results = list(ex.map(process, [(f, out_dir, i) for i, f in enumerate(frames)]))
        layer_size = results[0][1][0]
        sim = Image.open(out_dir / "frame_000.webp").size
        size_mb = sum(p.stat().st_size for p in out_dir.glob("*.webp")) / 1e6
        print(f"{name}: {len(frames)} frames, {size_mb:.1f} MB")
        manifest["tasks"].append({
            "slug": slug, "name": name, "frames": len(frames),
            "sim_size": list(sim), "layer_size": list(layer_size),
        })
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    total = sum(p.stat().st_size for p in args.out.rglob("*.webp")) / 1e6
    print(f"total {total:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
