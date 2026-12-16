"""Insert a reference object into a video.

python infer.py --video src.mp4 --ref obj.png --cond cond.json --out out.mp4 [--ckpt step0120000.safetensors]

cond.json (source-video / reference-image pixels):
  "boxes":        [[x0,y0,x1,y1], ...]  one per frame, or just [start, end] (linearly interpolated)
  "ref_points":   [[x,y], ...]          optional keypoints on the reference image
  "trajectories": [[[x,y],...], ...]    optional (F,K,2) paths of those keypoints in the video
Without trajectories the keypoints follow the boxes; without ref_points they are picked on the object.
"""

import argparse
import json

import cv2
import imageio.v3 as iio
import numpy as np
import torch
from diffusers import AutoencoderKL

from videoanydoor.data import (
    box_trajectories,
    grid_points,
    interp_boxes,
    make_condition,
    mask_boxes,
    read_video,
    select_points,
)
from videoanydoor.model import VideoAnydoor
from videoanydoor.pipeline import generate


def load_reference(path, mask_path):
    img = iio.imread(path)
    if mask_path:
        mask = iio.imread(mask_path)
        mask = (mask[..., 0] if mask.ndim == 3 else mask) > 127
    elif img.ndim == 3 and img.shape[2] == 4:
        mask = img[..., 3] > 127
    else:
        mask = np.ones(img.shape[:2], bool)
    img = np.repeat(img[..., None], 3, 2) if img.ndim == 2 else img[..., :3]
    return img, mask


def auto_points(mask, n):
    """Spread keypoints over the object: grid + NMS, outermost first."""
    cand = grid_points(mask, max(4, int(np.sqrt(mask.sum() / 400))))
    if not len(cand):
        raise ValueError("reference mask is empty")
    score = np.linalg.norm(cand - cand.mean(0), axis=1)
    radius = np.sqrt(mask.sum() / n) / 2
    return cand[select_points(cand, score, n, radius)]


def build_condition(args):
    src = read_video(args.video)[args.start : args.start + args.num_frames * args.stride : args.stride]
    if len(src) < args.num_frames:
        raise ValueError(f"video has only {len(src)} frames from --start with --stride")
    h0, w0 = src.shape[1:3]
    sx, sy = args.width / w0, args.height / h0
    frames = np.stack([cv2.resize(f, (args.width, args.height), interpolation=cv2.INTER_AREA) for f in src])

    cond = json.load(open(args.cond))
    boxes = interp_boxes(cond["boxes"], args.num_frames) * [sx, sy, sx, sy]
    ref_img, ref_mask = load_reference(args.ref, args.ref_mask)
    if "trajectories" in cond:
        if "ref_points" not in cond:
            raise ValueError("trajectories need matching ref_points")
        ref_pts = np.asarray(cond["ref_points"], np.float32)
        trajs = np.asarray(cond["trajectories"], np.float32)
        if trajs.shape != (args.num_frames, len(ref_pts), 2):
            raise ValueError(f"trajectories must be (num_frames, K, 2), got {trajs.shape}")
        trajs = trajs * [sx, sy]
    else:
        ref_pts = (
            np.asarray(cond["ref_points"], np.float32)
            if "ref_points" in cond
            else auto_points(ref_mask, args.num_points)
        )
        trajs = box_trajectories(ref_pts, mask_boxes(ref_mask[None])[0], boxes)
    vis = np.ones(trajs.shape[:2], bool)
    c = make_condition(frames, boxes, ref_img, ref_mask, ref_pts, trajs, vis, num_points=args.max_points)
    return {k: v[None] for k, v in c.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--ref_mask")
    p.add_argument("--cond", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", help="train.py checkpoint; omit only to smoke-test the untrained network")
    p.add_argument("--sdxl_inpaint", default="pretrained/sdxl-inpainting")
    p.add_argument("--motion_adapter", default="pretrained/animatediff-motion-adapter-sdxl-beta")
    p.add_argument("--dinov2", default="pretrained/dinov2-giant")
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--num_points", type=int, default=8)
    p.add_argument("--max_points", type=int, default=16)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=10.0)
    p.add_argument("--init", choices=["inversion", "noise"], default="inversion")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=8)
    args = p.parse_args()

    cond = build_condition(args)
    model = VideoAnydoor.from_pretrained(
        args.sdxl_inpaint, args.motion_adapter, args.dinov2, max_points=args.max_points
    )
    if args.ckpt:
        model.load_checkpoint(args.ckpt)
    model = model.to("cuda", torch.bfloat16).eval()
    vae = AutoencoderKL.from_pretrained(args.sdxl_inpaint, subfolder="vae", variant="fp16").to("cuda").eval()
    g = torch.Generator("cuda").manual_seed(args.seed)
    out = generate(model, vae, args.sdxl_inpaint, cond, args.steps, args.cfg, args.init, g)
    frames = ((out[0].permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).round().astype(np.uint8)
    iio.imwrite(args.out, frames, fps=args.fps)
    print(f"wrote {args.out} {frames.shape}")


if __name__ == "__main__":
    main()
