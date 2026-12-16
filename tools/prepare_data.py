"""Training-data preparation (arXiv 2501.01427, Tab. 1, Sec. 3.2-3.3).

Every source becomes per-object samples  <out>/objects/<name>/{video.mp4, masks.npz}  listed in
<out>/raw.jsonl; `track` then adds CoTracker3 point tracks and writes the training index <out>/train.jsonl.

  convert --format palette   frame dirs + per-frame id/palette PNGs    YouTubeVOS, MOSE, VIPSeg, VSPW, MVImgNet
  convert --format ytvis     YouTube-VIS style json (RLE/polygons)       YouTubeVIS, UVO
  convert --format sav       SA-V mp4 + *_manual.json masklets           SAM2 (SA-V)
  convert --format maskvideo video + same-length mask video              ViViD (agnostic masks)
  convert --format images    image + mask pairs                          any segmented image set
  automask                   SAM2 masks for unannotated videos/images    Pexels videos/images, HDTF, CelebV-HQ
  track                      CoTracker3 tracks from X-Pose keypoints (optional) or the paper's grid fallback
"""

import argparse
import glob
import json
import os

import cv2
import imageio.v3 as iio
import numpy as np
from PIL import Image

from videoanydoor.data import grid_points, read_video

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


# ----------------------------------------------------------------------------- shared
def resize_short(frames, masks, short):
    """Down-scale so the short side is <= `short` (training crops a square and resizes to 512)."""
    h, w = frames.shape[1:3]
    s = short / min(h, w)
    if s >= 1:
        return frames, masks
    size = (round(w * s), round(h * s))
    frames = np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames])
    masks = np.stack([cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 for m in masks])
    return frames, masks


def keep_object(masks, min_frames, min_area, max_area):
    """Object present in >= min_frames frames with median area ratio in [min_area, max_area]."""
    area = masks.reshape(len(masks), -1).mean(1)
    present = area > 0
    return present.sum() >= min_frames and min_area <= np.median(area[present]) <= max_area


class Writer:
    def __init__(self, args):
        self.args, self.n = args, 0
        os.makedirs(f"{args.out}/objects", exist_ok=True)
        self.index = open(f"{args.out}/raw.jsonl", "a")

    def video(self, name, frames, masks, fps=8):
        a = self.args
        t = min(len(frames), len(masks))
        frames, masks = resize_short(frames[:t], masks[:t].astype(bool), a.short_side)
        if not keep_object(masks, a.min_frames, a.min_area, a.max_area):
            return
        d = f"{a.out}/objects/{name}"
        os.makedirs(d, exist_ok=True)
        # libx264 needs even sizes
        h, w = (frames.shape[1] // 2) * 2, (frames.shape[2] // 2) * 2
        iio.imwrite(f"{d}/video.mp4", frames[:, :h, :w], fps=fps, codec="libx264", quality=9, macro_block_size=1)
        np.savez_compressed(f"{d}/masks.npz", masks=masks[:, :h, :w])
        self.index.write(
            json.dumps({"type": "video", "video": f"{d}/video.mp4", "masks": f"{d}/masks.npz", "source": a.source})
            + "\n"
        )
        self.n += 1

    def image(self, name, img_path, mask):
        a = self.args
        if not a.min_area <= mask.mean() <= a.max_area:
            return
        d = f"{a.out}/objects/{name}"
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(f"{d}/mask.png", mask.astype(np.uint8) * 255)
        self.index.write(
            json.dumps(
                {"type": "image", "image": os.path.abspath(img_path), "mask": f"{d}/mask.png", "source": a.source}
            )
            + "\n"
        )
        self.n += 1

    def close(self):
        self.index.close()
        print(f"{self.n} objects -> {self.args.out}/raw.jsonl")


def read_frames(paths):
    return np.stack([np.asarray(Image.open(p).convert("RGB")) for p in paths])


def split_ids(id_maps, ignore):
    """(T,H,W) integer maps -> {id: (T,H,W) bool}; 0 is background."""
    ids = [i for i in np.unique(id_maps) if i != 0 and i not in ignore]
    return {int(i): id_maps == i for i in ids}


def safe(s):
    return s.strip("/").replace("/", "__")


def sub_last(path, mask_sub):
    """'old:new' -> replace the last occurrence of `old` in `path` (parent dirs may contain it too)."""
    old, new = mask_sub.split(":")
    return new.join(path.rsplit(old, 1)) if old in path else None


def rel_name(path, pattern):
    """Path relative to the non-wildcard prefix of `pattern`, without extension, as a flat name."""
    return safe(os.path.splitext(os.path.relpath(path, os.path.dirname(pattern.split("*")[0])))[0])


# ----------------------------------------------------------------------------- converters
def convert_palette(a, w):
    """Frame dirs from --frames (glob) + mask dir via --mask_sub; per-frame id/palette PNGs.
    Only annotated frames are kept (e.g. YouTube-VOS annotates every 5th frame)."""
    for vdir in sorted(glob.glob(a.frames.rstrip("/"))):
        mdir = sub_last(vdir, a.mask_sub)
        if not os.path.isdir(vdir) or mdir is None or not os.path.isdir(mdir):
            continue
        masks_by_stem = {}
        for m in os.listdir(mdir):  # "00001.png" or MVImgNet-style "00001.jpg.png"
            masks_by_stem[os.path.splitext(m)[0]] = os.path.join(mdir, m)
        pairs = []
        for f in sorted(os.listdir(vdir)):
            if f.lower().endswith(IMG_EXT):
                m = masks_by_stem.get(os.path.splitext(f)[0]) or masks_by_stem.get(f)
                if m:
                    pairs.append((os.path.join(vdir, f), m))
        if len(pairs) < a.min_frames:
            continue
        ids = np.stack([np.asarray(Image.open(m)) for _, m in pairs])
        if ids.ndim == 4:  # RGB-coded ids
            ids = (ids[..., 0].astype(np.int64) << 16) | (ids[..., 1].astype(np.int64) << 8) | ids[..., 2]
        if a.binary:
            ids = (ids > 0).astype(np.int64)
        objs = split_ids(ids, set(a.ignore))
        if objs:
            frames = read_frames([f for f, _ in pairs])
            for oid, masks in objs.items():
                w.video(f"{a.source}__{rel_name(vdir, a.frames)}__{oid}", frames, masks, a.fps)


def rle_to_mask(seg, h, w):
    from pycocotools import mask as mu

    if seg is None:
        return np.zeros((h, w), bool)
    if isinstance(seg, list):  # polygons
        return mu.decode(mu.merge(mu.frPyObjects(seg, h, w))).astype(bool)
    if isinstance(seg["counts"], list):  # uncompressed RLE
        seg = mu.frPyObjects(seg, h, w)
    return mu.decode(seg).astype(bool)


def convert_ytvis(a, w):
    meta = json.load(open(a.json))
    anns = {}
    for ann in meta["annotations"]:
        anns.setdefault(ann["video_id"], []).append(ann)
    for v in meta["videos"]:
        if v["id"] not in anns or len(v["file_names"]) < a.min_frames:
            continue
        frames = read_frames([os.path.join(a.frames_dir, f) for f in v["file_names"]])
        h, wd = frames.shape[1:3]
        for ann in anns[v["id"]]:
            masks = np.stack([rle_to_mask(s, h, wd) for s in ann["segmentations"]])
            w.video(f"{a.source}__{v['id']}__{ann['id']}", frames, masks, a.fps)


def convert_sav(a, w):
    """SA-V: masklets are annotated every 4th video frame (6 fps of 24 fps)."""
    for js in sorted(glob.glob(f"{a.root}/**/*_manual.json", recursive=True)):
        meta = json.load(open(js))
        video = read_video(js.replace("_manual.json", ".mp4"))
        idx = [i * a.sav_rate for i in range(len(meta["masklet"])) if i * a.sav_rate < len(video)]
        frames = video[idx]
        h, wd = frames.shape[1:3]
        n_obj = len(meta["masklet"][0]) if meta["masklet"] else 0
        name = os.path.basename(js).replace("_manual.json", "")
        for o in range(n_obj):
            masks = np.stack([rle_to_mask(meta["masklet"][k][o], h, wd) for k in range(len(idx))])
            w.video(f"{a.source}__{name}__{o}", frames, masks, a.fps)


def convert_maskvideo(a, w):
    for vp in sorted(glob.glob(a.videos, recursive=True)):
        mp = sub_last(vp, a.mask_sub)
        if mp is None or not os.path.exists(mp):
            continue
        frames, mvid = read_video(vp), read_video(mp)
        w.video(f"{a.source}__{rel_name(vp, a.videos)}", frames, mvid.max(-1) > 127, a.fps)


def convert_images(a, w):
    for ip in sorted(glob.glob(a.images, recursive=True)):
        mp = sub_last(ip, a.mask_sub)
        if mp is not None and not os.path.exists(mp):  # masks often use another extension
            mp = next(iter(glob.glob(os.path.splitext(mp)[0] + ".*")), None)
        if mp is None or not os.path.exists(mp):
            continue
        m = np.asarray(Image.open(mp))
        w.image(f"{a.source}__{rel_name(ip, a.images)}", ip, (m.max(-1) if m.ndim == 3 else m) > 127)


# ----------------------------------------------------------------------------- SAM2 auto-annotation
def automask(a, w):
    """Unannotated data: SAM2 automatic masks on the first frame, then SAM2 video propagation."""
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor, pipeline

    gen = pipeline("mask-generation", model=a.sam2, device=0, dtype=torch.float32, model_kwargs={"use_kernels": False})

    def pick(img):
        out = gen(Image.fromarray(img), points_per_batch=64, pred_iou_thresh=0.88, stability_score_thresh=0.92)
        ms = [(np.asarray(m, bool), float(s)) for m, s in zip(out["masks"], out["scores"])]
        ms = [(m, s) for m, s in ms if a.min_area <= m.mean() <= a.max_area]
        chosen = []
        for m, _ in sorted(ms, key=lambda x: -x[1]):  # greedy, drop masks overlapping a better one
            if all((m & c).sum() < 0.3 * min(m.sum(), c.sum()) for c in chosen):
                chosen.append(m)
            if len(chosen) == a.max_objects:
                break
        return chosen

    paths = sorted(glob.glob(a.inputs, recursive=True))
    if a.kind == "images":
        for p in paths:
            img = np.asarray(Image.open(p).convert("RGB"))
            for k, m in enumerate(pick(img)):
                w.image(f"{a.source}__{rel_name(p, a.inputs)}__{k}", p, m)
        return

    proc = Sam2VideoProcessor.from_pretrained(a.sam2)
    model = Sam2VideoModel.from_pretrained(a.sam2, use_kernels=False).to("cuda", torch.bfloat16).eval()
    for p in paths:
        frames = read_video(p)[: a.max_frames : a.frame_step]
        frames, _ = resize_short(frames, np.zeros(frames.shape[:3], bool), a.short_side)
        init = pick(frames[0])
        if not init or len(frames) < a.min_frames:
            continue
        sess = proc.init_video_session(video=list(frames), inference_device="cuda", dtype=torch.bfloat16)
        ids = list(range(1, len(init) + 1))
        proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=ids, input_masks=init)
        masks = np.zeros((len(init), len(frames), *frames.shape[1:3]), bool)
        with torch.no_grad():
            model(inference_session=sess, frame_idx=0)
            for out in model.propagate_in_video_iterator(sess):
                pm = proc.post_process_masks([out.pred_masks], original_sizes=[frames.shape[1:3]], binarize=True)[0]
                masks[:, out.frame_idx] = pm[:, 0].cpu().numpy()
        for k in range(len(init)):
            w.video(f"{a.source}__{rel_name(p, a.inputs)}__{k}", frames, masks[k], a.fps)


# ----------------------------------------------------------------------------- tracks
def track(a):
    """Track initial points through the whole video (selection per clip happens in the dataset, Fig. 3)."""
    import torch
    from cotracker.predictor import CoTrackerPredictor
    from huggingface_hub import hf_hub_download

    ckpt = a.cotracker if os.path.exists(a.cotracker) else hf_hub_download("facebook/cotracker3", "scaled_offline.pth")
    tracker = CoTrackerPredictor(checkpoint=ckpt, offline=True, window_len=60).cuda().eval()
    items = [json.loads(l) for l in open(a.index) if l.strip()]
    done = 0
    with open(a.out, "w") as out:
        for it in items:
            if it["type"] == "image":  # trajectories of image-simulated videos are analytic
                out.write(json.dumps(it) + "\n")
                continue
            tp = it["masks"].replace("masks.npz", "tracks.npz")
            if not os.path.exists(tp) or a.overwrite:
                frames, masks = read_video(it["video"]), np.load(it["masks"])["masks"]
                t = min(len(frames), len(masks))
                frames, masks = frames[:t], masks[:t]
                q = queries_for(it, masks, a)
                if not len(q):
                    continue
                video = torch.from_numpy(frames).permute(0, 3, 1, 2)[None].float().cuda()
                with torch.no_grad():
                    tr, vis = tracker(video, queries=torch.from_numpy(q)[None].float().cuda())
                np.savez_compressed(tp, tracks=tr[0].cpu().numpy().astype(np.float32), vis=vis[0].cpu().numpy() > 0.5)
            out.write(json.dumps({**it, "tracks": tp}) + "\n")
            done += 1
    print(f"tracked {done} videos -> {a.out}")


def queries_for(item, masks, a):
    """(M,3) rows of (t,x,y): X-Pose keypoints if provided, else a grid on the object (first & last frame)."""
    if a.keypoints_dir:
        kp = os.path.join(a.keypoints_dir, os.path.basename(os.path.dirname(item["masks"])) + ".npy")
        if os.path.exists(kp):
            q = np.load(kp).astype(np.float32)
            if len(q):
                return q
    present = np.nonzero(masks.reshape(len(masks), -1).any(1))[0]
    if not len(present):
        return np.zeros((0, 3), np.float32)
    out = []
    for t in sorted({int(present[0]), int(present[-1])}):
        step = max(4, int(np.sqrt(masks[t].sum() / a.points_per_frame)))
        g = grid_points(masks[t], step)
        out.append(np.concatenate([np.full((len(g), 1), t, np.float32), g], 1))
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", required=True)
    common.add_argument("--source", required=True, help="dataset tag, e.g. youtubevos")
    common.add_argument("--short_side", type=int, default=640)
    common.add_argument("--min_frames", type=int, default=16)
    common.add_argument("--min_area", type=float, default=0.01)
    common.add_argument("--max_area", type=float, default=0.6)
    common.add_argument("--fps", type=int, default=8)

    c = sub.add_parser("convert", parents=[common])
    c.add_argument("--format", required=True, choices=["palette", "ytvis", "sav", "maskvideo", "images"])
    c.add_argument("--frames", help="palette: glob of per-video frame directories")
    c.add_argument("--frames_dir", help="ytvis: root that json file_names are relative to")
    c.add_argument("--ignore", type=int, nargs="*", default=[255])
    c.add_argument("--binary", action="store_true", help="palette: any non-zero pixel is the object")
    c.add_argument("--json")
    c.add_argument("--root")
    c.add_argument("--sav_rate", type=int, default=4)
    c.add_argument("--videos", help="maskvideo: glob of videos")
    c.add_argument("--images", help="images: glob of images")
    c.add_argument(
        "--mask_sub",
        default="JPEGImages:Annotations",
        help="old:new substitution (last occurrence) mapping a frame dir / video / image path to its mask",
    )

    m = sub.add_parser("automask", parents=[common])
    m.add_argument("--inputs", required=True, help="glob of videos or images")
    m.add_argument("--kind", choices=["videos", "images"], default="videos")
    m.add_argument("--sam2", default="pretrained/sam2.1-hiera-large", help="local dir or HF id")
    m.add_argument("--max_objects", type=int, default=2)
    m.add_argument("--max_frames", type=int, default=240)
    m.add_argument("--frame_step", type=int, default=1)

    t = sub.add_parser("track")
    t.add_argument("--index", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--keypoints_dir", help="optional X-Pose output: <object_name>.npy with (M,3) rows t,x,y")
    t.add_argument("--cotracker", default="pretrained/cotracker3/scaled_offline.pth", help="falls back to the HF hub")
    t.add_argument("--points_per_frame", type=int, default=150)
    t.add_argument("--overwrite", action="store_true")

    a = p.parse_args()
    if a.cmd == "track":
        return track(a)
    w = Writer(a)
    try:
        if a.cmd == "automask":
            automask(a, w)
        else:
            {
                "palette": convert_palette,
                "ytvis": convert_ytvis,
                "sav": convert_sav,
                "maskvideo": convert_maskvideo,
                "images": convert_images,
            }[a.format](a, w)
    finally:
        w.close()


if __name__ == "__main__":
    main()
