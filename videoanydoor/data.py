"""Conditions and training data (arXiv 2501.01427, Sec. 3.2-3.3).

All coordinates are pixel (x, y) unless a name says "normalized".
`make_condition` is shared by training and inference so both see identical inputs.
"""

import json
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

PALETTE = np.array(
    [
        [230, 25, 75],
        [60, 180, 75],
        [255, 225, 25],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
        [240, 50, 230],
        [210, 245, 60],
        [250, 190, 212],
        [0, 128, 128],
        [220, 190, 255],
        [170, 110, 40],
        [255, 250, 200],
        [128, 0, 0],
        [170, 255, 195],
    ],
    dtype=np.uint8,
)


# ----------------------------------------------------------------------------- trajectories
def grid_points(mask, step):
    """Pixel centres on a regular grid that fall inside `mask` (H,W) -> (M,2)."""
    ys, xs = np.mgrid[step // 2 : mask.shape[0] : step, step // 2 : mask.shape[1] : step]
    keep = mask[ys, xs] > 0
    return np.stack([xs[keep], ys[keep]], -1).astype(np.float32)


def path_length(tracks, vis):
    """tracks (F,M,2), vis (F,M) -> (M,) length over consecutive visible steps."""
    seg = np.linalg.norm(np.diff(tracks, axis=0), axis=-1) * (vis[1:] & vis[:-1])
    return seg.sum(0)


def select_points(points, score, n, radius, rng=None):
    """Fig. 3: NMS drops densely packed points, then keep the `n` highest-score (largest-motion) ones.
    `rng` breaks near-ties (<1%) randomly, e.g. pure translation where every point moves equally."""
    if rng is not None:
        score = score + rng.random(len(score)) * 0.01 * (np.abs(score).max() + 1e-6)
    kept = []
    for i in np.argsort(-score, kind="stable"):
        if all(np.linalg.norm(points[i] - points[j]) >= radius for j in kept):
            kept.append(i)
            if len(kept) == n:
                break
    return np.array(kept, dtype=np.int64)


def mask_boxes(masks):
    """(F,H,W) -> (F,4) x0,y0,x1,y1 (exclusive); empty frames copy the nearest non-empty box."""
    boxes = np.full((len(masks), 4), np.nan, np.float32)
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        if len(xs):
            boxes[i] = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    valid = np.nonzero(~np.isnan(boxes[:, 0]))[0]
    if not len(valid):
        raise ValueError("object mask is empty in every frame")
    for i in range(len(boxes)):
        boxes[i] = boxes[valid[np.abs(valid - i).argmin()]]
    return boxes


def expand_boxes(boxes, ratio, hw, union_thresh=0.1):
    """Loosely-surrounding boxes (Tab. 6 'tight box' is worse); near-static objects use the union box."""
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    half = (boxes[:, 2:] - boxes[:, :2]) * ratio / 2
    out = np.concatenate([c - half, c + half], 1)
    size = (boxes[:, 2:] - boxes[:, :2]).mean()
    if np.linalg.norm(c - c[0], axis=1).max() < union_thresh * size:
        out[:] = np.concatenate([out[:, :2].min(0), out[:, 2:].max(0)])
    out[:, 0::2] = out[:, 0::2].clip(0, hw[1])
    out[:, 1::2] = out[:, 1::2].clip(0, hw[0])
    return out


def interp_boxes(boxes, n):
    """Start/end (or any K) boxes -> n boxes by linear interpolation."""
    boxes = np.asarray(boxes, np.float32)
    if len(boxes) == n:
        return boxes
    src = np.linspace(0, 1, len(boxes))
    return np.stack([np.interp(np.linspace(0, 1, n), src, boxes[:, j]) for j in range(4)], 1)


def box_trajectories(ref_pts, ref_box, boxes):
    """Move reference keypoints with the box sequence: (K,2), (4,), (F,4) -> (F,K,2)."""
    rel = (ref_pts - ref_box[:2]) / (ref_box[2:] - ref_box[:2])
    return boxes[:, None, :2] + rel[None] * (boxes[:, None, 2:] - boxes[:, None, :2])


# ----------------------------------------------------------------------------- condition builder
def prep_reference(img, mask, pts, size):
    """Background-removed, centred, square reference (Sec. 3.1). Returns uint8 (S,S,3), pts normalized."""
    x0, y0, x1, y1 = mask_boxes(mask[None])[0].astype(int)
    obj = np.where(mask[y0:y1, x0:x1, None] > 0, img[y0:y1, x0:x1], 255).astype(np.uint8)
    h, w = obj.shape[:2]
    side = max(h, w)
    py, px = (side - h) // 2, (side - w) // 2
    sq = np.full((side, side, 3), 255, np.uint8)
    sq[py : py + h, px : px + w] = obj
    ref = cv2.resize(sq, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)
    pts = (np.asarray(pts, np.float32) - [x0 - px, y0 - py]) / side
    return ref, pts


def draw_traj_maps(trajs, vis, hw, radius=4, thickness=2):
    """Per-frame colour-coded trajectory maps c_mot: history polyline + current point. -> (F,H,W,3) uint8."""
    f, k = vis.shape
    maps = np.zeros((f, *hw, 3), np.uint8)
    p = np.round(trajs).astype(np.int32)
    for n in range(f):
        for i in range(k):
            col = tuple(int(c) for c in PALETTE[i % len(PALETTE)])
            for t in range(1, n + 1):
                if vis[t, i] and vis[t - 1, i]:
                    cv2.line(maps[n], tuple(p[t - 1, i]), tuple(p[t, i]), col, thickness, cv2.LINE_AA)
            if vis[n, i]:
                cv2.circle(maps[n], tuple(p[n, i]), radius, col, -1, cv2.LINE_AA)
    return maps


def loss_weight_map(trajs, vis, hw, lam, radius):
    """Eq. (2): sum_i (lam * R_i * A_i + (1 - A_i) / N), A_i = 8x-downsampled region around trajectory i."""
    h, w = hw[0] // 8, hw[1] // 8
    valid = [i for i in range(vis.shape[1]) if vis[:, i].any()]
    if not valid:
        return np.ones((h, w), np.float32)
    out = np.zeros((h, w), np.float32)
    for i in valid:
        region = np.zeros(hw, np.uint8)
        pts = np.round(trajs[vis[:, i], i]).astype(np.int32)
        cv2.polylines(region, [pts.reshape(-1, 1, 2)], False, 1, thickness=2 * radius)
        for p in pts:
            cv2.circle(region, tuple(p), radius, 1, -1)
        r_i = region.mean()
        a_i = cv2.resize(region.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        out += lam * r_i * a_i + (1 - a_i) / len(valid)
    return out


def make_condition(
    frames, boxes, ref_img, ref_mask, ref_pts, trajs, vis, *, num_points, ref_size=512, loss_lambda=20.0, traj_radius=16
):
    """Pack one sample. frames (F,H,W,3) uint8 at model resolution; boxes (F,4); ref_* in reference-image
    pixels; trajs (F,K,2) in frame pixels; vis (F,K) bool. K <= num_points (padded with invisible points).
    """
    f, h, w = frames.shape[:3]
    if h % 64 or w % 64:
        raise ValueError(f"frame size {(h, w)} must be a multiple of 64")
    k = len(ref_pts)
    if k > num_points:
        raise ValueError(f"{k} keypoints > num_points={num_points}")
    vis = vis & (trajs[..., 0] >= 0) & (trajs[..., 0] < w) & (trajs[..., 1] >= 0) & (trajs[..., 1] < h)

    box_mask = np.zeros((f, h, w), np.float32)
    for n, (x0, y0, x1, y1) in enumerate(boxes):
        box_mask[n, int(np.floor(y0)) : int(np.ceil(y1)), int(np.floor(x0)) : int(np.ceil(x1))] = 1
    ref, ref_pts_n = prep_reference(ref_img, ref_mask, ref_pts, ref_size)
    traj_map = draw_traj_maps(trajs, vis, (h, w))
    weight = loss_weight_map(trajs, vis, (h, w), loss_lambda, traj_radius)

    pad = num_points - k
    trajs_n = np.pad(trajs / [w, h], ((0, 0), (0, pad), (0, 0)))
    vis_p = np.pad(vis, ((0, 0), (0, pad)))
    ref_pts_n = np.pad(ref_pts_n, ((0, pad), (0, 0)))

    img = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float().div(127.5).sub(1)
    return {
        "video": img(frames).permute(0, 3, 1, 2),  # (F,3,H,W) [-1,1]
        "mask": torch.from_numpy(box_mask)[:, None],  # (F,1,H,W) edited region A (box sequence)
        "ref": img(ref).permute(2, 0, 1),  # (3,S,S)
        "ref_pts": torch.from_numpy(ref_pts_n).float(),  # (P,2) normalized
        "trajs": torch.from_numpy(trajs_n).float(),  # (F,P,2) normalized
        "vis": torch.from_numpy(vis_p).float(),  # (F,P)
        "traj_map": img(traj_map).permute(0, 3, 1, 2),  # (F,3,H,W)
        "loss_weight": torch.from_numpy(weight)[None, None],  # (1,1,h,w)
    }


# ----------------------------------------------------------------------------- dataset
def read_video(path):
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"cannot read video {path}")
    return np.stack(frames)


def square_crop(hw, box, side):
    """Top-left of a side x side window centred on `box`, clamped inside the image."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return int(np.clip(cx - side / 2, 0, hw[1] - side)), int(np.clip(cy - side / 2, 0, hw[0] - side))


class VideoAnydoorDataset(Dataset):
    """jsonl index, one sample per line:
      {"type": "video", "video": a.mp4, "masks": masks.npz, "tracks": tracks.npz}
      {"type": "image", "image": b.jpg, "mask": b_mask.png}
    Written by tools/prepare_data.py: masks.npz["masks"] (T,H,W) bool, tracks.npz tracks (T,M,2) px, vis (T,M).
    """

    def __init__(
        self,
        index,
        num_frames=16,
        size=512,
        num_points=8,
        max_stride=4,
        expand=(1.1, 1.3),
        nms_radius=24,
        loss_lambda=20.0,
        traj_radius=16,
    ):
        with open(index) as f:
            self.items = [json.loads(l) for l in f if l.strip()]
        self.f, self.size, self.k, self.max_stride = num_frames, size, num_points, max_stride
        self.expand, self.nms_radius = expand, nms_radius
        self.cond_kw = dict(num_points=num_points, ref_size=size, loss_lambda=loss_lambda, traj_radius=traj_radius)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        for _ in range(20):
            item = self.items[i]
            try:
                out = self._video(item) if item["type"] == "video" else self._image(item)
                out["is_image"] = torch.tensor(float(item["type"] == "image"))
                return out
            except ValueError:  # unusable sample (too short, no visible points, empty mask)
                i = random.randrange(len(self.items))
        raise RuntimeError("could not draw a valid sample in 20 tries; check the index")

    def _boxes(self, masks):
        return expand_boxes(mask_boxes(masks), random.uniform(*self.expand), masks.shape[1:])

    def _video(self, item):
        frames, masks = read_video(item["video"]), np.load(item["masks"])["masks"] > 0
        tr = np.load(item["tracks"])
        tracks, tvis = tr["tracks"].astype(np.float32), tr["vis"].astype(bool)
        t = min(len(frames), len(masks), len(tracks))
        stride = random.randint(1, max(1, min(self.max_stride, (t - 1) // max(1, self.f - 1))))
        span = (self.f - 1) * stride + 1
        if span > t:
            raise ValueError("video too short")
        s = random.randint(0, t - span)
        clip = np.arange(s, s + span, stride)

        # reference = the frame farthest from the clip (most dissimilar appearance)
        has_obj = masks[:t].reshape(t, -1).any(1)
        dist = np.where(np.arange(t) < s, s - np.arange(t), np.arange(t) - clip[-1]).astype(float)
        dist[~has_obj] = -np.inf
        r = int(dist.argmax())
        if not np.isfinite(dist[r]):
            raise ValueError("no frame contains the object")

        side = min(frames.shape[1:3])
        x0, y0 = square_crop(frames.shape[1:3], mask_boxes(masks[clip]).mean(0), side)
        sc = self.size / side
        rs = lambda im, interp: cv2.resize(im[y0 : y0 + side, x0 : x0 + side], (self.size,) * 2, interpolation=interp)
        v = np.stack([rs(frames[j], cv2.INTER_AREA) for j in clip])
        m = np.stack([rs(masks[j].astype(np.uint8), cv2.INTER_NEAREST) for j in clip])
        if not m.any():
            raise ValueError("object leaves the crop")
        ct, cv = (tracks[clip] - [x0, y0]) * sc, tvis[clip]

        cand = np.nonzero(
            tvis[r]
            & cv[0]
            & (
                masks[r][
                    tracks[r, :, 1].astype(int).clip(0, masks.shape[1] - 1),
                    tracks[r, :, 0].astype(int).clip(0, masks.shape[2] - 1),
                ]
            )
        )[0]
        if not len(cand):
            raise ValueError("no point visible in both the reference and the clip")
        idx = cand[
            select_points(
                ct[0, cand], path_length(ct[:, cand], cv[:, cand]), self.k, self.nms_radius, np.random.default_rng()
            )
        ]
        return make_condition(
            v, self._boxes(m), frames[r], masks[r], tracks[r, idx], ct[:, idx], cv[:, idx], **self.cond_kw
        )

    def _image(self, item):
        img = cv2.cvtColor(cv2.imread(item["image"]), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(item["mask"], cv2.IMREAD_GRAYSCALE) > 127
        side = min(img.shape[:2])
        x0, y0 = square_crop(img.shape[:2], mask_boxes(mask[None])[0], side)
        canvas = cv2.resize(img[y0 : y0 + side, x0 : x0 + side], (self.size,) * 2, interpolation=cv2.INTER_AREA)
        cmask = cv2.resize(
            mask[y0 : y0 + side, x0 : x0 + side].astype(np.uint8), (self.size,) * 2, interpolation=cv2.INTER_NEAREST
        )
        if not cmask.any():
            raise ValueError("empty mask")

        # image -> video by manual camera motion (Sec. 3.3): equal-interval translation or progressive crop
        alpha = np.linspace(0, 1, self.f)
        if random.random() < 0.5:
            ang, mag = random.uniform(0, 2 * np.pi), random.uniform(0.1, 0.3) * self.size
            mats = [np.array([[1, 0, a * mag * np.cos(ang)], [0, 1, a * mag * np.sin(ang)]], np.float32) for a in alpha]
        else:
            cx, cy = mask_boxes(cmask[None])[0].reshape(2, 2).mean(0)
            end = random.uniform(0.6, 0.85)  # final crop size / canvas size
            zs = [1 / (1 - a * (1 - end)) for a in alpha]
            mats = [np.array([[z, 0, (1 - z) * cx], [0, z, (1 - z) * cy]], np.float32) for z in zs]
        if random.random() < 0.5:
            mats = mats[::-1]
        warp = lambda im, M, interp: cv2.warpAffine(
            im, M, (self.size,) * 2, flags=interp, borderMode=cv2.BORDER_REFLECT
        )
        v = np.stack([warp(canvas, M, cv2.INTER_LINEAR) for M in mats])
        m = np.stack([cv2.warpAffine(cmask, M, (self.size,) * 2, flags=cv2.INTER_NEAREST) for M in mats])
        if not m.any():
            raise ValueError("object leaves the frame")

        cand = grid_points(cmask, 8)
        tracks = np.stack([cand @ M[:, :2].T + M[:, 2] for M in mats])
        tvis = ((tracks >= 0) & (tracks < self.size)).all(-1)
        idx = select_points(tracks[0], path_length(tracks, tvis), self.k, self.nms_radius, np.random.default_rng())
        return make_condition(v, self._boxes(m), canvas, cmask, cand[idx], tracks[:, idx], tvis[:, idx], **self.cond_kw)
