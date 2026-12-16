"""End-to-end checks on tiny random models (CPU or GPU, ~1 min).  python -m pytest -q tests"""

import json

import cv2
import numpy as np
import pytest
import torch
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, MotionAdapter, UNet2DConditionModel, UNetMotionModel
from omegaconf import OmegaConf
from transformers import Dinov2Config, Dinov2Model

from train import sample_timesteps, set_trainable, train_step
from videoanydoor.data import VideoAnydoorDataset, loss_weight_map, select_points
from videoanydoor.model import VideoAnydoor, splat_points
from videoanydoor.pipeline import generate

DEV = "cuda" if torch.cuda.is_available() else "cpu"
F_, S = 8, 64


def tiny_model():
    torch.manual_seed(0)
    unet2d = UNet2DConditionModel(
        sample_size=8,
        in_channels=9,
        out_channels=4,
        block_out_channels=(32, 64),
        layers_per_block=2,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32,
        attention_head_dim=(2, 4),
        norm_num_groups=8,
        addition_embed_type="text_time",
        addition_time_embed_dim=8,
        projection_class_embeddings_input_dim=16 + 6 * 8,
    )
    adapter = MotionAdapter(
        block_out_channels=(32, 64),
        motion_layers_per_block=2,
        motion_num_attention_heads=2,
        motion_norm_num_groups=8,
        motion_max_seq_length=32,
        use_motion_mid_block=False,
    )  # as the SDXL adapter
    unet = UNetMotionModel.from_unet2d(unet2d, adapter)
    for p in unet.parameters():  # break symmetry (zero-init layers) so equivalence checks are meaningful
        p.data += 0.01 * torch.randn_like(p)
    dino = Dinov2Model(
        Dinov2Config(
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            image_size=28,
            patch_size=14,
        )
    )
    m = VideoAnydoor(unet, dino, max_points=16)
    m.id_extractor.size = 28
    return m.to(DEV)


def tiny_vae():
    torch.manual_seed(0)
    return AutoencoderKL(
        block_out_channels=(8, 8, 8, 8),
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        latent_channels=4,
        norm_num_groups=4,
    ).to(DEV)


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    t, h, w = 14, 80, 96
    frames, masks = np.zeros((t, h, w, 3), np.uint8), np.zeros((t, h, w), np.uint8)
    pts0 = np.stack(np.meshgrid(np.arange(22, 38, 4), np.arange(22, 38, 4)), -1).reshape(-1, 2).astype(np.float32)
    tracks = []
    for i in range(t):
        frames[i] = rng.integers(0, 255, (h, w, 3))
        x, y = 20 + 3 * i, 20 + i
        frames[i, y : y + 20, x : x + 20] = [200, 30, 30]
        masks[i, y : y + 20, x : x + 20] = 1
        tracks.append(pts0 + [3 * i, i])
    writer = cv2.VideoWriter(str(d / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 8, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()
    np.savez(d / "v_masks.npz", masks=masks)
    np.savez(d / "v_tracks.npz", tracks=np.stack(tracks), vis=np.ones((t, len(pts0)), bool))
    img = rng.integers(0, 255, (90, 70, 3)).astype(np.uint8)
    m = np.zeros((90, 70), np.uint8)
    m[30:60, 20:50] = 255
    cv2.imwrite(str(d / "i.png"), img)
    cv2.imwrite(str(d / "i_mask.png"), m)
    with open(d / "index.jsonl", "w") as f:
        f.write(
            json.dumps(
                {
                    "type": "video",
                    "video": str(d / "v.avi"),
                    "masks": str(d / "v_masks.npz"),
                    "tracks": str(d / "v_tracks.npz"),
                }
            )
            + "\n"
        )
        f.write(json.dumps({"type": "image", "image": str(d / "i.png"), "mask": str(d / "i_mask.png")}) + "\n")
    return d / "index.jsonl"


def dataset(index):
    return VideoAnydoorDataset(
        index, num_frames=F_, size=S, num_points=8, max_stride=1, nms_radius=4, loss_lambda=20.0, traj_radius=4
    )


def batch_of(ds):
    return {k: torch.stack([ds[i][k] for i in range(len(ds))]).to(DEV) for k in ds[0]}


def test_splat_points():
    pt = torch.tensor([[[5.5 / 8, 3.5 / 8]]])  # centre of pixel (x=5, y=3)
    g = splat_points(pt, torch.tensor([[[1.0, 2.0]]]), torch.ones(1, 1), 8, 8, sigma=1.0)
    assert g[0, 0].argmax().item() == 3 * 8 + 5 and torch.isclose(g[0, 1, 3, 5], torch.tensor(2.0))
    assert splat_points(pt, torch.ones(1, 1, 2), torch.zeros(1, 1), 8, 8, 1.0).abs().sum() == 0  # invisible


def test_keypoints_enter_content_features_only():
    """Moving reference key-points must change f_c; the reference image itself carries no marks."""
    m = tiny_model().eval()
    ref, vis = torch.zeros(1, 3, S, S, device=DEV), torch.ones(1, F_, 2, device=DEV)
    tm = torch.zeros(1, F_, 3, S, S, device=DEV)
    with torch.no_grad():
        a = m.pixel_warper(ref, torch.tensor([[[0.2, 0.2], [0.8, 0.8]]], device=DEV), vis, tm)
        b = m.pixel_warper(ref, torch.tensor([[[0.5, 0.2], [0.8, 0.3]]], device=DEV), vis, tm)
    assert a.shape == (F_, 32, S // 8, S // 8) and not torch.allclose(a, b)


def test_select_points_nms_then_motion():
    pts = np.array([[0, 0], [1, 0], [10, 0], [20, 0]], np.float32)
    idx = select_points(pts, np.array([5.0, 9.0, 1.0, 3.0]), n=2, radius=3)
    assert list(idx) == [1, 3]  # [0,0] suppressed by the nearby larger-motion point


def test_loss_weight_matches_eq2():
    trajs = np.array([[[16, 16]], [[48, 16]]], np.float32)
    w = loss_weight_map(trajs, np.ones((2, 1), bool), (64, 64), lam=20.0, radius=4)
    assert w.shape == (8, 8) and np.isclose(w[7, 7], 1.0)  # far from the trajectory: (1 - 0) / N
    region_ratio = (40 * 8 + np.pi * 16) / 64**2  # approx. swept band area
    assert 0.5 * 20 * region_ratio < w[2, 3] <= 20 * 0.2  # on the trajectory: lam * R_i


def test_adaptive_timesteps():
    t = sample_timesteps(torch.tensor([1.0] * 4000 + [0.0] * 4000), 1000, p=1.0)
    assert t[:4000].max() < 500 and t[4000:].min() >= 500


def test_dataset_shapes(index):
    ds = dataset(index)
    for i in range(len(ds)):
        s = ds[i]
        assert s["video"].shape == (F_, 3, S, S) and s["traj_map"].shape == (F_, 3, S, S)
        assert s["mask"].shape == (F_, 1, S, S) and s["mask"].sum() > 0
        assert s["ref"].shape == (3, S, S) and s["ref_pts"].shape == (8, 2) and s["trajs"].shape == (F_, 8, 2)
        assert s["vis"].shape == (F_, 8) and s["vis"][0].sum() > 0
        assert s["loss_weight"].shape == (1, 1, S // 8, S // 8)
        assert s["video"].min() >= -1 and s["video"].max() <= 1
        v = s["vis"].bool()
        assert (s["trajs"][v] >= 0).all() and (s["trajs"][v] < 1).all()


def test_video_keypoints_follow_object(index):
    s = dataset(index)[0]  # object moves +3px/frame in x at source res -> trajectories move right
    v = s["vis"].bool().all(0)
    dx = s["trajs"][-1, v, 0] - s["trajs"][0, v, 0]
    assert (dx > 0).all()


def test_zero_init_controlnet_is_identity(index):
    m = tiny_model().eval()
    b = batch_of(dataset(index))
    z = torch.randn(2, F_, 4, S // 8, S // 8, device=DEV)
    mask, masked = b["mask"][:, :, :, ::8, ::8], torch.randn_like(z)
    t = torch.tensor([10, 500], device=DEV)
    with torch.no_grad():
        out = m(z, t, mask, masked, b["ref"], b["ref_pts"], b["vis"], b["traj_map"])
        ctx, pooled = m.id_extractor(b["ref"])
        x = torch.cat([z, mask, masked], 2).permute(0, 2, 1, 3, 4)
        tid = torch.tensor([S, S, 0, 0, S, S], device=DEV, dtype=pooled.dtype).expand(2, -1)
        base = m.unet(
            x,
            t,
            encoder_hidden_states=ctx.repeat_interleave(F_, 0),
            added_cond_kwargs={"text_embeds": pooled, "time_ids": tid},
        ).sample.permute(0, 2, 1, 3, 4)
    assert torch.allclose(out, base, atol=1e-5)


def test_controlnet_mirrors_unet_encoder():
    m = tiny_model()
    for (n1, p1), (n2, p2) in zip(m.unet.down_blocks.named_parameters(), m.controlnet.down_blocks.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2) and p1.data_ptr() != p2.data_ptr()


def test_train_step_then_generate(index, tmp_path):
    m, vae = tiny_model(), tiny_vae()
    params = set_trainable(m, ["unet", "controlnet", "pixel_warper", "id_extractor"])
    m.enable_gradient_checkpointing()
    cfg = OmegaConf.create(
        {"adaptive_t_prob": 0.5, "cond_drop_prob": 0.5, "weighted_loss": True, "mixed_precision": "no"}
    )
    sched_cfg = dict(
        beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012, steps_offset=1, clip_sample=False
    )
    noise_sched = DDPMScheduler(**sched_cfg)
    DDIMScheduler(**sched_cfg, set_alpha_to_one=False).save_pretrained(tmp_path / "scheduler")
    b = batch_of(dataset(index))
    opt = torch.optim.AdamW(params, lr=1e-3)
    m.train()
    loss = train_step(m, vae, noise_sched, b, cfg)
    loss.backward()
    assert torch.isfinite(loss)
    no_grad = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not no_grad, f"trainable params never receive gradients: {no_grad[:5]}"
    assert m.controlnet.zero_mid.weight.grad.abs().sum() > 0
    opt.step()
    assert m.controlnet.zero_mid.weight.abs().sum() > 0
    m.eval()
    for init in ("inversion", "noise"):
        out = generate(m, vae, tmp_path, b, steps=2, cfg=10.0, init=init, dtype=torch.float32)
        assert out.shape == (2, F_, 3, S, S) and torch.isfinite(out).all()


def test_infer_cli_condition_then_generate(index, tmp_path):
    import argparse

    from infer import build_condition

    d = index.parent
    rgba = np.zeros((90, 70, 4), np.uint8)
    rgba[..., :3] = cv2.cvtColor(cv2.imread(str(d / "i.png")), cv2.COLOR_BGR2RGB)
    rgba[30:60, 20:50, 3] = 255
    cv2.imwrite(str(tmp_path / "ref.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    base = dict(
        video=str(d / "v.avi"),
        ref=str(tmp_path / "ref.png"),
        ref_mask=None,
        num_frames=F_,
        start=0,
        stride=1,
        height=S,
        width=S,
        num_points=4,
        max_points=16,
    )
    conds = {
        "boxes_only": {"boxes": [[10, 10, 40, 40], [50, 30, 90, 70]]},
        "explicit": {
            "boxes": [[10, 10, 40, 40]] * F_,
            "ref_points": [[25, 35], [45, 55]],
            "trajectories": [[[20 + i, 20], [30 + i, 30]] for i in range(F_)],
        },
    }
    m, vae = tiny_model().eval(), tiny_vae()
    DDIMScheduler(beta_schedule="scaled_linear", steps_offset=1, clip_sample=False).save_pretrained(
        tmp_path / "scheduler"
    )
    for name, cj in conds.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(cj))
        c = build_condition(argparse.Namespace(**base, cond=str(tmp_path / f"{name}.json")))
        assert c["video"].shape == (1, F_, 3, S, S) and c["vis"].shape == (1, F_, 16)
        k = int(c["vis"][0, 0].sum())
        assert k == (4 if name == "boxes_only" else 2)
        v = c["vis"][0].bool()
        assert (c["trajs"][0][v] >= 0).all() and (c["trajs"][0][v] < 1).all()
        out = generate(m, vae, tmp_path, c, steps=2, cfg=10.0, init="inversion", dtype=torch.float32)
        assert out.shape == (1, F_, 3, S, S) and torch.isfinite(out).all()
