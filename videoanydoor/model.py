"""VideoAnydoor network (arXiv 2501.01427, Sec. 3).

3D U-Net   : SDXL in-painting UNet (9-ch input) + AnimateDiff motion modules.
ID extractor: trainable DINOv2, tokens replace the text context (AnyDoor style).
Pixel warper: content encoder E_c on the reference image, motion encoder E_m on the
              trajectory maps c_mot. The key-points are inserted into the E_c *features*
              (instead of being drawn on the reference image, c_ref-key); the two
              embeddings go through two cross-attentions, are added, and feed a
              ControlNet (a trainable copy of the 3D U-Net encoder), Eq. (1).
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import MotionAdapter, UNet2DConditionModel, UNetMotionModel
from diffusers.models.modeling_utils import ModelMixin
from transformers import Dinov2Model

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def zero_module(m):
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


def splat_points(pts, feats, vis, h, w, sigma):
    """Gaussian-splat per-point features onto a (h,w) map.

    pts (B,K,2) xy in [0,1], feats (B,K,C), vis (B,K) -> (B,C,h,w).
    Pixel centres are at (i+0.5)/w.
    """
    pts = pts.float()  # geometry in fp32 (bf16 cannot resolve sub-pixel positions)
    xs = (torch.arange(w, device=pts.device, dtype=pts.dtype) + 0.5) / w
    ys = (torch.arange(h, device=pts.device, dtype=pts.dtype) + 0.5) / h
    dx = (xs.view(1, 1, 1, w) - pts[..., 0, None, None]) * w
    dy = (ys.view(1, 1, h, 1) - pts[..., 1, None, None]) * h
    g = torch.exp(-(dx**2 + dy**2) / (2 * sigma**2)) * vis[..., None, None].to(pts.dtype)
    return torch.einsum("bkhw,bkc->bchw", g.to(feats.dtype), feats)


class ConvEncoder(nn.Module):
    """3-channel image -> C-channel feature map at 1/8 resolution."""

    def __init__(self, out_ch, chs=(32, 64, 128, 256)):
        super().__init__()
        layers = [nn.Conv2d(3, chs[0], 3, padding=1), nn.SiLU()]
        for a, b in zip(chs[:-1], chs[1:]):
            layers += [nn.Conv2d(a, a, 3, padding=1), nn.SiLU(), nn.Conv2d(a, b, 3, padding=1, stride=2), nn.SiLU()]
        layers += [nn.Conv2d(chs[-1], out_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CrossAttention(nn.Module):
    """Pre-norm residual cross-attention over flattened spatial tokens."""

    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.norm_q, self.norm_kv = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.to_q, self.to_k, self.to_v = (nn.Linear(dim, dim, bias=False) for _ in range(3))
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, ctx):
        b, n, c = x.shape
        q, k, v = self.to_q(self.norm_q(x)), *(f(self.norm_kv(ctx)) for f in (self.to_k, self.to_v))
        q, k, v = (t.view(b, -1, self.heads, c // self.heads).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return x + self.to_out(o)


class PixelWarper(nn.Module):
    """Fine-grained identity + motion condition f_c (Sec. 3.2) with key-points inserted in feature space."""

    def __init__(self, dim=320, max_points=16, sigma=1.5, heads=8):
        super().__init__()
        self.sigma = sigma
        self.content_enc = ConvEncoder(dim)  # E_c
        self.motion_enc = ConvEncoder(dim)  # E_m
        self.point_emb = nn.Parameter(torch.randn(max_points, dim) * 0.02)  # key-point i <-> trajectory colour i
        self.attn_content = CrossAttention(dim, heads)
        self.attn_motion = CrossAttention(dim, heads)
        self.proj_out = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, ref, ref_pts, vis, traj_map):
        """ref (B,3,S,S), ref_pts (B,K,2) in [0,1], vis (B,F,K), traj_map (B,F,3,H,W) -> f_c (B*F, dim, H/8, W/8)."""
        b, f, k = vis.shape
        hw = traj_map.shape[-2:]
        # c_ref-key is 3xHxW (Sec. 3.1): the reference at the video resolution
        ref = F.interpolate(ref, size=hw, mode="bilinear", align_corners=False, antialias=True)
        content = self.content_enc(ref)  # E_c, (B,C,h,w)
        h, w = content.shape[-2:]
        pemb = self.point_emb[:k].unsqueeze(0).expand(b, -1, -1)
        content = content + splat_points(ref_pts, pemb, vis.amax(1), h, w, self.sigma)  # key-points in feature space
        motion = self.motion_enc(traj_map.flatten(0, 1))  # E_m, (B*F,C,h,w)

        tok = lambda x: x.flatten(2).transpose(1, 2)
        c_tok, m_tok = tok(content).repeat_interleave(f, 0), tok(motion)
        fused = self.attn_content(c_tok, m_tok) + self.attn_motion(m_tok, c_tok)  # two cross-attentions, added
        return self.proj_out(fused.transpose(1, 2).reshape(b * f, -1, h, w))


class IDExtractor(nn.Module):
    """DINOv2 tokens -> U-Net cross-attention context + SDXL pooled embedding."""

    def __init__(self, dinov2: Dinov2Model, ctx_dim, pooled_dim, size=224):
        super().__init__()
        self.dinov2, self.size = dinov2, size
        hid = dinov2.config.hidden_size
        self.proj_tokens = nn.Linear(hid, ctx_dim)
        self.proj_pooled = nn.Linear(hid, pooled_dim)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, ref):
        """ref (B,3,S,S) in [-1,1], background removed and object centred."""
        x = F.interpolate(ref, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        x = ((x + 1) / 2 - self.mean) / self.std
        tokens = self.dinov2(pixel_values=x.to(self.dinov2.dtype)).last_hidden_state  # (B,1+L,hid), layer-normed
        tokens = tokens.to(self.proj_tokens.weight.dtype)
        return self.proj_tokens(tokens), self.proj_pooled(tokens[:, 0])


class MotionControlNet(ModelMixin):
    """Trainable copy of the 3D U-Net encoder + mid block with zero convs (Eq. 1)."""

    _supports_gradient_checkpointing = True

    def __init__(self, unet: UNetMotionModel, cond_dim):
        super().__init__()
        for name in (
            "conv_in",
            "time_proj",
            "time_embedding",
            "add_time_proj",
            "add_embedding",
            "down_blocks",
            "mid_block",
        ):
            setattr(self, name, copy.deepcopy(getattr(unet, name)))
        c0 = unet.config.block_out_channels[0]
        self.cond_in = zero_module(nn.Conv2d(cond_dim, c0, 1))  # Z(f_c)
        chans = [c0]
        for blk in self.down_blocks:
            chans += [r.out_channels for r in blk.resnets]
            if blk.downsamplers is not None:
                chans += [d.out_channels for d in blk.downsamplers]
        self.zero_convs = nn.ModuleList(zero_module(nn.Conv2d(c, c, 1)) for c in chans)
        cm = self.mid_block.resnets[-1].out_channels
        self.zero_mid = zero_module(nn.Conv2d(cm, cm, 1))

    def forward(self, sample, timesteps, ctx, added_cond_kwargs, f_c):
        """sample (B,9,F,h,w); ctx (B*F,L,D); f_c (B*F,cond_dim,h,w). Same embedding path as UNetMotionModel."""
        b, _, nf = sample.shape[:3]
        emb = self.time_embedding(self.time_proj(timesteps.expand(b)).to(self.dtype))
        time_ids = self.add_time_proj(added_cond_kwargs["time_ids"].flatten()).reshape(b, -1)
        add = torch.cat([added_cond_kwargs["text_embeds"], time_ids], dim=-1).to(emb.dtype)
        emb = (emb + self.add_embedding(add)).repeat_interleave(nf, 0)

        h = self.conv_in(sample.permute(0, 2, 1, 3, 4).flatten(0, 1)) + self.cond_in(f_c)
        res = (h,)
        for blk in self.down_blocks:
            if getattr(blk, "has_cross_attention", False):
                h, r = blk(hidden_states=h, temb=emb, encoder_hidden_states=ctx, num_frames=nf)
            else:
                h, r = blk(hidden_states=h, temb=emb, num_frames=nf)
            res += r
        mid_kw = {"num_frames": nf} if hasattr(self.mid_block, "motion_modules") else {}  # SDXL adapter: no motion mid
        h = self.mid_block(h, emb, encoder_hidden_states=ctx, **mid_kw)
        return [z(r) for z, r in zip(self.zero_convs, res)], self.zero_mid(h)


class VideoAnydoor(nn.Module):
    def __init__(self, unet: UNetMotionModel, dinov2: Dinov2Model, max_points=16, warper_sigma=1.5):
        super().__init__()
        cfg = unet.config
        if cfg.in_channels != 9 or cfg.addition_embed_type != "text_time":
            raise ValueError("expects an SDXL in-painting UNet (9 input channels, text_time embedding)")
        self.unet = unet
        pooled_dim = cfg.projection_class_embeddings_input_dim - 6 * cfg.addition_time_embed_dim
        self.id_extractor = IDExtractor(dinov2, cfg.cross_attention_dim, pooled_dim)
        cdim = cfg.block_out_channels[0]
        self.pixel_warper = PixelWarper(cdim, max_points, warper_sigma)
        self.controlnet = MotionControlNet(unet, cdim)

    @classmethod
    def from_pretrained(cls, sdxl_inpaint, motion_adapter, dinov2, **kw):
        unet2d = UNet2DConditionModel.from_pretrained(sdxl_inpaint, subfolder="unet", variant="fp16")
        adapter = MotionAdapter.from_pretrained(motion_adapter, variant="fp16")
        unet = UNetMotionModel.from_unet2d(unet2d, adapter)
        return cls(unet, Dinov2Model.from_pretrained(dinov2, use_kernels=False), **kw)  # no hub-kernel downloads

    def load_checkpoint(self, path):
        """Load a train.py checkpoint (trainable params only) on top of the pretrained weights."""
        from safetensors.torch import load_file

        sd = load_file(path)
        unknown = set(sd) - set(self.state_dict())
        if unknown:
            raise ValueError(f"{path}: unknown keys, e.g. {sorted(unknown)[:5]}")
        self.load_state_dict(sd, strict=False)

    def enable_gradient_checkpointing(self):
        self.unet.enable_gradient_checkpointing()
        self.controlnet.enable_gradient_checkpointing()

    def forward(self, noisy, timesteps, mask, masked, ref, ref_pts, vis, traj_map, keep=None):
        """Predict the diffusion target.

        noisy/masked (B,F,4,h,w), mask (B,F,1,h,w), ref (B,3,S,S) in [-1,1],
        ref_pts (B,K,2) in [0,1], vis (B,F,K), traj_map (B,F,3,H,W) (c_mot),
        timesteps (B,) or scalar, keep (B,) 1 = conditional, 0 = reference dropped (CFG).
        Returns (B,F,4,h,w).
        """
        b, nf, _, h, w = noisy.shape
        timesteps = torch.as_tensor(timesteps, device=noisy.device).reshape(-1).expand(b)
        ctx, pooled = self.id_extractor(ref)
        f_c = self.pixel_warper(ref, ref_pts, vis, traj_map)
        if f_c.shape[-2:] != (h, w):
            raise ValueError(f"trajectory maps encode to {tuple(f_c.shape[-2:])}, latents are {(h, w)}")
        if keep is not None:
            keep = keep.to(ctx.dtype)
            ctx, pooled = ctx * keep[:, None, None], pooled * keep[:, None]
            f_c = f_c * keep.repeat_interleave(nf)[:, None, None, None]
        ctx = ctx.repeat_interleave(nf, 0)
        time_ids = torch.tensor([h * 8, w * 8, 0, 0, h * 8, w * 8], device=noisy.device, dtype=pooled.dtype)
        added = {"text_embeds": pooled, "time_ids": time_ids.expand(b, -1)}

        x = torch.cat([noisy, mask, masked], dim=2).permute(0, 2, 1, 3, 4)  # (B,9,F,h,w)
        down, mid = self.controlnet(x, timesteps, ctx, added, f_c)
        out = self.unet(
            x,
            timesteps,
            encoder_hidden_states=ctx,
            added_cond_kwargs=added,
            down_block_additional_residuals=down,
            mid_block_additional_residual=mid,
        ).sample
        return out.permute(0, 2, 1, 3, 4)
