"""Latent preparation and sampling (Sec. 3.1, 4.1): DDIM inversion of the source video, 50-step DDIM, CFG 10."""

import torch
import torch.nn.functional as F
from diffusers import DDIMInverseScheduler, DDIMScheduler


@torch.no_grad()
def encode(vae, video, chunk=8):
    """(B,F,3,H,W) in [-1,1] -> (B,F,4,H/8,W/8) scaled latents."""
    b = video.shape[0]
    x = video.flatten(0, 1).to(vae.dtype)
    z = torch.cat([vae.encode(x[i : i + chunk]).latent_dist.sample() for i in range(0, len(x), chunk)])
    return (z * vae.config.scaling_factor).unflatten(0, (b, -1))


@torch.no_grad()
def decode(vae, z, chunk=8):
    b = z.shape[0]
    z = z.flatten(0, 1).to(vae.dtype) / vae.config.scaling_factor
    x = torch.cat([vae.decode(z[i : i + chunk]).sample for i in range(0, len(z), chunk)])
    return x.unflatten(0, (b, -1)).clamp(-1, 1)


def inpaint_inputs(vae, video, mask):
    """Masked-video latent z_mask and 8x down-sampled mask latent (SDXL in-painting convention)."""
    masked = encode(vae, video * (mask < 0.5))
    m = F.interpolate(mask.flatten(0, 1), size=masked.shape[-2:], mode="nearest").unflatten(0, mask.shape[:2])
    return masked, m


@torch.no_grad()
def generate(
    model, vae, scheduler_dir, cond, steps=50, cfg=10.0, init="inversion", generator=None, dtype=torch.bfloat16
):
    """cond: batched output of data.make_condition (B samples). Returns edited video (B,F,3,H,W) in [-1,1]."""
    dev = next(model.parameters()).device
    c = {k: v.to(dev) for k, v in cond.items() if torch.is_tensor(v)}
    b = c["video"].shape[0]
    masked, mask = inpaint_inputs(vae, c["video"], c["mask"])
    ref_args = [c[k] for k in ("ref", "ref_pts", "vis", "traj_map")]

    def eps(z, t, keep):
        n = len(keep)
        rep = lambda x: x.repeat(n // b, *[1] * (x.dim() - 1))
        with torch.autocast("cuda", dtype=dtype, enabled=dev.type == "cuda"):
            out = model(rep(z), t, rep(mask), rep(masked), *map(rep, ref_args), keep=keep)
        return out.float()

    sched = DDIMScheduler.from_pretrained(scheduler_dir, subfolder="scheduler", clip_sample=False)
    sched.set_timesteps(steps, device=dev)
    if init == "inversion":
        inv = DDIMInverseScheduler.from_pretrained(scheduler_dir, subfolder="scheduler", clip_sample=False)
        inv.set_timesteps(steps, device=dev)
        z = encode(vae, c["video"]).float()
        uncond = torch.zeros(b, device=dev)
        for t in inv.timesteps:
            z = inv.step(eps(z, t, uncond), t, z).prev_sample
    elif init == "noise":
        z = torch.randn(masked.shape, generator=generator, device=dev) * sched.init_noise_sigma
    else:
        raise ValueError(f"unknown init {init!r}")

    keep = torch.cat([torch.ones(b), torch.zeros(b)]).to(dev)
    for t in sched.timesteps:
        e_c, e_u = eps(z, t, keep).chunk(2)
        z = sched.step(e_u + cfg * (e_c - e_u), t, z).prev_sample
    return decode(vae, z).float()
