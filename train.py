"""Train VideoAnydoor.  accelerate launch train.py configs/train.yaml [key=value ...]"""

import math
import os
import sys

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from diffusers import AutoencoderKL, DDPMScheduler
from omegaconf import OmegaConf
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from videoanydoor.data import VideoAnydoorDataset
from videoanydoor.model import VideoAnydoor
from videoanydoor.pipeline import encode, inpaint_inputs


def sample_timesteps(is_image, num_train, p):
    """Adaptive timestep sampling (Sec. 3.3, after AnyDoor): image-simulated videos favour late (detail)
    steps, real videos favour early (structure/motion) steps; with prob 1-p fall back to uniform."""
    half = num_train // 2
    biased = torch.randint(0, half, is_image.shape, device=is_image.device) + (1 - is_image.long()) * half
    uniform = torch.randint(0, num_train, is_image.shape, device=is_image.device)
    return torch.where(torch.rand(is_image.shape, device=is_image.device) < p, biased, uniform)


def set_trainable(model, patterns):
    model.requires_grad_(False)
    for name, p in model.named_parameters():
        if any(s in name for s in patterns):
            p.requires_grad_(True)
    model.id_extractor.dinov2.embeddings.mask_token.requires_grad_(False)  # unused by DINOv2 inference path
    return [p for p in model.parameters() if p.requires_grad]


def trainable_state_dict(model):
    return {k: v.detach().cpu().contiguous() for k, v in model.named_parameters() if v.requires_grad}


def train_step(model, vae, noise_sched, batch, cfg):
    video = batch["video"]
    with torch.no_grad():
        latents = encode(vae, video).float()
        masked, mask = inpaint_inputs(vae, video, batch["mask"])
    b = latents.shape[0]
    noise = torch.randn_like(latents)
    t = sample_timesteps(batch["is_image"], noise_sched.config.num_train_timesteps, cfg.adaptive_t_prob)
    noisy = noise_sched.add_noise(latents, noise, t)
    if noise_sched.config.prediction_type == "v_prediction":
        target = noise_sched.get_velocity(latents, noise, t)
    else:
        target = noise
    keep = (torch.rand(b, device=latents.device) >= cfg.cond_drop_prob).float()
    with torch.autocast(latents.device.type, dtype=torch.bfloat16, enabled=cfg.mixed_precision == "bf16"):
        pred = model(
            noisy,
            t,
            mask,
            masked.float(),
            batch["ref"],
            batch["ref_pts"],
            batch["vis"],
            batch["traj_map"],
            keep=keep,
        )
    w = batch["loss_weight"] if cfg.weighted_loss else torch.ones_like(batch["loss_weight"])
    return (w * (pred.float() - target) ** 2).mean()  # Eq. (2); w is (B,1,1,h,w), broadcast over F and C


def main():
    cfg = OmegaConf.merge(OmegaConf.load(sys.argv[1]), OmegaConf.from_cli(sys.argv[2:]))
    # fp32 master weights; bf16 via the explicit autocast in train_step (works for DDP and DeepSpeed alike)
    acc = Accelerator(mixed_precision="no", gradient_accumulation_steps=cfg.grad_accum)
    set_seed(cfg.seed + acc.process_index)

    model = VideoAnydoor.from_pretrained(cfg.sdxl_inpaint, cfg.motion_adapter, cfg.dinov2, max_points=cfg.max_points)
    if cfg.init_ckpt:
        model.load_checkpoint(cfg.init_ckpt)
    params = set_trainable(model, cfg.trainable)
    if cfg.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    vae = AutoencoderKL.from_pretrained(
        cfg.sdxl_inpaint, subfolder="vae", variant="fp16", torch_dtype=getattr(torch, cfg.vae_dtype)
    )
    vae.requires_grad_(False).to(acc.device)
    noise_sched = DDPMScheduler.from_pretrained(cfg.sdxl_inpaint, subfolder="scheduler")
    acc.print(f"trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M")

    ds = VideoAnydoorDataset(
        cfg.data,
        cfg.num_frames,
        cfg.size,
        cfg.num_points,
        nms_radius=cfg.nms_radius,
        loss_lambda=cfg.loss_lambda,
        traj_radius=cfg.traj_radius,
    )
    dl = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )
    if cfg.optimizer == "adamw8bit":  # fits full fine-tuning on one 80GB GPU; paper uses plain Adam
        import bitsandbytes as bnb

        opt = bnb.optim.AdamW8bit(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    elif cfg.optimizer == "adamw":
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        raise ValueError(f"unknown optimizer {cfg.optimizer}")
    model, opt, dl = acc.prepare(model, opt, dl)

    step, epochs = 0, math.ceil(cfg.max_steps * cfg.grad_accum / max(1, len(dl)))
    model.train()
    for _ in range(epochs):
        for batch in dl:
            with acc.accumulate(model):
                loss = train_step(model, vae, noise_sched, batch, cfg)
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(params, cfg.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if not acc.sync_gradients:
                continue
            step += 1
            if step % cfg.log_every == 0:
                acc.print(
                    f"step {step} loss {acc.gather(loss.detach()).mean().item():.4f} "
                    f"peak_mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB"
                )
            if step % cfg.save_every == 0 or step == cfg.max_steps:
                acc.wait_for_everyone()
                if acc.is_main_process:
                    os.makedirs(cfg.output_dir, exist_ok=True)
                    save_file(
                        trainable_state_dict(acc.unwrap_model(model)), f"{cfg.output_dir}/step{step:07d}.safetensors"
                    )
            if step == cfg.max_steps:
                return


if __name__ == "__main__":
    main()
