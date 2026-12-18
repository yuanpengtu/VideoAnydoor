
<p align="center">

  <h2 align="center">VideoAnydoor : High-fidelity Video Object Insertion with Precise Motion Control</h2>
  <p align="center">
    <a href=""><strong>Yuanpeng Tu</strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=7QvWnzMAAAAJ&hl=zh-CN"><strong>Hao Luo</strong></a>
    ·
    <a href="https://xavierchen34.github.io/"><strong>Xi Chen</strong></a>
    ·
    <a href="https://sihuiji.github.io/"><strong>Sihui Ji</strong></a>
    ·
    <a href="https://scholar.google.com/citations?user=UeltiQ4AAAAJ&hl=en"><strong>Xiang Bai</strong></a>
    <br>
    <a href="https://hszhao.github.io/"><strong>Hengshuang Zhao</strong></a><sup>†</sup>
    <br>
    <br>
        <a href="https://arxiv.org/pdf/2501.01427"><img src='https://img.shields.io/badge/arXiv-VideoAnydoor-red' alt='Paper PDF'></a>
        <a href='https://yuanpengtu.github.io/videoanydoor/'><img src='https://img.shields.io/badge/Project_Page-VideoAnydoor-blue' alt='Project Page'></a>
        <!-- <a href='https://mp.weixin.qq.com/s/vDR4kPLqnCUwfPiBNKKV9A'><img src='https://badges.aleen42.com/src/wechat.svg'></a> -->
        <!-- <a href='https://huggingface.co/Shuaishuai0219/Animate-X'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Model-yellow'></a> -->
    <br>
    <b></a>HKU &nbsp; | &nbsp; </a> Alibaba DAMO Academy &nbsp; | &nbsp; </a> Hupan Lab &nbsp; | &nbsp; </a> HUST</b>
    <br>
  </p>
</p>

This repository is the official implementation of paper "VideoAnydoor : High-fidelity Video Object Insertion with Precise Motion Control". It can insert/replace diverse objects into the videos with precise motion alignment with the given motion trajectories, where the appearance details of the reference object can be accurately preserved as well.
  <table align="center">
    <tr>
    <td>
      <img src="framework.png">
    </td>
    </tr>
  </table>


## &#x1F4CC; Updates
* [2026.12.17] 🔥 The [project page](https://yuanpengtu.github.io/videoanydoor/) has moved to https://yuanpengtu.github.io/videoanydoor/.
* [2025.1.1] 🔥 Our [paper](https://arxiv.org/pdf/2501.01427) is in public on arxiv.
* [2025.3.15] 🔥 Our [paper](https://arxiv.org/pdf/2501.01427) is accepted by SIGGRAPH 2025.
* [2025.12.5] 🔥 We are now organizing the source code and will release it recently. Sorry for the delay.
* [2026.12.16] 🔥 Code released: data preparation, training and inference. The trained checkpoint will follow.


### Introduction of VideoAnydoor

<table class="center">
<tr>
    <td width=100% style="border: none">
        <video controls loop src="https://github.com/user-attachments/assets/190f88c4-97e1-4767-bf6b-3ce59059fd9a" muted="false"></video>
    </td>
</tr>
</table>

### Visualization


<table class="center">
<tr>
    <td width=100% style="border: none">
        <video controls loop src="https://github.com/user-attachments/assets/4befa175-0e5e-48e1-9d2e-9d97d080644b" muted="false"></video>
    </td>
</tr>
</table>

### More Applications

<table class="center">
<tr>
    <td width=100% style="border: none">
        <video controls loop src="https://github.com/user-attachments/assets/bcb8d0f5-a9f5-4077-86ba-068e889d38be" muted="false"></video>
    </td>
</tr>
</table>


## TODO

- [x] Code: data preparation, model, training, inference
- [ ] Trained VideoAnydoor checkpoint
- [ ] ~200-video Pexels evaluation benchmark and evaluation scripts

## 1. Installation

Tested with Python 3.14, PyTorch 2.15 (CUDA 13.2), diffusers 0.43, transformers 5.27 on A100-80GB.

```bash
git clone https://github.com/yuanpengtu/VideoAnydoor.git && cd VideoAnydoor
pip install -r requirements.txt
# CoTracker3, only needed for data preparation
pip install https://codeload.github.com/facebookresearch/co-tracker/zip/refs/heads/main
python -m pytest -q tests        # ~40 s on tiny random models; checks data → train → inference end to end
```

## 2. Pretrained weights

VideoAnydoor is initialised from SDXL-Inpainting + the AnimateDiff SDXL motion module + DINOv2-g. Data preparation also uses SAM2.1 and CoTracker3. Download them into `pretrained/` (the default paths of every script):

```bash
bash tools/download_weights.sh pretrained                     # model only, ~10 GB
bash tools/download_weights.sh pretrained --with-data-tools   # + SAM2.1-L and CoTracker3 for data preparation, ~11 GB
```

| Path | Source | Used for |
|---|---|---|
| `pretrained/sdxl-inpainting` | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (UNet, VAE, scheduler) | 3D U-Net / ControlNet initialisation, VAE |
| `pretrained/animatediff-motion-adapter-sdxl-beta` | `guoyww/animatediff-motion-adapter-sdxl-beta` | motion modules of the 3D U-Net |
| `pretrained/dinov2-giant` | `facebook/dinov2-giant` | ID extractor |
| `pretrained/sam2.1-hiera-large` | `facebook/sam2.1-hiera-large` | masks for unannotated data |
| `pretrained/cotracker3/scaled_offline.pth` | `facebook/cotracker3` | point trajectories |

## 3. Data preparation (Tab. 1)

Each source becomes per-object samples `data/objects/<name>/{video.mp4, masks.npz}`, all appended to `data/raw.jsonl`. `track` then adds point trajectories and writes the training index `data/train.jsonl`. During training, the clip, the reference frame (the frame farthest from the clip, background removed), the loose box sequence and the 8 trajectories are sampled on the fly (Sec. 3.2–3.3).

```bash
export PYTHONPATH=.
P="python tools/prepare_data.py"
```

**Mask-annotated video datasets.** `--frames` is a glob over per-video frame directories. `--mask_sub old:new` maps a frame directory to its mask directory by replacing the last occurrence of `old`. Masks are palette/ID PNGs; every non-zero ID becomes one object (`--ignore` IDs are skipped, default 255).

```bash
# YouTube-VOS 2019:   train/JPEGImages/<vid>/*.jpg, train/Annotations/<vid>/*.png
$P convert --format palette --frames "YouTubeVOS/train/JPEGImages/*" --mask_sub JPEGImages:Annotations --source youtubevos --out data
# MOSE:               train/JPEGImages/<vid>/*.jpg, train/Annotations/<vid>/*.png
$P convert --format palette --frames "MOSE/train/JPEGImages/*" --mask_sub JPEGImages:Annotations --source mose --out data
# VIPSeg (720P):      images/<vid>/*.jpg, panomasks/<vid>/*.png
$P convert --format palette --frames "VIPSeg_720P/images/*" --mask_sub images:panomasks --source vipseg --out data
# VSPW (480p):        data/<vid>/origin/*.jpg, data/<vid>/mask/*.png   (0 = others, 255 = ignore)
$P convert --format palette --frames "VSPW_480p/data/*/origin" --mask_sub origin:mask --source vspw --out data
# MVImgNet:           <class>/<object>/images/*.jpg with foreground masks in a parallel tree; binary masks
$P convert --format palette --frames "MVImgNet/*/*/images" --mask_sub MVImgNet:MVImgNet_mask --binary --source mvimgnet --out data
```

**YouTube-VIS-style json (RLE or polygons).**

```bash
# YouTube-VIS 2019:   train.json + train/JPEGImages (file_names are relative to it)
$P convert --format ytvis --json YouTubeVIS/train.json --frames_dir YouTubeVIS/train/JPEGImages --source youtubevis --out data
# UVO v1.0 (dense):   frames extracted with the official UVO script
$P convert --format ytvis --json UVO/VideoDenseSet/UVO_video_train_dense.json --frames_dir UVO/uvo_videos_dense_frames --source uvo --out data
```

**SA-V (SAM2)**: `sav_*.mp4` + `sav_*_manual.json`. Masklets are annotated every 4th frame (`--sav_rate 4`).

```bash
$P convert --format sav --root SA-V/sav_train --source sav --out data
```

**ViViD**: try-on videos + agnostic-mask videos with the same file names.

```bash
$P convert --format maskvideo --videos "ViViD/*/videos/*.mp4" --mask_sub videos:agnostic_mask --source vivid --out data
```

**Unannotated videos / images (Pexels, HDTF, CelebV-HQ).** SAM2 automatic masks on the first frame are propagated through the video with the SAM2 video predictor. At most `--max_objects` non-overlapping objects per clip are kept.

```bash
$P automask --inputs "Pexels/videos/*.mp4" --source pexels --out data
$P automask --inputs "HDTF/*.mp4"          --source hdtf --out data
$P automask --inputs "CelebV-HQ/*.mp4"     --source celebvhq --out data
$P automask --kind images --inputs "Pexels/images/*.jpg" --source pexels_img --out data
# images that already have masks: --mask_sub maps image path -> mask path (any extension)
$P convert --format images --images "MyImages/images/*.jpg" --mask_sub images:masks --source myimages --out data
```

**Trajectories.** CoTracker3 tracks points initialised from X-Pose key-points when available. Otherwise it uses the paper's fallback: a grid on the object in its first and last frame. NMS and top-8-by-motion selection happen per clip at training time (Fig. 3).

```bash
$P track --index data/raw.jsonl --out data/train.jsonl
# optional X-Pose initialisation: run X-Pose separately and save <object_name>.npy with rows (t, x, y)
$P track --index data/raw.jsonl --out data/train.jsonl --keypoints_dir xpose_kpts
```

Objects are kept when they appear in ≥ 16 frames with a median area of 1–60 % of the frame (`--min_frames`, `--min_area`, `--max_area`). Frames are stored with a short side of at most 640 px (`--short_side`). Image samples need no tracking: their trajectories follow analytically from the simulated camera motion.

## 4. Training

Paper setting: 512×512, 16 frames, 8 trajectories, Adam with lr 1e-5, global batch 32, 120K iterations, 16 × A100-80GB. All parameters except the VAE are trained (5.3B). Plain Adam therefore needs the optimizer state sharded with DeepSpeed ZeRO-2 (`configs/accelerate_zero2.yaml` + `configs/ds_zero2.json`: bf16 autocast, fp32 master weights).

```bash
# 2 nodes x 8 GPUs (paper setting, 2 x 16 = 32 per step); run on every node
accelerate launch --config_file configs/accelerate_zero2.yaml \
  --num_machines 2 --num_processes 16 --machine_rank $NODE_RANK \
  --main_process_ip $MASTER_ADDR --main_process_port 29500 \
  train.py configs/train.yaml data=data/train.jsonl output_dir=outputs/videoanydoor

# 1 node x 8 GPUs, same global batch via gradient accumulation
accelerate launch --config_file configs/accelerate_zero2.yaml --num_processes 8 \
  train.py configs/train.yaml data=data/train.jsonl grad_accum=2

# single 80GB GPU: 8-bit AdamW instead of sharding
python train.py configs/train.yaml data=data/train.jsonl optimizer=adamw8bit batch_size=1 grad_accum=32
```

- Every key of `configs/train.yaml` can be overridden as `key=value`. Examples: `num_frames=16`, `loss_lambda=20`, `trainable=[controlnet,pixel_warper,id_extractor]` (freezes the 3D U-Net).
- To fit fewer GPUs, set `"offload_optimizer": {"device": "cpu"}` in `configs/ds_zero2.json`.
- Checkpoints hold the trainable parameters only (`outputs/videoanydoor/stepXXXXXXX.safetensors`, every `save_every` steps). `init_ckpt=<file>` starts a new run from one.

Values the paper does not specify (all configurable): λ = 20 in Eq. (2), trajectory region radius 16 px, box expansion ×U(1.1, 1.3), union box when the box centre moves < 10 % of its size, NMS radius 24 px, condition dropout 0.1 (ID tokens and pixel warper dropped together, for CFG), adaptive-timestep bias 0.5.

## 5. Inference

```bash
python infer.py --ckpt outputs/videoanydoor/step0120000.safetensors \
  --video source.mp4 --ref object.png --cond cond.json --out result.mp4
```

- `object.png`: the reference object. RGBA (alpha = mask), or pass `--ref_mask mask.png`.
- `cond.json`: coordinates in source-video pixels (boxes, trajectories) and reference-image pixels (`ref_points`):

```json
{"boxes": [[100, 120, 260, 300], [300, 140, 460, 320]]}
```

| Key | Format | If omitted |
|---|---|---|
| `boxes` (required) | one `[x0, y0, x1, y1]` per frame, or just a start and an end box (linearly interpolated) | — |
| `ref_points` | `[[x, y], ...]`, K key-points on the reference image | spread over the object automatically |
| `trajectories` | `num_frames × K × [x, y]`, the path of each key-point in the video | key-points move with the boxes |

Defaults: 16 frames from `--start` with `--stride 1`, resized to 512×512, 50 DDIM steps, CFG 10, DDIM-inversion initialisation (`--init noise` starts from noise instead).

## Method → code

| Paper (Sec. 3) | Code |
|---|---|
| 3D U-Net: SDXL in-painting UNet, input `[z_t, mask, z_mask]`, + motion modules | `VideoAnydoor.unet` (`UNetMotionModel.from_unet2d`) |
| ID extractor: DINOv2 on the background-removed, centred reference | `IDExtractor` (trainable DINOv2-g → U-Net cross-attention context + SDXL pooled embedding) |
| Box sequence as coarse motion guidance | the edited-region mask is the loose box sequence |
| Pixel warper: E<sub>c</sub>, E<sub>m</sub>, two cross-attentions, added (key-points inserted in feature space) | `PixelWarper` |
| ControlNet over the fused features, Eq. (1) | `MotionControlNet` (trainable copy of the 3D U-Net encoder + mid block, zero convs) |
| Weighted loss, Eq. (2) | `data.loss_weight_map`, `train.train_step` |
| Trajectory sampling: key-points / grid → NMS → top-N motion (Fig. 3) | `tools/prepare_data.py track`, `data.select_points` |
| Image-video mixed training, adaptive timestep sampling | `VideoAnydoorDataset._image`, `train.sample_timesteps` |
| DDIM inversion, 50-step DDIM, CFG 10 | `pipeline.generate` |

**Key-points are inserted in feature space.** The pixel warper follows Sec. 3.2 with one change. The paper draws the key-points on the reference image (c<sub>ref-key</sub>). Here they are added to the E<sub>c</sub> features of the reference image instead: a learned embedding per trajectory index is Gaussian-splatted at each key-point. Embedding *i* pairs with colour *i* of the trajectory maps.
- content = E<sub>c</sub>(reference at video resolution) + key-point embeddings
- motion = E<sub>m</sub>(c<sub>mot</sub>), the colour-coded trajectory maps of every frame
- f<sub>c</sub> = CrossAttn(content → motion) + CrossAttn(motion → content). It feeds the ControlNet, whose residuals are added to the 3D U-Net through zero convs (Eq. 1).

## Acknowledgements

Built on [diffusers](https://github.com/huggingface/diffusers), [AnimateDiff](https://github.com/guoyww/AnimateDiff), [DINOv2](https://github.com/facebookresearch/dinov2), [SAM2](https://github.com/facebookresearch/sam2) and [CoTracker](https://github.com/facebookresearch/co-tracker).

## &#x2696; License
This repository is released under the Apache-2.0 license as found in the [LICENSE](LICENSE) file.

## &#x1F4DA; Citation
If you find this codebase useful for your research, please use the following entry.
```BibTeX
@misc{tu2025videoanydoorhighfidelityvideoobject,
      title={VideoAnydoor: High-fidelity Video Object Insertion with Precise Motion Control}, 
      author={Yuanpeng Tu and Hao Luo and Xi Chen and Sihui Ji and Xiang Bai and Hengshuang Zhao},
      year={2025},
      journal={arXiv preprint arXiv:2501.01427}, 
}
        

```
