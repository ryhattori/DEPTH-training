# DEPTH-training

Training code, synthetic-section and synthetic-slide generators, and training configurations for the networks
shipped with [DEPTH](https://github.com/ryhattori/DEPTH) (Damage-robust Estimation of Placement in
Three-dimensional Histology).

This repository is for people who want to retrain or extend DEPTH. To register brain sections you only need DEPTH
itself.

## What DEPTH ships, and where each part is trained here

DEPTH comes with two network files, in its package (`depth_registration/weights/model-v0.5.0`).

- `stage_a.onnx`, the section network (DEPTH-section). It is the coordinate network with a side head and a mask head.
- `slide_seg.onnx`, the slide network (DEPTH-slide).

| Network | Run | Code folder | Record of the run |
|---|---|---|---|
| Coordinate network | `curve_d3t_rim`, average of five checkpoints | `code/section_network` | `runs/curve_d3t_rim` |
| Side head | `rim_sideaux`, step 10,000 | `code/side_head` | `runs/rim_sideaux` |
| Mask head | `tissue_head_c16d2` | `code/mask_head` | `runs/tissue_head_c16d2` |
| Slide network | `slide_v8`, final checkpoint | `code/slide_network` | `runs/slide_v8` |

The Allen sections and the atlas that the section network trains on are prepared with `code/allen_prep`
(`runs/data_prep` holds the logs).

## Layout

Each folder under `code/` is the training code as it stood when that network was trained. The networks were trained
over several weeks while the code kept changing, so the folders are snapshots of one code base at five points in
time and they overlap. Each folder is self-contained: run its commands with that folder as the working directory.

| Folder | Holds |
|---|---|
| `code/allen_prep` | `secreg/` and `tools/fetch_atlas.py`, `fetch_allen.py`, `prep_allen.py` |
| `code/section_network` | `secreg/` (the synthetic-section generator is `secreg/synth.py`), `tools/make_synth_cache.py`, `train_stage_a.py`, `average_ckpts.py`, `convert_dinov3.py`, `export_onnx.py` |
| `code/side_head` | `secreg/`, `tools/train_stage_a.py` (with `--side-only`), `tools/export_package.py` |
| `code/mask_head` | `tools/train_tissue_head.py`, `secreg/model.py`, `secreg/samples.py`, and `package/secreg_infer/place.py`, which makes the canvases the head trains on |
| `code/slide_network` | `secreg/` (the synthetic-slide generator is `secreg/slides.py`, on `secreg/synth.py` preset v8; the network and loss are `secreg/slide_model.py`), `tools/make_slide_cache.py`, `train_slide_seg.py`, `real_slide_targets.py`, `export_slide_onnx.py` |

The `secreg/` folders are whole copies, so they also hold modules that the shipped networks do not use.

`runs/` holds what each run recorded: its arguments (`args.json`), its loss and validation history and its console
log. Paths in these files were shortened to `<root>`; nothing else in them was changed.

## Commands

Paths are relative to a run root of your choice (`<root>` in the recorded files).

**1. Atlas and Allen sections** (`code/allen_prep`)

    python tools/fetch_atlas.py --out data/atlas
    python tools/fetch_allen.py --out data/allen --ish 200 --conn 60
    python tools/prep_allen.py --allen data/allen --out data/allen_canvas_v1 --workers <n>

- `--ish 200 --conn 60` is inferred from `runs/data_prep/fetch_allen.log` (260 data sets). The command line itself
  was not recorded.
- The result is 21,225 images. Specimens are split 80 / 10 / 10 into training, validation and test by a hash of the
  specimen (`tools/fetch_allen.py`). The external test brain listed in `secreg/heldout.py` is never downloaded.

**2. Synthetic sections, preset v2** (`code/section_network`; 42,000 training and 1,000 validation sections)

    python tools/make_synth_cache.py --atlas data/atlas --out data/synth_v2 --split train --start 0 --count 42000 --preset v2
    python tools/make_synth_cache.py --atlas data/atlas --out data/synth_v2 --split val --start 0 --count 1000 --preset v2

**3. DINOv3 starting weights**

Download the DINOv3 ConvNeXt-Tiny weights from their provider, under the DINOv3 License, then convert them.

    python tools/convert_dinov3.py <dinov3-convnext-tiny model.safetensors> weights/dinov3_convnext_tiny_timm.pth

**4. Coordinate network** (`code/section_network`; arguments as in `runs/curve_d3t_rim/args.json`)

    python tools/train_stage_a.py --backbone convnext_tiny --synth data/synth_v2 --allen data/allen_canvas_v1 \
        --backbone-weights weights/dinov3_convnext_tiny_timm.pth --out runs/curve_d3t_rim --steps 60000 --bs 24 \
        --lr 3e-4 --warmup 1000 --p-allen 0.25 --eval-every 5000 --keep-every --seed 0 --real-aug --atlas data/atlas \
        --real-aug-p 0.7 --real-aug-frontal --real-aug-bulb --real-aug-lab 0.4 --real-aug-lab-kinds rim \
        --allen-bulb-p 0.15 --allen-front-p 0.3 --clean-allen 0.25
    python tools/average_ckpts.py --ckpt runs/curve_d3t_rim/step_20000.pt runs/curve_d3t_rim/step_30000.pt \
        runs/curve_d3t_rim/step_40000.pt runs/curve_d3t_rim/step_50000.pt runs/curve_d3t_rim/step_60000.pt \
        --out runs/curve_d3t_rim/swa.pt

**5. Side head** (`code/side_head`; arguments as in `runs/rim_sideaux/args.json`; the coordinate network is frozen)

    python tools/train_stage_a.py --backbone convnext_tiny --synth data/synth_v2 --allen data/allen_canvas_v1 \
        --init runs/curve_d3t_rim/swa.pt --side-only --side-weight 0.5 --out runs/rim_sideaux --steps 10000 --bs 24 \
        --lr 1e-3 --warmup 300 --p-allen 0.25 --eval-every 2500 --keep-every --seed 0 --real-aug --atlas data/atlas \
        --real-aug-p 0.8 --real-aug-frontal --real-aug-bulb --real-aug-lab 0.4 --real-aug-lab-kinds rim \
        --allen-bulb-p 0.2 --allen-front-p 0.45 --clean-allen 0.25

The shipped checkpoint is `runs/rim_sideaux/step_10000.pt`.

**6. Mask head** (`code/mask_head`; the coordinate network is frozen)

    python tools/train_tissue_head.py --ckpt runs/curve_d3t_rim/swa.pt --folder <series of section images> \
        --annot <corrected outlines> --out runs/tissue_head_c16d2 --ch 16 --down 2

- This run wrote no `args.json`. `--ch 16 --down 2` and the base checkpoint are read from its checkpoint, and the
  other settings are the code's defaults (3,000 steps, `--um-per-px 1.689`).
- It was trained on 56 hand-corrected tissue outlines of a series of sections of one mouse brain.

**7. Slide network** (`code/slide_network`; the launch script is `runs/slide_v8/launch_v8.ps1`)

    python tools/make_slide_cache.py --preset v8 --size 960 --atlas data/atlas --out data/slide_series_v8 --start 900000 --count 40
    python tools/make_slide_cache.py --preset v8 --size 960 --atlas data/atlas --out data/slide_series_v8 --start 0 --count 1600
    python tools/train_slide_seg.py --cache data/slide_series_v8 --out runs/slide_v8 --steps 50000 --batch 8 --crop 768 \
        --workers 16 --val-every 2000 --n-val 40 --real data/real_slides --p-real 0.3 --p-touch 0.25 --p-pack-up 0.25

- `data/real_slides` is made by `tools/real_slide_targets.py` from 12 whole slides of mouse brain sections, grouped into
  sections by hand: 8 trained on and 4 held out.
- The shipped checkpoint is `runs/slide_v8/final.pt`.

**8. Export**

- The section network is exported with `tools/export_package.py` (in `code/side_head`), which merges the side and
  mask heads and quantizes matrix products to int8.
- The slide network is exported with `tools/export_slide_onnx.py` (in `code/slide_network`).

## Environment

No environment file was written at training time. The training environment as it stands today is Python 3.11,
PyTorch 2.11 (CUDA 12.8), timm 1.0.30, NumPy 2.4 and SciPy 1.17; see `requirements.txt`. Whether these were the
exact versions at training time was not recorded. Training the coordinate network took 2.5 h on one NVIDIA RTX 4090.

## What is not here

- **Data.** The Allen images and atlas volumes are downloaded by the scripts from the Allen Institute, under its
  terms. The training caches are made by the scripts. The mouse brain sections, their corrected outlines and the
  hand-grouped slides used in steps 6 and 7 are not in this repository.
- **Weights.** No checkpoint or ONNX file is included. The shipped networks come with DEPTH, in its package, and the
  DINOv3 starting weights come from their provider under the DINOv3 License.
- **Evaluation, ablation and figure code.** These will be released with the manuscript.

## Licence

GPL-3.0, as DEPTH. See `LICENSE`.
