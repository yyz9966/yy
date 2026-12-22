# Causal Video Desnowing Driven by Hierarchical Heterogeneous Memory

## Copyright and License

Copyright © 2026 Yanyun Zhou, Zhenhong Jia, Wu Le, Fei Shi, and Sensen Song.

This repository is the official implementation of the manuscript entitled
“Causal Video Desnowing Driven by Hierarchical Heterogeneous Memory”, which is
currently under peer review.

The original code developed by the rights holders is publicly available for
peer review and non-commercial reproduction and verification of the reported
experimental results. Permission is granted to download, run, and privately
modify the original code for these purposes.

Commercial deployment, redistribution, sublicensing, and reuse in unrelated
projects require prior written permission from the rights holders, except where
otherwise permitted by applicable law or the GitHub Terms of Service.

Users reporting results obtained with this implementation should acknowledge
the original work and cite the corresponding paper when available.

Third-party components remain subject to their respective licenses. Portions
adapted from a third-party codebase remain subject to the MIT License in
`LICENSE-THIRD-PARTY.txt`, and the BasicSR-derived framework remains subject to
the Apache License 2.0 in `LICENSE-APACHE.txt`.

All other rights are reserved.

---

Model code for a causal video desnowing network. The model replaces selected
attention layers with test-time-training (TTT) modules that maintain recurrent
state across frames:

- `ChannelTTTRouter` implements ChannelTTT (channel slots in the latent stage).
- `SoftAlignTTT` implements SoftAlignTTT (pooled spatial slots in the three
  decoder stages).
- `_ttt_write_ch` implements the shared state-update rule.

All model code is in `basicsr/models/archs/desnow_arch.py`.

## Environment

Tested with Python 3.9 and PyTorch 2.5.1 (CUDA 12.1). GPU inference and
training are recommended.

```
pip install -r requirements.txt
```

Run all commands from the repository root. Optionally install the package in
editable mode:

```
pip install -e .
```

## Datasets

The paper uses two datasets: RVSD and SynSVD. Dataset sources and availability,
split manifests, expected directory layouts and verification commands are
documented in [datasets/README.md](datasets/README.md).

For quick smoke tests without downloading the complete datasets, 10
input/reference frame pairs from each dataset are included under `examples/`.
See [examples/README.md](examples/README.md) for the sample layout and commands.

### RVSD

RVSD is a public benchmark available from
https://haoyuchen.com/VideoDesnowing (Chen et al., ICCV 2023). It contains 80
training clips and 30 test clips; the test split has 3,558 frames. Place it as:

```
datasets/RVSD/
├── train/
│   ├── snow/<video_id>/*.jpg      # or blur/<video_id>/*.jpg
│   └── clean/<video_id>/*.jpg     # or gt/<video_id>/*.jpg
└── test/
    ├── snow/<video_id>/*.jpg      # or blur/<video_id>/*.jpg
    └── clean/<video_id>/*.jpg     # or gt/<video_id>/*.jpg
```

The split lists are `splits/rvsd_train.txt` and `splits/rvsd_test.txt`.
Training configs under `options/ablations/` expect
`datasets/RVSD/train` and `datasets/RVSD/test`.

### SynSVD

SynSVD is not released as a standalone dataset. It is assembled from the
synthetic snowfall subsets of SnowScape (Xue et al., 2024) and SRSVD (Xue et
al., 2025); the real-snow subset of SRSVD is excluded. It contains 56 clips at
640×480 with a scene-disjoint split of 42 training clips and 14 test clips.
To reproduce the SynSVD experiments, obtain the source datasets from the
original publications/authors and assemble them following the paper. Place or
link the locally assembled directory as `datasets/SynSVD`:

```
datasets/SynSVD/
├── train/
│   ├── blur/<clip>_Snow/*.jpg
│   └── gt/<clip>_GT/*.jpg
└── test/
    ├── blur/<clip>_Snow/*.jpg
    └── gt/<clip>_GT/*.jpg
```

The split manifest is `splits/synsvd_split.json`. `tools/evaluate.py` matches
`<clip>_Snow` input folders with `<clip>_GT` reference folders automatically.
See [datasets/README.md](datasets/README.md) for source details, manifest
counts, and example commands.

## Training

Training configs are under `options/ablations/`. For example, to train the full
model:

```
python basicsr/train.py -opt options/ablations/full_train.yml
```

For multi-GPU distributed training:

```
torchrun --nproc_per_node=2 basicsr/train.py \
    -opt options/ablations/full_train.yml --launcher pytorch
```

Update `dir_data`, `datasets.val.dir_data`, `num_gpu` and `dist_params.port` in
the YAML to match your local environment. For single-GPU training of the full
or no-TTT config, set `num_gpu: 1`; the `channelttt_only_train.yml` and
`softalign_only_train.yml` configs already use `num_gpu: 1` with
`accumulation_steps: 2`. To train on SynSVD, set
`dir_data: ['./datasets/SynSVD/train']` and
`datasets.val.dir_data: ['./datasets/SynSVD/test']`.
Checkpoints, logs and TensorBoard files are written to `experiments/<name>/`,
`tb_logger/` and `experiments/<name>/training_states/`.

## Evaluation

Download the two released checkpoints from the Baidu Netdisk link in
[weights/README.md](weights/README.md), place them in `weights/`, and run:

```
python tools/evaluate.py \
    --config options/inference.yml \
    --weights weights/desnow_rvsd.pth \
    --data-root ./datasets/RVSD/test \
    --output-dir outputs/eval/full
```

Use `--weights weights/desnow_synsvd.pth --data-root ./datasets/SynSVD/test` for
SynSVD.

`tools/evaluate.py` implements the paper evaluation protocol:

- uint8 RGB predictions converted to continuous BT.601 Y, peak 255, no border crop
- Gaussian SSIM with sigma = 1.5
- 384×384 tiles with 128-pixel overlap and independent tile states reset at the
  start of each video
- video-equal aggregation (mean frame score within each video, then equal
  weight across videos)

It writes `per_frame.csv`, `per_video.csv`, `summary.csv`, and `metadata.json`
under `--output-dir`, and saves uint8 predictions under `images/` by default.
Useful options:

- `--video 00000 --max-frames 3` for a single-video smoke test
- `--reset h5` for the every-five-frame reset protocol
- `--no-save-images` to skip saving prediction PNGs
- `--batch-size 1` for serial tile inference instead of batched tiles
- `--input-dir` and `--gt-dir` to specify custom frame directories
- `--data-root` accepts a directory containing `snow/` + `clean/` or `blur/` + `gt/`

`basicsr/inference.py` remains available for quick inference and logging only;
its printed scores use frame-equal RGB PSNR/SSIM and are not the paper protocol.
`tools/evaluate.py` is the reference script for the paper's reported metrics.

For blind inference without ground truth, organize input videos as
`<INPUT_ROOT>/<video_id>/*.png` and run:

```
INPUT_ROOT=/path/to/videos python basicsr/inference_no_ground_truth.py
```

Predictions are saved under `outputs/blind/desnow/`.

## License and acknowledgements

Original code developed by the rights holders is provided under the limited
academic reproduction terms stated in
[Copyright and License](#copyright-and-license). Third-party components remain
subject to their respective licenses: portions adapted from a third-party
codebase retain the MIT License in `LICENSE-THIRD-PARTY.txt`; the training and
evaluation framework under `basicsr/` is modified from BasicSR
(https://github.com/xinntao/BasicSR, Apache-2.0), with upstream copyright
headers retained and a copy of the Apache License 2.0 in `LICENSE-APACHE.txt`.
