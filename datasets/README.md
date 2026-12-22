# Dataset preparation

This repository uses the two datasets reported in the manuscript:

| Dataset | Source | Availability | Split |
|---|---|---|---|
| RVSD | Chen et al. (2023) | Public benchmark | 80 train / 30 test clips; 3,558 test frames |
| SynSVD | Assembled from SnowScape (Xue et al., 2024) and SRSVD (Xue et al., 2025) synthetic-snowfall subsets | Not separately redistributed; assemble from the original source datasets | Scene-disjoint 42 train / 14 test clips; 56 clips at 640×480 |

The full datasets are not redistributed inside Git. A small subset of test
frames is included under `examples/` for quick smoke testing only. RVSD is
publicly available; SynSVD is not released as a standalone dataset and must be
assembled from the original SnowScape and SRSVD sources as described below.

## RVSD

- Official project page: https://haoyuchen.com/VideoDesnowing
- Citation: Chen et al., "Snow Removal in Video: A New Dataset and a Novel
  Method", ICCV 2023.
- The original release uses `snow/` for degraded frames and `clean/` for
  reference frames. The training data loader and `tools/evaluate.py` also
  accept `blur/` and `gt/`.

Expected layout:

```text
datasets/RVSD/
├── train/
│   ├── snow/<video_id>/*.jpg      # or blur/<video_id>/*.jpg
│   └── clean/<video_id>/*.jpg     # or gt/<video_id>/*.jpg
└── test/
    ├── snow/<video_id>/*.jpg      # or blur/<video_id>/*.jpg
    └── clean/<video_id>/*.jpg     # or gt/<video_id>/*.jpg
```

The released split lists are in `splits/rvsd_train.txt` (80 clips) and
`splits/rvsd_test.txt` (30 clips).

Training configs under `options/ablations/` expect `dir_data` to point to
`./datasets/RVSD/train` and the validation split to `./datasets/RVSD/test`.
The training loader auto-detects `snow/` + `clean/` or `blur/` + `gt/` under
those paths. `tools/evaluate.py` accepts the same layouts through
`--data-root`.

## SynSVD

SynSVD is the assembled dataset described in Section 4.1 of the manuscript. It
is not publicly released as a standalone dataset in this repository, and no
separate SynSVD download link or archive checksum is provided. Instead, SynSVD
is constructed by combining the synthetic snowfall subsets of two source
datasets:

- SnowScape (Xue et al., 2024, RVDNet)
- SRSVD (Xue et al., 2025, MSVDNet); the real-snow subset of SRSVD is excluded.

Obtain the source datasets from their respective publications/authors and
assemble the 56 clips into the layout below:

- 56 clips, each 640×480, stored as JPEG frames.
- 42 training clips and 14 test clips in a scene-disjoint split.
- The input folder uses the `_Snow` suffix and the matching reference folder
  uses the `_GT` suffix.

The split manifest `splits/synsvd_split.json` records the clip lists, frame
counts, resolution, layout, and source-dataset description. The per-clip
assignment to SnowScape or SRSVD is not encoded in the folder names; obtain the
original clip list or record the assignment separately if per-source analysis
is required.

After assembling SynSVD locally, place or link it as `datasets/SynSVD`:

```text
datasets/SynSVD/
├── train/
│   ├── blur/
│   │   ├── t1_Snow/00000.jpg ... 00179.jpg
│   │   └── ...
│   └── gt/
│       ├── t1_GT/00000.jpg ... 00179.jpg
│       └── ...
└── test/
    ├── blur/
    │   ├── t1_Snow/00000.jpg ...
    │   └── ...
    └── gt/
        ├── t1_GT/00000.jpg ...
        └── ...
```

The matching and training behavior are:

- `tools/evaluate.py` and the training data loader match `<clip>_Snow` folders
  to `<clip>_GT` folders by clip name.
- For training on SynSVD, set `dir_data: ['./datasets/SynSVD/train']` and
  `datasets.val.dir_data: ['./datasets/SynSVD/test']` in a training config.

Examples:

```bash
# Link a locally assembled SynSVD directory into the repository layout
ln -s /path/to/SynSVD datasets/SynSVD

# Smoke test on one SynSVD clip
python tools/evaluate.py \
    --config options/inference.yml \
    --weights weights/desnow_synsvd.pth \
    --data-root datasets/SynSVD/test \
    --video t1 --max-frames 3 \
    --output-dir outputs/eval/synsvd_smoke

# Full SynSVD test split
python tools/evaluate.py \
    --config options/inference.yml \
    --weights weights/desnow_synsvd.pth \
    --data-root datasets/SynSVD/test \
    --output-dir outputs/eval/synsvd
```

The split manifest is `splits/synsvd_split.json`. It records the clip lists,
frame counts, resolution, layout, and source-dataset description.

### Manifest contents

The split manifest records the following counts from the authors' assembled
copy:

- Train: 42 clips × 180 frames = 7,560 frames.
- Test: 12 clips × 180 frames + `t13` and `t14` × 60 frames = 2,280 frames.
- Total: 56 clips, 9,840 frames; the local assembled copy is about 3.1 GB.

The manuscript describes 180 frames per clip. In the current manifest,
`test/blur/t13_Snow` and `test/blur/t14_Snow` (and their `_GT` counterparts)
contain 60 frames each. Update `splits/synsvd_split.json` if those clips are
regenerated to 180 frames.

The source-dataset assignment for each individual clip (SnowScape vs SRSVD) is
not encoded in the folder names. Obtain the original clip list or record the
assignment in the manifest if per-source analysis is required.

## Verification

The example checks below verify the repository split manifests:

```bash
# RVSD: 80 train clips and 30 test clips
wc -l splits/rvsd_train.txt splits/rvsd_test.txt

# SynSVD: 42 train clips and 14 test clips
python - <<'PY'
import json
m = json.load(open('splits/synsvd_split.json'))
print(m['train']['clip_count'], m['train']['frame_count'])
print(m['test']['clip_count'], m['test']['frame_count'])
PY
```
