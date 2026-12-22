# Example frames

This directory contains 10 input/reference frame pairs from each dataset for
quick smoke tests without downloading the complete datasets:

- `RVSD/test/`: test video `00000`, frames `0000`-`0009` (RVSD; Chen et al.,
  ICCV 2023)
- `SynSVD/test/`: test clip `t1`, frames `00000`-`00009` (SynSVD, assembled
  from the SnowScape and SRSVD synthetic-snowfall subsets)

The images are copied without modification from the test splits and are for
smoke testing only. Full evaluation requires the complete datasets and the
checkpoints described in `weights/README.md`.

After placing the checkpoints in `weights/`, run from the repository root:

```bash
python tools/evaluate.py \
    --config options/inference.yml \
    --weights weights/desnow_rvsd.pth \
    --data-root examples/RVSD/test \
    --video 00000 \
    --output-dir outputs/eval/sample_rvsd
```

```bash
python tools/evaluate.py \
    --config options/inference.yml \
    --weights weights/desnow_synsvd.pth \
    --data-root examples/SynSVD/test \
    --video t1 \
    --output-dir outputs/eval/sample_synsvd
```
