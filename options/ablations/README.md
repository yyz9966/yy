# Ablation configurations

All configurations share the same backbone (`dim=64`, 2/6/10 encoder blocks,
11 middle blocks, 10/6/2 decoder blocks) and differ only in the TTT modules in
the decoder and latent stages:

| Config | SoftAlignTTT | ChannelTTT |
|---|---:|---:|
| `full_train.yml` | 3 | 2 |
| `no_ttt_train.yml` | 0 | 0 |
| `softalign_only_train.yml` | 3 | 0 |
| `channelttt_only_train.yml` | 0 | 2 |

- `*_train.yml` files are the 250k-iteration training configs.
- `no_ttt_inference.yml` is the inference config for the no-TTT variant.
- `smoke_*.yml` files are 1000-iteration smoke-test configs for checking that
  training runs end to end; they are not meant for final results.
- `dir_data` defaults to `./datasets/RVSD/train` and `./datasets/RVSD/test`.
  Update those paths and `num_gpu` in the YAML files to match your local
  environment. For single-GPU training of the full or no-TTT config, set
  `num_gpu: 1`; `channelttt_only_train.yml` and
  `softalign_only_train.yml` already use `num_gpu: 1` with
  `accumulation_steps: 2`.
- The data loader accepts either `snow/` + `clean/` (RVSD) or `blur/` + `gt/`
  (SynSVD and alternative RVSD copies). For SynSVD, set `dir_data` to
  `./datasets/SynSVD/train` and `datasets.val.dir_data` to
  `./datasets/SynSVD/test`.
