# Model weights

Model weights are not tracked in git because each checkpoint is about 230 MB.

## Download

Baidu Netdisk:

- Link: https://pan.baidu.com/s/1tGL5_o6g5qaLHrGw1e1ZSA?pwd=yswr
- Extraction code: `yswr`

The shared folder contains two full-model checkpoints:

| File | Dataset | SHA256 |
|---|---|---|
| `desnow_rvsd.pth` | RVSD | `edce0234aac2b264d5df5831d7f7822f2aa2ac2a4b5ccdb1c337b7ee3499ee38` |
| `desnow_synsvd.pth` | SynSVD | `562431eba1d9dde0886a7b725009da5c23b26d2054115b8615dda545b3b1ec4f` |

Place the downloaded files in this directory:

```
weights/
├── desnow_rvsd.pth
└── desnow_synsvd.pth
```

Verify the files with:

```bash
sha256sum weights/desnow_rvsd.pth weights/desnow_synsvd.pth
```

## Usage

For RVSD evaluation, pass `--weights weights/desnow_rvsd.pth`. For SynSVD
evaluation, pass `--weights weights/desnow_synsvd.pth`; see `README.md` and
`datasets/README.md` for complete commands.

`basicsr/inference.py` and `basicsr/inference_no_ground_truth.py` use
`weights/desnow_rvsd.pth` by default with `options/inference.yml`. Edit
`model_path` in the script to use the SynSVD checkpoint instead.

Ablation weights are not included. Train with the configs in `options/ablations/`
to reproduce them.
