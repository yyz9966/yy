# Paper tables and figures

Extracted from `ESWA-D-26-38501_R1-3.pdf`, revised manuscript section
(PDF pages 40–56; manuscript pages 1–17). Captions were checked against the
latest (R2) revised manuscript.

- Tables: Markdown for reading and CSV for machine use.
- Figures: 300 dpi PNG crops from the revised manuscript pages.
- Captions are preserved from the R2 revised manuscript.

## Tables

| Table | Title / caption | PDF page | Manuscript page | Files |
|---|---|---:|---:|---|
| Table 1 | RVSD and SynSVD benchmark values from the original submission. Some of the reported baseline values were obtained with overlapping 256 × 256 patches; protocols for the remaining historical baselines are unverified. B0 denotes our evaluation on both datasets. Best value in each column is shown in bold; the values are not directly comparable across protocols. | 49 | 10 | [table_01.md](tables/table_01.md), [table_01.csv](tables/table_01.csv) |
| Table 2 | Original-submission results for the four memory configurations on all 3,558 RVSD test frames. Predictions use the same tiled inference settings. The configurations use separately trained weights, and the training settings differ across configurations. Complete scoring records for the original values have not been verified. | 49 | 10 | [table_02.md](tables/table_02.md), [table_02.csv](tables/table_02.csv) |
| Table 3 | Effect of state-reset period and available history with fixed B0 weights. Panel A scores every frame. All tile states are cleared at the start of each non-overlapping five-frame block or, for continuous propagation, only at the start of each video. Panel B scores only the last frame of each input clip, with the state cleared before processing the first frame of the clip. Clip lengths include the target frame, which uses the history-read branch in all B conditions. The full-history condition uses the continuous predictions from A at the same 90 target frames, with 22–154 preceding frames per target (median 59). Scores are averaged within videos and then across 30 equally weighted videos. These values were obtained with a different evaluation protocol from the PSNR and SSIM values in Tables 1 and 2 and are not directly comparable with them. | 51 | 12 | [table_03.md](tables/table_03.md), [table_03.csv](tables/table_03.csv) |
| Table 4 | State-reset period during inference, reproduced as originally submitted. All settings use the same model weights and inference configuration, changing only the reset period of temporal states. These scores were not recomputed under the revised protocol. The retained outputs for the five-frame-reset and continuous rows are the same file, so the 0.0024 dB PSNR difference between them cannot be verified; LPIPS and Flicker coincide for the two rows, whereas PSNR, SSIM, and tLPIPS differ slightly. The table is included as a record of the original submission, and no conclusion about the effect of the reset period is drawn from it. That effect is evaluated with the fixed-weight rerun in Table 3. | 51 | 12 | [table_04.md](tables/table_04.md), [table_04.csv](tables/table_04.csv) |
| Table 5 | Efficiency on RVSD sequence 00004. Time and FPS refer to full-resolution input. Multi-output methods report amortized time per output. S2VD uses offline chunks with future-frame context. Peak GPU memory includes model weights and excludes the CPU-resident tile caches. The single-tile convolution and matrix-product FLOP counts in the text apply to B0 and TURTLE. | 53 | 14 | [table_05.md](tables/table_05.md), [table_05.csv](tables/table_05.csv) |

## Figures

| Figure | Caption | PDF page | Manuscript page | File |
|---|---|---:|---:|---|
| Figure 1 | The proposed hierarchical heterogeneous memory architecture places ChannelTTT in the first and last blocks of the latent stage, and SoftAlignTTT in the terminal blocks of the three decoding stages. The encoder, intermediate latent blocks, and refinement module contain no temporal memory modules. | 43 | 4 | [figure_01.png](figures/figure_01.png) |
| Figure 2 | Read and write operations of (a) ChannelTTT and (b) SoftAlignTTT for a frame with an incoming state. In each module, the readout from the previous state is used for output fusion and to compute the residual for the state update. ChannelTTT indexes its slots by channel, and SoftAlignTTT indexes its slots by pooled spatial position. The modules maintain independent states within each tile and read their previous states before writing the updated states. | 45 | 6 | [figure_02.png](figures/figure_02.png) |
| Figure 3 | Qualitative comparison on the RVSD test set. (a) Snowy road; (b) pedestrian street; (c) dense buildings. The columns show, from left to right, the snow-degraded input, BasicVSR++, TURTLE, ViWS-Net, MambaTM, ViStripformer, our method (Ours), and the ground truth (GT). In each row, the upper image displays the full view, and the lower image shows a magnified view of the region indicated by the red box; all methods are presented under the same cropping area and magnification. | 47 | 8 | [figure_03.png](figures/figure_03.png) |
| Figure 4 | Qualitative comparison on the SynSVD test set. (a) Moving vehicles; (b) building details; (c) dense snowfall. The columns show, from left to right, the snow-degraded input, BasicVSR++, GShiftNet, RainMamba, S2VD, DeLiVR, our method (Ours), and the ground truth (GT). In each row, the upper image displays the full view, and the lower image shows a magnified view of the region indicated by the red box; all methods are presented under the same cropping area and magnification. | 48 | 9 | [figure_04.png](figures/figure_04.png) |
| Figure 5 | Qualitative comparison of different memory configurations in Table 2. From left to right, the columns show snowy input, B1 with both memory modules removed, B2 with only SoftAlignTTT, B3 with only ChannelTTT, full model B0, and ground truth; the red-box regions are uniformly enlarged below. | 49 | 10 | [figure_05.png](figures/figure_05.png) |
| Figure 6 | Selected RVSD failure cases at frame index 31. Matched crops show wheel-edge softening in video 00006, residual facade texture errors in video 00018, and positive regional luminance bias in video 00023. | 52 | 13 | [figure_06.png](figures/figure_06.png) |

## Notes

- Reviewer-response supplementary items (`Table R1.x`, `Table R2.x`, `Figure R1.x`, `Figure R2.x`) are outside this folder.
- Table values are those of the R1-3 extract (unchanged in R2); captions follow the R2 revised manuscript text; figure images are page crops at 300 dpi.
