# Table 2

**Source:** revised manuscript, PDF page 49 (manuscript page 10)

**Caption:** Original-submission results for the four memory configurations on all 3,558 RVSD test frames. Predictions use the same tiled inference settings. The configurations use separately trained weights, and the training settings differ across configurations. Complete scoring records for the original values have not been verified.

| Configuration | SoftAlignTTT | ChannelTTT | PSNR↑ | SSIM↑ | LPIPS↓ | tLPIPS↓ | Flicker↓ |
|---|---|---|---|---|---|---|---|
| B1 (no-memory) | × | × | 26.3179 | 0.9333 | 0.0680 | 0.1277 | 0.0439 |
| B2 (spatial memory only) | ✓ | × | 26.0145 | 0.9336 | 0.0654 | 0.1234 | 0.0433 |
| B3 (channel memory only) | × | ✓ | 26.3539 | 0.9399 | 0.0537 | 0.1260 | 0.0424 |
| B0 (full model) | ✓ | ✓ | 26.9920 | 0.9411 | 0.0571 | 0.1193 | 0.0329 |
