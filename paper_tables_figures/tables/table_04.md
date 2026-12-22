# Table 4

**Source:** revised manuscript, PDF page 51 (manuscript page 12)

**Caption:** State-reset period during inference, reproduced as originally submitted. All settings use the same model weights and inference configuration, changing only the reset period of temporal states. These scores were not recomputed under the revised protocol. The retained outputs for the five-frame-reset and continuous rows are the same file, so the 0.0024 dB PSNR difference between them cannot be verified; LPIPS and Flicker coincide for the two rows, whereas PSNR, SSIM, and tLPIPS differ slightly. The table is included as a record of the original submission, and no conclusion about the effect of the reset period is drawn from it. That effect is evaluated with the fixed-weight rerun in Table 3.

| State reset period | PSNR↑ | SSIM↑ | LPIPS↓ | tLPIPS↓ | Flicker↓ |
|---|---|---|---|---|---|
| H = 1 | 26.5012 | 0.9373 | 0.0638 | 0.1240 | 0.0336 |
| H = 5 | 26.9896 | 0.9410 | 0.0571 | 0.1183 | 0.0329 |
| H = 10 | 26.8876 | 0.9407 | 0.0579 | 0.1294 | 0.0332 |
| H = 20 | 26.9290 | 0.9410 | 0.0574 | 0.1288 | 0.0330 |
| H = 50 | 26.9622 | 0.9412 | 0.0570 | 0.1283 | 0.0329 |
| Continuous | 26.9920 | 0.9411 | 0.0571 | 0.1193 | 0.0329 |
