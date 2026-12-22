# Table 3

**Source:** revised manuscript, PDF page 51 (manuscript page 12)

**Caption:** Effect of state-reset period and available history with fixed B0 weights. Panel A scores every frame. All tile states are cleared at the start of each non-overlapping five-frame block or, for continuous propagation, only at the start of each video. Panel B scores only the last frame of each input clip, with the state cleared before processing the first frame of the clip. Clip lengths include the target frame, which uses the history-read branch in all B conditions. The full-history condition uses the continuous predictions from A at the same 90 target frames, with 22–154 preceding frames per target (median 59). Scores are averaged within videos and then across 30 equally weighted videos. These values were obtained with a different evaluation protocol from the PSNR and SSIM values in Tables 1 and 2 and are not directly comparable with them.

| Panel | Condition | Preceding frames | PSNR (dB) ↑ | SSIM ↑ |
|---|---|---|---|---|
| A | Reset every five-frame block | 0–4 within block | 26.6326 | 0.939487 |
| A | Continuous propagation | Varies by frame | 26.7894 | 0.940543 |
| B | 2 frames | 1 | 26.8185 | 0.941246 |
| B | 5 frames | 4 | 26.6781 | 0.940091 |
| B | 20 frames | 19 | 26.7784 | 0.940648 |
| B | Video start through target | All available | 26.7873 | 0.940412 |
