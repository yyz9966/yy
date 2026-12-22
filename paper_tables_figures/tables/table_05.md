# Table 5

**Source:** revised manuscript, PDF page 53 (manuscript page 14)

**Caption:** Efficiency on RVSD sequence 00004. Time and FPS refer to full-resolution input. Multi-output methods report amortized time per output. S2VD uses offline chunks with future-frame context. Peak GPU memory includes model weights and excludes the CPU-resident tile caches. The single-tile convolution and matrix-product FLOP counts in the text apply to B0 and TURTLE.

| Method | Params (M) | ms/output frame | FPS | Peak GPU (GiB) |
|---|---|---|---|---|
| B0 (ours) | 58.143 | 2466.15 | 0.405 | 1.217 |
| TURTLE | 58.621 | 4331.32 | 0.231 | 2.885 |
| ViWS-Net | 57.821 | 893.08 | 1.120 | 1.175 |
| S2VD | 0.525 | 61.67 | 16.215 | 10.317 |
| BasicVSR++ | 9.760 | 236.61 | 4.226 | 1.960 |
| RVRT | 13.573 | 1263.75 | 0.791 | 0.683 |
| MambaTM | 7.239 | 171.88 | 5.818 | 0.789 |
| ViStripformer | 8.774 | 231.56 | 4.319 | 12.054 |
