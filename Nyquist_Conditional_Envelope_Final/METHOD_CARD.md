# Method card

- Method: Freq_MAE conditional innovation + controlled Nyquist response + K16 real envelope
- Fit regime: real-only parameter fitting
- Predictor: frozen ImageNet-real full-map conditional mean/scale network
- Envelope real data: ImageNet, LSUN, COCO; 1024 images per source
- Views: original and factor 2/3/4 Lanczos downsample-restore
- Stable representation: 24 spectral + 101 wavelet + 6 higher moments = 131 dimensions
- Router: source-balanced K16, PCA rank 3
- Score weights: global 0.7, curve increment 0.175, midpoint 0, local expert 0.125
- Fixed threshold: 95th percentile of real-fit scores
- Development caveat: GenImage and Chameleon were inspected during research iteration and are not untouched blind tests

See `README.md` for the complete data flow, formulas, result interpretation, and interview-ready explanation.
