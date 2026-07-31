# SRN-CPL ECG D0 fresh-real manifest protocol v1

Status: **design frozen; one-shot manifest generation not yet run**.

This protocol creates the real-only roles for the formal SRN-CPL conditional
entropy coding-gap D0 experiment. It reads identity columns from exactly two
hash-bound CSV parents. It does not enumerate image roots, decode images, or
read any target-evaluation metadata.

## Historical exclusion

Every candidate is compared with all 720 rows in the historical LPICS real
crosswalk. A candidate is excluded when any of the following holds:

1. case-insensitive normalized Windows paths are equal;
2. content SHA-256 values are equal;
3. 64-bit perceptual-hash Hamming distance is at most 8.

The same normalized-path, SHA-256, and pHash-radius rules are enforced between
all newly selected roles and sources. This makes model fitting, conditional
gating, score fitting, calibration, and both holdouts content-disjoint under the
frozen identity rule.

## Frozen split

The internal sources are ImageNet, COCO train, LSUN, Flickr2K train, and DIV2K
train. Each source is ordered independently by

```text
SHA256(2026073107 | source | normalized_path | content_sha256)
```

and contributes:

| Role | Images per source | Total |
|---|---:|---:|
| `model_train` | 64 | 320 |
| `conditional_gate` | 32 | 160 |
| `score_fit` | 64 | 320 |
| `threshold_calibration` | 64 | 320 |
| `internal_heldout` | 64 | 320 |

All 100 frozen DIV2K-valid rows are retained, in parent order, as
`external_real_heldout`. If even one of those rows violates the historical or
mutual identity rule, generation fails closed rather than replacing it.

The final manifest therefore contains 1,540 real images. No role can be
resampled or resized after observing a target result.

## Required preflight

Generation is valid only if both parent hashes match, all labels are real, all
source-role counts are exact, normalized paths and SHA-256 values are unique,
and both the selected-to-selected and selected-to-historical minimum pHash
distance exceed 8. The audit must also record zero image decodes, zero image
root enumerations, zero non-real metadata reads, and zero target-evaluation
metadata reads.

The machine-readable frozen choices are in
`srn_cpl_ecg_d0_real_manifest_protocol_v1.json`. The one-shot builder is
`prepare_srn_cpl_ecg_d0_manifest.py`. Output hashes remain null until code
review is complete and the formal generation is explicitly run.
