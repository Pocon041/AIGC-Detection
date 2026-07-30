# Frozen Phase B numerical audit

Frozen before inspecting FP32 results.

The primary Phase B run used FP16. Its smallest relative perturbation,
\(10^{-3}\,\mathrm{RMS}(h_j)\), can approach FP16 quantization resolution.
Therefore the entire frozen Phase B protocol is repeated once in FP32 with no
changes to images, stages, probes, epsilon values, candidate grid, stability
threshold, or mapping gate.

The audit is confirmatory:

1. a primary mapped stage is numerically reproduced only if FP32 retains at
   least one architecture-bank candidate at the same stage;
2. an FP16-only candidate is not used to authorize Phase C;
3. FP32 may reject but may not introduce a post-hoc target for Phase C;
4. the final eligible targets are intersections of the FP16 and FP32
   architecture overlaps, stage by stage.

Command:

```powershell
conda run -n EIT python run_stage_mapping.py `
  --dtype float32 --batch-size 4 `
  --output outputs/stage_mapping_fp32_audit
```
