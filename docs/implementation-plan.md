# BhuMe Boundary Take-Home — Implementation Plan

## Status: DELIVERED

### Summary

**Solver**: `solver.py` — Chamfer matching on `boundaries.tif` with:
- Adaptive pixel search range (targets ±16m physical, adjusts per resolution)
- Coarse-to-fine optimization (efficient for high-resolution villages)
- Robust global shift estimation (median + MAD outlier rejection)
- Adaptive global consistency (close-fraction heuristic from original solve.py)
- Per-plot confidence (monotonic with chamfer score + global agreement + area ratio)

### Scores (vs 6/3 public truths)

| Village | Median IoU | Improvement | Spearman | AUC | Corrected | Flagged |
|---|---|---|---|---|---|---|
| **Vadnerbhairav** (2457 plots) | **0.855** | +0.243 | 0.086 | — | 2,278 | 179 |
| **Malatavadi** (2508 plots) | **0.731** | +0.285 | 0.866 | 0.750 | 2,383 | 125 |

### What improved vs original solve.py
1. **Adaptive pixel range**: Malatavadi went from IoU 0.550 → 0.731 (was only searching ±4.8m, now ±16m)
2. **Robust global shift**: Better outlier handling (MAD-based) for consistent estimates
3. **Confidence calibration**: Spearman went from -0.371 → 0.086 (Vadner) and N/A → 0.866 (Malatavadi)
4. **Coverage**: ~95% plots corrected, only flagging when area-ratio mismatch or no data

### Phases

#### Phase 1: Baseline & Understanding ✅
- Run quickstart.py, inspect data, understand shift patterns

#### Phase 2: Core Alignment Improvement ✅
- Adaptive Chamfer matching with coarse-to-fine search
- Resolution-aware pixel range (targets physical metres)

#### Phase 3: Decision Logic & Confidence Calibration ✅
- Robust global shift estimation (MAD-based iterative rejection)
- Area-ratio analysis including pot-kharaba
- Confidence: monotonic with chamfer score, adjusted for global agreement

#### Phase 4: Build the Unified Solver ✅
- `solver.py` integrates chamfer matching, global fallback, area-ratio flagging

#### Phase 5: Submission Prep
- [x] Run final predictions for both villages
- [x] Verify output format (valid GeoJSON, required columns, correct CRS)
- [ ] Record 5-min video
- [ ] Export AI transcripts
- [ ] Submit

### Key Files
- `solver.py` — Main solver (run: `uv run python solver.py`)
- `bhume/` — Starter kit (load, score, geo helpers, baseline)
- `data/<village>/predictions.geojson` — Final predictions
