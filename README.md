# BhuMe Boundary Take-Home — Solution

Corrects offset land-record plot boundaries onto real satellite imagery for two
villages in Maharashtra, India.

## Structure

```
├── src/
│   ├── bhume/               # Starter kit (load, score, geo helpers, baseline)
│   └── solver.py            # Main solver — run this to produce predictions
├── scripts/
│   ├── quickstart.py        # Worked end-to-end example
│   └── analyze_data.py      # Data inspection utilities
├── data/
│   ├── 34855_vadnerbhairav_chandavad_nashik/    # Village 1 (2,457 plots)
│   └── 12429_malatavadi_chandgad_kolhapur/      # Village 2 (2,508 plots)
├── outputs/                 # Generated predictions & logs
├── transcripts/             # AI chat logs (for submission)
├── tests/                   # Tests
├── docs/
│   ├── CONTRACT.md          # Input/output specification
│   ├── implementation-plan.md
│   └── README-starter.md    # Original starter kit README
├── .python-version
├── pyproject.toml
├── uv.lock
└── .gitignore
```

## Quick start

```bash
uv sync                          # install dependencies
uv run python src/solver.py      # run solver for all villages
uv run python scripts/quickstart.py data/34855_vadnerbhairav_chandavad_nashik
```

## Method

**Chamfer matching** on the auto-detected boundary raster (`boundaries.tif`):
1. Rasterize the official plot outline
2. Compute distance transform of boundary edges
3. Exhaustive search over ±16m (adaptive to image resolution) for best alignment
4. Coarse-to-fine optimization for efficiency

Fallbacks: robust global median shift when local match is weak; flagging on
severe area-ratio mismatch.

## Results (vs public example truths)

| Village | Median IoU | Spearman | AUC | Corrected |
|---|---|---|---|---|
| Vadnerbhairav | **0.855** | 0.086 | — | 2,278/2,457 |
| Malatavadi | **0.731** | 0.866 | 0.750 | 2,383/2,508 |
