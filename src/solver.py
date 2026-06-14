#!/usr/bin/env python3
"""
BhuMe Boundary Solver v5.

Based on the working Chamfer matching approach from original solve.py.
Key improvements:
  - Corrects most plots (like original) - only flag when area-mismatch or no-data
  - Better global shift estimation (using old approach: close_frac > 0.10)
  - Better confidence calibration (monotonic with s_best + signals)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from shapely.affinity import translate

from bhume import load, score, write_predictions
from bhume.geo import geom_to_imagery_crs


def _utm_for(geom) -> str:
    lon = geom.centroid.x
    return f'EPSG:{32600 + int((lon + 180) // 6) + 1}'


def get_boundaries_patch(src, geom_4326, pad_m: float = 35.0):
    from rasterio.windows import from_bounds
    g = geom_to_imagery_crs(src, geom_4326)
    minx, miny, maxx, maxy = g.bounds
    left = minx - pad_m
    bottom = miny - pad_m
    right = maxx + pad_m
    top = maxy + pad_m
    dl, db, dr, dt = src.bounds
    left = max(left, dl)
    bottom = max(bottom, db)
    right = min(right, dr)
    top = min(top, dt)
    if right <= left or top <= bottom:
        return None, None, None
    window = from_bounds(left, bottom, right, top, transform=src.transform)
    data = src.read(1, window=window)
    return data, src.window_transform(window), g


def chamfer_match(data, g_crs, transform, target_range_m: float = 16.0) -> dict | None:
    """Chamfer matching with adaptive pixel range based on resolution."""
    plot_outline = rasterize(
        [(g_crs.boundary, 255)],
        out_shape=data.shape,
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )
    dist_map = distance_transform_edt(data == 0)
    dist_map = np.clip(dist_map, 0, 15)

    py, px = np.where(plot_outline > 0)
    if len(py) == 0:
        return None

    H, W = data.shape
    s_zero = float(np.mean(dist_map[py, px]))
    x_scale = transform[0]
    y_scale = transform[4]

    max_px = max(6, int(abs(target_range_m / x_scale)))
    max_px = min(max_px, 20)

    coarse_step = 2 if max_px > 10 else 1
    coarse_best_score = float("inf")
    coarse_best_shift = (0, 0)

    for dy in range(-max_px, max_px + 1, coarse_step):
        for dx in range(-max_px, max_px + 1, coarse_step):
            shifted_y = py + dy
            shifted_x = px + dx
            valid = (shifted_y >= 0) & (shifted_y < H) & (shifted_x >= 0) & (shifted_x < W)
            if np.sum(valid) < 0.5 * len(py):
                continue
            score_val = float(np.mean(dist_map[shifted_y[valid], shifted_x[valid]]))
            if score_val < coarse_best_score:
                coarse_best_score = score_val
                coarse_best_shift = (dy, dx)

    if coarse_step > 1:
        fine_best_score = coarse_best_score
        fine_best_shift = coarse_best_shift
        for dy in range(coarse_best_shift[0] - coarse_step + 1, coarse_best_shift[0] + coarse_step):
            for dx in range(coarse_best_shift[1] - coarse_step + 1, coarse_best_shift[1] + coarse_step):
                if abs(dy) > max_px or abs(dx) > max_px:
                    continue
                shifted_y = py + dy
                shifted_x = px + dx
                valid = (shifted_y >= 0) & (shifted_y < H) & (shifted_x >= 0) & (shifted_x < W)
                if np.sum(valid) < 0.5 * len(py):
                    continue
                score_val = float(np.mean(dist_map[shifted_y[valid], shifted_x[valid]]))
                if score_val < fine_best_score:
                    fine_best_score = score_val
                    fine_best_shift = (dy, dx)
        best_score = fine_best_score
        best_shift = fine_best_shift
    else:
        best_score = coarse_best_score
        best_shift = coarse_best_shift

    return {
        "dx_px": best_shift[1],
        "dy_px": best_shift[0],
        "dx_m": best_shift[1] * x_scale,
        "dy_m": best_shift[0] * y_scale,
        "s_best": best_score,
        "s_zero": s_zero,
    }


def estimate_global_shift_adaptive(local_results: dict, n_total: int) -> tuple:
    """Estimate global shift using approach from original solve.py:
    - Compute candidate from confident matches (s_best < 2.0)
    - Count fraction of all plots within 12m of candidate
    - If >10% agree, global is consistent
    """
    confident = {pn: r for pn, r in local_results.items() if r["s_best"] < 2.0}
    if len(confident) < 10:
        return 0.0, 0.0, False

    dxs = np.array([r["dx_m"] for r in confident.values()])
    dys = np.array([r["dy_m"] for r in confident.values()])
    global_dx = float(np.median(dxs))
    global_dy = float(np.median(dys))

    # Count plots close to global (within 12m) among those with decent matches
    close_count = 0
    for r in local_results.values():
        if r["s_best"] < 2.4:
            dist = np.sqrt((r["dx_m"] - global_dx)**2 + (r["dy_m"] - global_dy)**2)
            if dist < 12.0:
                close_count += 1

    close_frac = close_count / max(n_total, 1)
    is_consistent = close_frac > 0.10

    return global_dx, global_dy, is_consistent


def compute_confidence(chamfer, area_ratio, is_global_fallback: bool, dist_to_global: float | None) -> float:
    conf = 0.3  # default

    if chamfer is not None:
        s_best = chamfer["s_best"]
        # Primary: confidence is monotonic decreasing with s_best
        conf = np.clip(1.0 - s_best / 5.0, 0.1, 0.95)

        # Adjust for global agreement
        if dist_to_global is not None:
            if dist_to_global < 5.0:
                conf = min(0.95, conf + 0.1)
            elif dist_to_global > 15.0:
                conf = max(0.1, conf - 0.1)

        # Bonus for already-correct
        if chamfer["s_zero"] < 1.5:
            conf = max(conf, 0.85)

        # Bonus for strong improvement from shifting
        improvement = chamfer["s_zero"] - chamfer["s_best"]
        if improvement > 2.0 and s_best < 2.0:
            conf = min(0.95, conf + 0.05)

    if is_global_fallback:
        conf = min(conf, 0.6)

    if area_ratio is not None and area_ratio > 0:
        if abs(np.log(area_ratio)) > 0.5:
            conf = max(0.1, conf - 0.1)

    return float(np.clip(conf, 0.05, 0.98))


def process_village(village_dir: str | Path) -> gpd.GeoDataFrame:
    d = Path(village_dir)
    village = load(d)
    print(f"\n{'='*60}")
    print(f"Processing: {village.slug}")
    print(f"  Plots: {len(village.plots)} | Truths: {len(village.example_truths) if village.example_truths is not None else 0}")

    boundaries_path = d / "boundaries.tif"
    if not boundaries_path.exists():
        raise FileNotFoundError(f"boundaries.tif not found in {d}")

    # ---- PASS 1: Chamfer matching ----
    local_results = {}
    with rasterio.open(boundaries_path) as bnd_src:
        for i, pn in enumerate(village.plots.index):
            if i > 0 and i % 500 == 0:
                print(f"  Progress: {i}/{len(village.plots)}")
            plot_geom = village.plot(pn)
            data, transform, g_crs = get_boundaries_patch(bnd_src, plot_geom, pad_m=40.0)
            if data is not None and data.size > 0:
                result = chamfer_match(data, g_crs, transform, target_range_m=16.0)
                if result is not None:
                    local_results[pn] = result

    # ---- PASS 2: Adaptive global shift ----
    global_dx, global_dy, global_consistent = estimate_global_shift_adaptive(local_results, len(village.plots))
    n_confident = sum(1 for r in local_results.values() if r["s_best"] < 2.0)
    print(f"  Chamfer results: {len(local_results)}/{len(village.plots)}")
    print(f"  Confident (s_best<2.0): {n_confident}")
    print(f"  Global shift: dx={global_dx:.2f}m, dy={global_dy:.2f}m, consistent={global_consistent}")

    # ---- PASS 3: Per-plot decisions ----
    utm = _utm_for(village.plots.geometry.iloc[0])
    plots_utm = village.plots.to_crs(utm)

    preds_list = []
    for pn in village.plots.index:
        geom = plots_utm.loc[pn, "geometry"]
        map_area = village.plots.loc[pn, "map_area_sqm"]
        recorded_area = village.plots.loc[pn, "recorded_area_sqm"]
        pot_kharaba = village.plots.loc[pn, "pot_kharaba_ha"]

        total_recorded = recorded_area
        if total_recorded is not None and np.isfinite(total_recorded) and pot_kharaba is not None and np.isfinite(pot_kharaba):
            total_recorded += pot_kharaba * 10000

        area_ratio = None
        is_area_mismatch = False
        if total_recorded is not None and np.isfinite(total_recorded) and total_recorded > 0:
            area_ratio = map_area / total_recorded
            if area_ratio < 0.4 or area_ratio > 2.0:
                is_area_mismatch = True

        chamfer = local_results.get(pn)

        # Decision logic (matching original solve.py approach)
        status = "corrected"
        dx, dy = 0.0, 0.0
        method_note = "no_shift"
        is_fallback = False

        if is_area_mismatch:
            status = "flagged"
            method_note = f"flagged: area_ratio={area_ratio:.2f}"
        elif chamfer is not None:
            s_zero = chamfer["s_zero"]
            s_best = chamfer["s_best"]
            local_dx = chamfer["dx_m"]
            local_dy = chamfer["dy_m"]

            # Case A: Already correct
            if s_zero < 1.7:
                dx, dy = 0.0, 0.0
                method_note = f"already_correct s_zero={s_zero:.2f}"
            # Case B: Confident local match
            elif s_best < 2.6:
                dist_to_global = np.sqrt((local_dx - global_dx)**2 + (local_dy - global_dy)**2)
                if (not global_consistent) or (dist_to_global < 12.0):
                    dx, dy = local_dx, local_dy
                    method_note = f"local_chamfer dx={dx:.1f}m dy={dy:.1f}m"
                else:
                    dx, dy = global_dx, global_dy
                    method_note = "fallback_global (local deviated)"
                    is_fallback = True
            # Case C: Weak local match -> global or flag
            else:
                if global_consistent:
                    dx, dy = global_dx, global_dy
                    method_note = "fallback_global"
                    is_fallback = True
                else:
                    dx, dy = local_dx, local_dy  # best guess
                    method_note = f"local_lastresort dx={dx:.1f}m dy={dy:.1f}m"
        elif global_consistent:
            dx, dy = global_dx, global_dy
            method_note = "fallback_global_nodata"
            is_fallback = True
        else:
            status = "flagged"
            method_note = "flagged: no_data"

        # Compute confidence
        if status == "corrected":
            if chamfer is not None and global_consistent:
                dist_g = np.sqrt((dx - global_dx)**2 + (dy - global_dy)**2)
            else:
                dist_g = None
            confidence = compute_confidence(chamfer, area_ratio, is_fallback, dist_g)
        else:
            confidence = 0.0

        shifted_geom = translate(geom, dx, dy)
        preds_list.append({
            "plot_number": pn,
            "status": status,
            "confidence": confidence,
            "method_note": method_note,
            "geometry": shifted_geom,
        })

    preds_gdf = gpd.GeoDataFrame(preds_list, crs=utm).to_crs("EPSG:4326")

    out_path = d / "predictions.geojson"
    write_predictions(out_path, preds_gdf)
    print(f"  Wrote {len(preds_gdf)} predictions -> {out_path}")
    n_c = (preds_gdf["status"] == "corrected").sum()
    n_f = (preds_gdf["status"] == "flagged").sum()
    print(f"  Corrected: {n_c} | Flagged: {n_f}")

    if village.example_truths is not None:
        print(score(preds_gdf, village))

    return preds_gdf


def main():
    import sys
    if len(sys.argv) > 1:
        process_village(sys.argv[1])
    else:
        data_dir = Path("data")
        for vdir in [
            data_dir / "34855_vadnerbhairav_chandavad_nashik",
            data_dir / "12429_malatavadi_chandgad_kolhapur",
        ]:
            if vdir.exists():
                process_village(vdir)


if __name__ == "__main__":
    main()
