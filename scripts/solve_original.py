#!/usr/bin/env python3
"""
BhuMe Boundary Take-Home Solver.
Uses unsupervised Chamfer Distance matching on auto-detected boundaries (boundaries.tif)
to align official plot geometries. Incorporates adaptive global consistency checking,
fallback global shift logic, and area-ratio checks for flagging.
"""

from __future__ import annotations

import os
from pathlib import Path
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely.affinity import translate

from bhume import load, score, write_predictions
from bhume.geo import geom_to_imagery_crs


def _utm_for(geom) -> str:
    """Return the local UTM zone EPSG code for a geometry."""
    lon = geom.centroid.x
    return f'EPSG:{32600 + int((lon + 180) // 6) + 1}'


def get_boundaries_patch(src: rasterio.DatasetReader, geom_4326, pad_m: float = 35.0):
    """
    Read a local window from boundaries.tif around the given geometry.
    Returns (data_array, window_transform, geometry_in_source_crs).
    """
    from rasterio.windows import from_bounds
    g = geom_to_imagery_crs(src, geom_4326)
    minx, miny, maxx, maxy = g.bounds
    left, bottom, right, top = minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m
    dl, db, dr, dt = src.bounds
    left, bottom, right, top = max(left, dl), max(bottom, db), min(right, dr), min(top, dt)
    if right <= left or top <= bottom:
        return None, None, None
    window = from_bounds(left, bottom, right, top, transform=src.transform)
    data = src.read(1, window=window)
    return data, src.window_transform(window), g


def align_village(village_dir: str | Path) -> gpd.GeoDataFrame:
    """Align all plots in a village and write predictions.geojson."""
    d = Path(village_dir)
    village = load(d)
    print(f"\nProcessing village: {village.slug}")
    print(f"  Plots: {len(village.plots)}")
    
    boundaries_path = d / "boundaries.tif"
    if not boundaries_path.exists():
        raise FileNotFoundError(f"boundaries.tif not found in {d}")
        
    local_results = {}
    
    with rasterio.open(boundaries_path) as src:
        # Search range is set to 8 pixels (approx. 19 meters) to limit random matching noise
        max_shift_px = 8
        x_scale = src.transform[0]
        y_scale = src.transform[4]
        
        for i, pn in enumerate(village.plots.index):
            if i > 0 and i % 500 == 0:
                print(f"  Aligned {i}/{len(village.plots)} plots...")
                
            plot_geom = village.plot(pn)
            data, transform, g_crs = get_boundaries_patch(src, plot_geom, pad_m=35.0)
            if data is None or data.size == 0:
                continue
                
            # Rasterize boundary line of plot
            plot_outline = rasterize(
                [(g_crs.boundary, 255)],
                out_shape=data.shape,
                transform=transform,
                fill=0,
                dtype=np.uint8
            )
            
            # Compute distance transform of background (0 on boundary, increases away)
            # Clip at 15 pixels to avoid outlier values dominating the average
            dist_map = distance_transform_edt(data == 0)
            dist_map = np.clip(dist_map, 0, 15)
            
            py, px = np.where(plot_outline > 0)
            if len(py) == 0:
                continue
                
            H, W = data.shape
            
            # Compute score at zero shift (no movement)
            s_zero = np.mean(dist_map[py, px])
            
            # Compute score at best shift
            best_score = 999.0
            best_shift = (0, 0)
            
            for dy in range(-max_shift_px, max_shift_px + 1):
                for dx in range(-max_shift_px, max_shift_px + 1):
                    shifted_y = py + dy
                    shifted_x = px + dx
                    valid = (shifted_y >= 0) & (shifted_y < H) & (shifted_x >= 0) & (shifted_x < W)
                    if np.sum(valid) < 0.5 * len(py):
                        continue
                    
                    score_val = np.mean(dist_map[shifted_y[valid], shifted_x[valid]])
                    if score_val < best_score:
                        best_score = score_val
                        best_shift = (dy, dx)
                        
            # Convert pixel shift to meters
            dx_m = best_shift[1] * x_scale
            dy_m = best_shift[0] * y_scale
            
            local_results[pn] = {
                'dx_m': dx_m,
                'dy_m': dy_m,
                's_best': best_score,
                's_zero': s_zero
            }
            
    # 1. Compute candidate global shift based on confident matches (score < 1.8)
    conf_matches = [r for r in local_results.values() if r['s_best'] < 1.8]
    if len(conf_matches) >= 10:
        global_dx = np.median([r['dx_m'] for r in conf_matches])
        global_dy = np.median([r['dy_m'] for r in conf_matches])
        
        # 2. Count how many plots are close to the global shift (within 12 meters)
        close_count = 0
        for r in local_results.values():
            if r['s_best'] < 2.4:
                dist = np.sqrt((r['dx_m'] - global_dx)**2 + (r['dy_m'] - global_dy)**2)
                if dist < 12.0:
                    close_count += 1
        
        close_frac = close_count / len(village.plots)
        # We consider the global shift consistent if at least 10% of all plots are close to it
        is_global_consistent = close_frac > 0.10
        print(f"  Global candidate: ({global_dx:.2f}m, {global_dy:.2f}m)")
        print(f"  Close plots fraction: {close_frac:.3f} (count={close_count})")
        print(f"  Is global shift consistent? {is_global_consistent}")
    else:
        global_dx, global_dy = 0.0, 0.0
        is_global_consistent = False
        print("  Too few confident plots to estimate global shift!")
        
    # Project plots to local UTM for translating
    utm = _utm_for(village.plots.geometry.iloc[0])
    plots_utm = village.plots.to_crs(utm)
    
    preds_list = []
    for pn in village.plots.index:
        geom = plots_utm.loc[pn, 'geometry']
        map_area = village.plots.loc[pn, 'map_area_sqm']
        recorded_area = village.plots.loc[pn, 'recorded_area_sqm']
        
        # Check area mismatch (Kind of Wrong = Area)
        is_area_mismatch = False
        if recorded_area is not None and recorded_area > 0:
            area_ratio = map_area / recorded_area
            if area_ratio < 0.65 or area_ratio > 1.45:
                is_area_mismatch = True
                
        # Make prediction using adaptive fallback logic
        if is_area_mismatch:
            status = "flagged"
            dx, dy = 0.0, 0.0
            confidence = 0.0
            method_note = "flagged: area mismatch (map_area vs recorded_area)"
        elif pn in local_results:
            res = local_results[pn]
            s_zero = res['s_zero']
            s_best = res['s_best']
            local_dx = res['dx_m']
            local_dy = res['dy_m']
            
            # Case A: Plot is already correct (extremely low zero-shift score)
            if s_zero < 1.7:
                status = "corrected"
                dx, dy = 0.0, 0.0
                confidence = max(0.60, min(0.95, 1.0 - s_zero / 2.0))
                method_note = f"already_correct score_zero={s_zero:.2f}"
                
            # Case B: Confident local match (score < 2.6)
            elif s_best < 2.6:
                dist_to_global = np.sqrt((local_dx - global_dx)**2 + (local_dy - global_dy)**2)
                # If global shift is consistent, verify local shift is consistent with it
                if (not is_global_consistent) or (dist_to_global < 12.0):
                    status = "corrected"
                    dx, dy = local_dx, local_dy
                    confidence = max(0.15, min(0.95, 1.0 - s_best / 2.5))
                    method_note = f"local_chamfer dx={dx:.1f}m dy={dy:.1f}m score={s_best:.2f}"
                else:
                    # Local shift deviated too much from a highly consistent global shift prior
                    if is_global_consistent:
                        status = "corrected"
                        dx, dy = global_dx, global_dy
                        confidence = 0.45
                        method_note = "fallback_global (local deviated)"
                    else:
                        status = "flagged"
                        dx, dy = 0.0, 0.0
                        confidence = 0.0
                        method_note = "flagged: local shift inconsistent and global not reliable"
                        
            # Case C: Weak local match
            else:
                if is_global_consistent:
                    status = "corrected"
                    dx, dy = global_dx, global_dy
                    confidence = 0.45
                    method_note = "fallback_global"
                else:
                    status = "flagged"
                    dx, dy = 0.0, 0.0
                    confidence = 0.0
                    method_note = "flagged: weak match"
        else:
            status = "flagged"
            dx, dy = 0.0, 0.0
            confidence = 0.0
            method_note = "flagged: no data"
            
        shifted_geom = translate(geom, dx, dy)
        preds_list.append({
            'plot_number': pn,
            'status': status,
            'confidence': confidence,
            'method_note': method_note,
            'geometry': shifted_geom
        })
        
    preds_gdf = gpd.GeoDataFrame(preds_list, crs=utm).to_crs('EPSG:4326')
    
    # Write predictions
    out_path = d / 'predictions.geojson'
    write_predictions(out_path, preds_gdf)
    print(f"  Wrote predictions to {out_path}")
    
    # If example truths are available, print scorecard
    if village.example_truths is not None:
        card = score(preds_gdf, village)
        print("\nScorecard:")
        print(card)
        
    return preds_gdf


def main():
    data_dir = Path("data")
    villages = [
        data_dir / "34855_vadnerbhairav_chandavad_nashik",
        data_dir / "12429_malatavadi_chandgad_kolhapur"
    ]
    
    for v_dir in villages:
        if v_dir.exists():
            align_village(v_dir)
        else:
            print(f"Directory {v_dir} not found!")


if __name__ == '__main__':
    main()
