#!/usr/bin/env python3
"""
Combine analysis: raster metadata, chamfer shift distribution, per-plot shifts,
and 2D histogram peak detection.

Usage:  python scripts/analyze_data.py [village_dir]
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import os
import random
import rasterio
import numpy as np
from bhume import load
from bhume.geo import geom_to_imagery_crs
from solver import get_boundaries_patch, chamfer_match, _utm_for


def print_raster_metadata(village_dir):
    """Print metadata for boundaries.tif and imagery.tif in a village directory."""
    for name in ['boundaries.tif', 'imagery.tif']:
        path = os.path.join(village_dir, name)
        if not os.path.exists(path):
            print(f'{name}: not found')
            continue
        with rasterio.open(path) as src:
            print(f'\n{name} metadata:')
            print(f'  width: {src.width}')
            print(f'  height: {src.height}')
            print(f'  count: {src.count}')
            print(f'  dtype: {src.dtypes[0]}')
            print(f'  crs: {src.crs}')
            print(f'  transform: {src.transform}')
            if src.count >= 1 and name == 'boundaries.tif':
                h, w = src.height, src.width
                band = src.read(1, window=((0, min(100, h)), (0, min(100, w))))
                print(f'  sample min/max: {int(np.min(band))}, {int(np.max(band))}')
                print(f'  unique sample values: {np.unique(band).tolist()}')


def analyze_shift_distribution(village_dir, score_thresholds=(1.2, 1.5, 1.8, 2.0)):
    """Compute chamfer shifts for all plots and analyze distribution (median, MAD, histogram)."""
    village = load(village_dir)
    print(f'\nAnalyzing shifts for: {village.slug}')
    boundaries_path = os.path.join(village_dir, 'boundaries.tif')
    with rasterio.open(boundaries_path) as src:
        x_scale, y_scale = src.transform[0], src.transform[4]
        local_shifts = []
        for pn in village.plots.index:
            geom = village.plot(pn)
            data, transform, g_crs = get_boundaries_patch(src, geom, pad_m=35.0)
            if data is None or data.size == 0:
                continue
            result = chamfer_match(data, g_crs, transform)
            if result is None:
                continue
            local_shifts.append(result)

    if not local_shifts:
        print('  No shifts computed')
        return

    print(f'  Total matched: {len(local_shifts)}/{len(village.plots)}')
    for thresh in score_thresholds:
        conf = [s for s in local_shifts if s['s_best'] < thresh]
        if len(conf) < 5:
            print(f'  Thresh {thresh}: only {len(conf)} plots (skipping)')
            continue
        dxs = np.array([s['dx_m'] for s in conf])
        dys = np.array([s['dy_m'] for s in conf])
        med_dx, med_dy = np.median(dxs), np.median(dys)
        mad_dx = np.median(np.abs(dxs - med_dx))
        mad_dy = np.median(np.abs(dys - med_dy))
        print(f'  Thresh {thresh}: {len(conf)} plots, '
              f'Median: ({med_dx:.2f}, {med_dy:.2f})  MAD: ({mad_dx:.2f}, {mad_dy:.2f})')

    # Full histogram of dx values
    all_dxs = np.array([s['dx_m'] for s in local_shifts])
    print('\n  dx histogram (all matches):')
    hist, edges = np.histogram(all_dxs, bins=15)
    for i in range(len(hist)):
        print(f'    [{edges[i]:5.1f}, {edges[i+1]:5.1f}): {"#" * min(hist[i] // 2, 60)} ({hist[i]})')


def print_per_plot_shifts(village_dir, plot_ids):
    """Compute and display chamfer shifts for specific plot IDs."""
    village = load(village_dir)
    print(f'\nPer-plot chamfer shifts for: {village.slug}')
    boundaries_path = os.path.join(village_dir, 'boundaries.tif')
    with rasterio.open(boundaries_path) as src:
        for pn in plot_ids:
            pn = str(pn)
            if pn not in village.plots.index:
                print(f'  Plot {pn}: not found in village')
                continue
            geom = village.plot(pn)
            data, transform, g_crs = get_boundaries_patch(src, geom, pad_m=35.0)
            if data is None or data.size == 0:
                print(f'  Plot {pn}: no data (plot outside raster?)')
                continue
            result = chamfer_match(data, g_crs, transform)
            if result is None:
                print(f'  Plot {pn}: match failed (empty outline?)')
                continue
            print(f'  Plot {pn}:  shift=({result["dx_m"]:.2f}, {result["dy_m"]:.2f}) m  '
                  f'  px=({result["dx_px"]:+d}, {result["dy_px"]:+d})  '
                  f's_best={result["s_best"]:.3f}  s_zero={result["s_zero"]:.3f}')


def find_global_peak(village_dir, n_samples=200, seed=42, target_range_m=16.0):
    """Find the 2D histogram peak of pixel shifts from a random sample of plots."""
    village = load(village_dir)
    print(f'\nFinding global shift peak for: {village.slug}')
    boundaries_path = os.path.join(village_dir, 'boundaries.tif')
    with rasterio.open(boundaries_path) as src:
        x_scale, y_scale = src.transform[0], src.transform[4]
        random.seed(seed)
        pns = random.sample(list(village.plots.index), min(n_samples, len(village.plots)))
        shifts = []
        for pn in pns:
            geom = village.plot(pn)
            data, transform, g_crs = get_boundaries_patch(src, geom, pad_m=35.0)
            if data is None or data.size == 0:
                continue
            result = chamfer_match(data, g_crs, transform, target_range_m=target_range_m)
            if result is None or result['s_best'] >= 4.0:
                continue
            shifts.append((result['dy_px'], result['dx_px']))

    if not shifts:
        print('  No valid shifts found')
        return

    dys = np.array([s[0] for s in shifts])
    dxs = np.array([s[1] for s in shifts])
    hist, y_edges, x_edges = np.histogram2d(
        dys, dxs, bins=(31, 31), range=[[-15.5, 15.5], [-15.5, 15.5]]
    )
    peak_y_idx, peak_x_idx = np.unravel_index(np.argmax(hist), hist.shape)
    peak_dy = int(round(y_edges[peak_y_idx]))
    peak_dx = int(round(x_edges[peak_x_idx]))
    peak_count = int(hist[peak_y_idx, peak_x_idx])

    print(f'\n  2D Shift Histogram Peak:')
    print(f'    Peak dy (pixels): {peak_dy}  ({peak_dy * y_scale:.2f} m)')
    print(f'    Peak dx (pixels): {peak_dx}  ({peak_dx * x_scale:.2f} m)')
    print(f'    Count:  {peak_count} / {len(shifts)} plots')
    print(f'\n  Histogram slice around peak (rows = dy, cols = dx):')
    for r in range(max(0, peak_y_idx - 2), min(31, peak_y_idx + 3)):
        row_vals = [int(hist[r, c]) for c in range(max(0, peak_x_idx - 2), min(31, peak_x_idx + 3))]
        print(f'    dy={int(round(y_edges[r])):3d}: {row_vals}')


def main():
    village_dir = sys.argv[1] if len(sys.argv) > 1 else 'data/34855_vadnerbhairav_chandavad_nashik'

    print_raster_metadata(village_dir)
    print('\n' + '=' * 60)
    analyze_shift_distribution(village_dir)
    print('\n' + '=' * 60)
    print_per_plot_shifts(village_dir, ['4', '10', '25', '50'])
    print('\n' + '=' * 60)
    find_global_peak(village_dir)


if __name__ == '__main__':
    main()
