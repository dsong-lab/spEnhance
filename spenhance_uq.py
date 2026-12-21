"""Circular local-average uncertainty for saved RNA maps (Figure 3 E–H, 2026-10-23)."""

import argparse
import json
import math
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import convolve

from spenhance_inputs import input_path, load_group_info, read_gene_counts, validate_output_names
from utils import get_disk_mask, load_mask, load_pickle

ALPHA = 0.05
OFFSET = 0.375
FLOOR_QUANTILE = 0.10
DEFAULT_PREDICTIONS = 'Prediction_val_baseline/cnts-super'


def transform(x):
    return np.sqrt(np.maximum(x, 0.0) + OFFSET)


def inverse(x):
    return np.maximum(0.0, np.square(np.maximum(x, 0.0)) - OFFSET)


def interval(predicted_sum, q):
    center = transform(predicted_sum)
    return inverse(center - q), inverse(center + q)


def split_spots(ids):
    """Reproduce the publication's ID checksum and validation-row tie breaking."""
    checksum = np.array([sum(str(name).encode('utf-8')) % 997 for name in ids])
    order = np.argsort(checksum, kind='stable')
    labels = np.empty(len(ids), dtype=int)
    for group, indices in enumerate(np.array_split(order, 4)):
        labels[indices] = group
    return labels == 0, labels == 1, labels >= 2


def fit_sqrt_affine(predicted, observed):
    x, y = transform(predicted), transform(observed)
    if np.std(x) < 1e-8:
        return float(np.mean(y) / (np.mean(x) + 1e-8)), 0.0
    slope, intercept = np.linalg.lstsq(np.column_stack([x, np.ones_like(x)]), y, rcond=None)[0]
    return float(slope), float(intercept)


def conformal_quantile(scores):
    scores = np.sort(scores[np.isfinite(scores)])
    if not len(scores):
        raise ValueError('No finite calibration residuals')
    rank = min(len(scores), math.ceil((len(scores) + 1) * (1 - ALPHA)))
    return float(scores[rank - 1])


def load_map(path):
    values = np.asarray(load_pickle(path, verbose=False), dtype=np.float32)
    if values.ndim != 2 or not values.size:
        raise ValueError(f'Expected a nonempty 2-D count map in {path}')
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def read_spots(count_path, location_path, genes):
    counts = read_gene_counts(count_path, genes)
    locs = pd.read_csv(location_path, index_col=0)
    if not counts.index.is_unique or not locs.index.is_unique:
        raise ValueError('Validation and location tables require unique spot IDs')
    common = counts.index.dropna().intersection(locs.index, sort=False)
    if not len(common):
        raise ValueError('No matching validation and location spot IDs')
    if len(common) != len(counts):
        warnings.warn(f'Validation rows excluded for unmatched spot IDs: {len(counts) - len(common)}')
    coords = locs.loc[common, ['y', 'x']].to_numpy(dtype=float)
    counts = counts.loc[common].astype(np.float32)
    if not np.isfinite(coords).all() or (counts < 0).any().any():
        raise ValueError('Expected finite coordinates and nonnegative observed counts')
    return counts, coords


def spot_pixels(coords, shape, scale, disk):
    centers = np.rint(coords / scale).astype(int)
    half = np.array(disk.shape) // 2
    valid = ((centers >= half) & (centers + half < shape)).all(axis=1)
    offsets = np.argwhere(disk) - half
    pixels = centers[valid, None, :] + offsets
    return valid, (pixels[:, :, 0], pixels[:, :, 1])


def calibrate(gene, pixels, observed, groups):
    """Fit on raw disk sums, then apply the affine correction to individual pixels."""
    raw = pixels.sum(axis=1, dtype=np.float64).astype(np.float32)
    usable = np.isfinite(observed) & np.isfinite(raw)
    fit, cal, test = (idx[usable[idx]] for idx in groups)
    row = dict(gene=gene, n_fit_spots=len(fit), n_cal_spots=len(cal), n_eval_spots=len(test))
    if min(len(fit), len(cal)) < 20:
        return dict(row, status='insufficient_fit_or_calibration_spots')
    slope, intercept = fit_sqrt_affine(raw[fit], observed[fit])
    adjusted = inverse(slope * transform(pixels[cal]) + intercept)
    sums = adjusted.sum(axis=1, dtype=np.float64).astype(np.float32)
    q = conformal_quantile(np.abs(transform(observed[cal]) - transform(sums)))
    return dict(row, status='ok', slope=slope, intercept=intercept, residual_q95=q)


def apply_floor(calibration):
    good = calibration.status == 'ok'
    if not good.any():
        return
    positive = calibration.loc[good & (calibration.residual_q95 > 0), 'residual_q95']
    floor = float(positive.quantile(FLOOR_QUANTILE)) if len(positive) else 0.0
    calibration['residual_floor'] = floor
    calibration['effective_residual_q95'] = np.maximum(calibration.residual_q95, floor)


def fraction(values, mask):
    return float(values[mask].mean()) if mask.any() else np.nan


def binary_metrics(selection, positive, tissue):
    selected, actual = selection[tissue], positive[tissue]
    tp = int((selected & actual).sum())
    fp, fn = int(selected.sum()) - tp, int(actual.sum()) - tp
    return dict(tp=tp, fp=fp, fn=fn, tn=selected.size - tp - fp - fn,
                selected_fraction=(tp + fp) / selected.size,
                precision=tp / (tp + fp) if tp + fp else np.nan,
                recall=tp / (tp + fn) if tp + fn else np.nan,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan)


def summarize(results):
    """One row per dataset. Omit undefined coverage when computing percentages."""
    rows = []
    for name, data in results.groupby('dataset_name', sort=False):
        row = dict(dataset_name=name, genes=len(data),
                   median_ci_width=data.local_average_median_ci_width.median(),
                   median_heldout_spot_coverage=data.heldout_spot_coverage.median())
        for target, column in [('all_tissue', 'all_tissue'), ('positive_target', 'local_round_positive')]:
            values = data[f'local_average_coverage_{column}'].dropna()
            row[f'median_{target}_coverage'] = values.median()
            row[f'mean_{target}_coverage'] = values.mean()
            row[f'{target}_below_0p85_percent'] = 100 * (values < .85).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def local_intervals(prediction, disk, tissue, q, truth=None):
    """Zero-pad the grid and always divide by the complete discrete disk area."""
    if truth is not None:
        h, w = np.minimum(prediction.shape, truth.shape)
        truth = truth[:h, :w]
        prediction = prediction[:h, :w]
        tissue = tissue[:h, :w]
    if not tissue.any():
        raise ValueError('No tissue centers in the evaluation extent')

    def aggregate(values):
        return convolve(values, disk, mode='constant', cval=0.0)

    area = int(disk.sum())
    total = aggregate(prediction)
    low, high = interval(total, q)
    lower, upper = low / area, high / area
    predicted = aggregate((prediction >= 0.5).astype(np.float32)) > 0
    selected = lower > 0
    maps = dict(tissue=tissue, local_prediction=total / area, lower=lower, upper=upper,
                prediction_positive=predicted, selected=selected)
    metrics = dict(kernel_shape='disk', kernel_pixels=area, tissue_pixels=int(tissue.sum()),
                   local_average_median_ci_width=float(np.median((upper - lower)[tissue])),
                   local_pred_selected_fraction=fraction(predicted, tissue),
                   highconf_selected_fraction=fraction(selected, tissue))
    if truth is not None:
        local_truth = aggregate(truth) / area
        covered = (local_truth >= lower) & (local_truth <= upper)
        positive = aggregate((truth >= 0.5).astype(np.float32)) > 0
        decision = np.where(positive, np.where(selected, 3, 2), np.where(selected, 4, 1))
        maps.update(local_truth=local_truth, truth_positive=positive, decision=decision.astype(np.uint8))
        metrics.update(local_round_positive_fraction=fraction(positive, tissue),
                       local_average_coverage_all_tissue=fraction(covered, tissue),
                       local_average_coverage_local_round_positive=fraction(covered, tissue & positive),
                       local_average_coverage_pixel_truth_gt0=fraction(covered, tissue & (truth > 0)))
        for method, calls in [('local_pred', predicted), ('highconf', selected)]:
            for key, value in binary_metrics(calls, positive, tissue).items():
                metrics[f'{method}_{key}'] = value
    return maps, metrics


def run_uq(prefix, *, prediction_dir=DEFAULT_PREDICTIONS, val='cnts_val_seed_1.csv',
           locations='locs.csv', radius='radius.txt', image='he.jpg', mask='mask-small.png',
           genes=None, map_genes=None, truth_dir=None, output_dir=None, workers=1,
           dataset=None, dataset_name=None):
    """Calibrate the entire gene cohort before evaluating or exporting any gene."""
    prefix = Path(prefix).expanduser().resolve()
    pred_dir = input_path(prefix, prediction_dir)
    output = Path(output_dir).expanduser().resolve() if output_dir else prefix / 'uq'
    truth_dir = input_path(prefix, truth_dir) if truth_dir else None
    dataset = dataset or prefix.name
    dataset_name = dataset_name or dataset
    if output.exists():
        raise FileExistsError(f'UQ output already exists. Choose a new directory: {output}')
    if workers < 1:
        raise ValueError('UQ worker count must be positive')
    if genes is None and pred_dir.name.endswith('-top50'):
        group_file = 'gene-names-group-top50-expr.txt'
        if not (prefix / group_file).is_file():
            raise ValueError('Specify --rna-groups or --genes for this top-50 prediction directory')
        genes = load_group_info(prefix, group_file)[0]
        print(f'Using {group_file} for the top-50 calibration cohort')
    if genes is None:
        genes = [path.stem for path in pred_dir.glob('*.pickle')]
    if not genes:
        raise ValueError(f'No genes to calibrate in {pred_dir}')
    validate_output_names(genes)
    genes = sorted(genes)
    export = set(genes if map_genes is None else map_genes)
    if export.difference(genes):
        raise ValueError(f'Map genes outside calibration cohort: {sorted(export.difference(genes))}')
    for gene in genes:
        path = pred_dir / f'{gene}.pickle'
        if not path.is_file():
            raise FileNotFoundError(path)

    count_path, loc_path = input_path(prefix, val), input_path(prefix, locations)
    counts, coords = read_spots(count_path, loc_path, genes)
    mask_path, image_path = input_path(prefix, mask), input_path(prefix, image)
    tissue = load_mask(mask_path, verbose=False)
    shape = load_map(pred_dir / f'{genes[0]}.pickle').shape
    h, w = np.minimum(shape, tissue.shape)
    tissue = tissue[:h, :w]
    scale = np.array([16., 16.])
    if image_path.is_file():
        with Image.open(image_path) as slide:
            scale = np.array([slide.height, slide.width]) / [h, w]
    raw_radius = float(input_path(prefix, radius).read_text())
    if not np.isfinite(raw_radius) or raw_radius <= 0:
        raise ValueError('Expected a finite positive radius')
    grid_radius = raw_radius / scale.mean()
    disk = get_disk_mask(grid_radius)
    valid, indices = spot_pixels(coords, (h, w), scale, disk)
    # The partition is fixed before boundary filtering and shared across genes.
    groups = [np.flatnonzero(group[valid]) for group in split_spots(counts.index)]

    def prediction(gene):
        values = load_map(pred_dir / f'{gene}.pickle')
        if values.shape != shape:
            raise ValueError(f'{gene}: prediction shape {values.shape} differs from {shape}')
        return values[:h, :w]

    def fit(gene):
        observed = counts[gene].to_numpy()
        row = calibrate(gene, prediction(gene)[indices], observed[valid], groups)
        row['spot_pos_fraction'] = float(np.mean(observed > 0))
        return row

    def evaluate(row):
        gene = row['gene']
        q = row['effective_residual_q95']
        adjusted = inverse(row['slope'] * transform(prediction(gene)) + row['intercept'])
        # Held-out spots always use the full prediction extent, even for cropped truth.
        test = groups[2]
        observed = counts[gene].to_numpy()[valid][test]
        sums = adjusted[indices][test].sum(axis=1, dtype=np.float64).astype(np.float32)
        lo, hi = interval(sums, q)
        coverage = fraction((observed >= lo) & (observed <= hi), np.isfinite(observed))
        truth = load_map(truth_dir / f'{gene}.pickle') if truth_dir else None
        maps, metrics = local_intervals(adjusted, disk, tissue, q, truth)
        if gene in export:
            np.savez_compressed(output / 'example_maps' / f'{gene}_circular_local_maps.npz', **maps)
        return dict(row, dataset=dataset, dataset_name=dataset_name, effective_residual_q95_abs=q,
                    heldout_spot_coverage=coverage, **metrics)

    output.mkdir(parents=True)
    geometry = dict(dataset=dataset, dataset_name=dataset_name, genes_requested=len(genes),
                    radius_raw=raw_radius, radius_prediction_grid=grid_radius,
                    scale_y=scale[0], scale_x=scale[1], kernel_side=len(disk),
                    disk_pixels=int(disk.sum()), legacy_square_pixels=disk.size)
    pd.DataFrame([geometry]).to_csv(output / 'circular_kernel_geometry.csv', index=False)
    config = dict(alpha=ALPHA, offset=OFFSET, floor_quantile=FLOOR_QUANTILE, workers=workers,
                  prediction_dir=str(pred_dir), truth_dir=str(truth_dir) if truth_dir else None,
                  validation_counts=str(count_path), locations=str(loc_path), mask=str(mask_path),
                  image=str(image_path) if image_path.is_file() else None,
                  matched_spots=len(counts), valid_spots=int(valid.sum()), map_genes=sorted(export))
    (output / 'run_configuration.json').write_text(json.dumps(config, indent=2) + '\n')
    print(f'UQ: {len(genes)} genes, {valid.sum()} valid spots, {disk.sum()} pixels per disk', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        calibration = pd.DataFrame(pool.map(fit, genes))
        apply_floor(calibration)
        calibration.to_csv(output / 'circular_calibration.csv', index=False)
        good = calibration.status == 'ok'
        calibration.loc[~good, ['gene', 'status']].to_csv(output / 'skipped_genes.csv', index=False)
        if not good.any():
            raise ValueError('No genes with at least 20 usable spots in each of fit and calibration')
        if not good.all():
            warnings.warn(f'Skipped {(~good).sum()} genes. See {output / "skipped_genes.csv"}')
        if export:
            (output / 'example_maps').mkdir()
        rows = calibration.loc[good].to_dict('records')
        results = pd.DataFrame(pool.map(evaluate, rows))
    filename = 'coverage_circular_no_filter_per_gene.csv' if truth_dir else 'intervals_per_gene.csv'
    results.to_csv(output / filename, index=False)
    if truth_dir:
        summarize(results).to_csv(output / 'coverage_circular_no_filter_summary.csv', index=False)
    print(f'UQ: {len(results)} calibrated genes. Results saved to {output}')
    return results


def add_uq_arguments(parser):
    parser.add_argument('--truth-dir', help='Optional directory of count-scale GENE.pickle truth maps')
    parser.add_argument('--map-genes', nargs='*', help='Export only these NPZs (empty for none). Default: all')
    parser.add_argument('--mask', default='mask-small.png')
    parser.add_argument('--uq-workers', type=int, default=1, help='Number of genes to process concurrently')


def check_uq_options(parser, args, prefix, genes, output):
    """Catch configuration errors before starting a long training run."""
    if not args.uq:
        if args.truth_dir or args.map_genes is not None or args.uq_workers != 1 or args.mask != 'mask-small.png':
            parser.error('Use --uq to enable RNA uncertainty options')
        return
    if output.exists():
        parser.error(f'UQ output already exists: {output}')
    if args.uq_workers < 1:
        parser.error('--uq-workers must be positive')
    if not input_path(prefix, args.mask).is_file():
        parser.error(f'Missing tissue mask: {input_path(prefix, args.mask)}')
    if args.map_genes and set(args.map_genes).difference(genes):
        parser.error('--map-genes must be a subset of the RNA genes')
    if args.truth_dir:
        for gene in genes:
            path = input_path(prefix, args.truth_dir) / f'{gene}.pickle'
            if not path.is_file():
                parser.error(f'Missing truth map: {path}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix')
    parser.add_argument('--prediction-dir', default=DEFAULT_PREDICTIONS)
    parser.add_argument('--rna-val', default='cnts_val_seed_1.csv')
    parser.add_argument('--rna-locations', default='locs.csv', help='Locations for validation spots')
    parser.add_argument('--image', default='he.jpg')
    parser.add_argument('--radius', default='radius.txt')
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument('--rna-groups', help='JSON gene groups defining the calibration cohort')
    cohort.add_argument('--genes', nargs='+', help='Calibration cohort. Defaults to all prediction files, or the top-50 groups in a -top50 directory')
    parser.add_argument('--dataset', help='Dataset identifier for the output tables')
    parser.add_argument('--dataset-name', help='Dataset display name for the output tables')
    parser.add_argument('--output-dir', help='New output directory (default PREFIX/uq)')
    add_uq_arguments(parser)
    args = parser.parse_args(argv)
    genes = load_group_info(args.prefix, args.rna_groups)[0] if args.rna_groups else args.genes
    run_uq(args.prefix, prediction_dir=args.prediction_dir, val=args.rna_val,
           locations=args.rna_locations, image=args.image, radius=args.radius, mask=args.mask,
           genes=genes, map_genes=args.map_genes, truth_dir=args.truth_dir, workers=args.uq_workers,
           output_dir=args.output_dir, dataset=args.dataset, dataset_name=args.dataset_name)


if __name__ == '__main__':
    main()
