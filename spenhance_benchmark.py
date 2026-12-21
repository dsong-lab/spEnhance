"""Run the May 2026 RNA count-split or random-spot benchmark on prepared features."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from generate_count_split import generate_count_split
from spenhance_inputs import input_path, load_group_info, read_gene_counts
from spenhance_uq import DEFAULT_PREDICTIONS, add_uq_arguments, check_uq_options, run_uq

FEATURES = ['uni', 'vit', 'combined']


def random_split(n):
    """Keep the original RandomState, including the sampled training row order."""
    train = np.random.RandomState(1).choice(n, size=int(n * .8), replace=False)
    return train, np.setdiff1d(np.arange(n), train)


def prepare_count_split(prefix, out, generate=False):
    """Reuse a complete seed-1 pair or generate both files in the new run."""
    present = [(prefix / f'cnts_{name}_seed_1.csv').is_file() for name in ('train', 'val')]
    if not generate:
        if all(present):
            return prefix
        if any(present):
            raise ValueError('Incomplete frozen count split. Supply both files or use --generate-split.')
    generate_count_split(prefix, output_dir=out)
    return out


def count_split(prefix, genes, locations):
    train = read_gene_counts(prefix / 'cnts_train_seed_1.csv', genes)
    val = read_gene_counts(prefix / 'cnts_val_seed_1.csv', genes)
    # Some frozen exports lost a single ID in both splits. Only restore it in
    # memory when all other IDs and every selected count agree with the source.
    if train.index.hasnans and train.index.equals(val.index) and train.index.isna().sum() == 1:
        raw = read_gene_counts(prefix / 'cnts.csv', genes)
        named = train.index.notna()
        if (len(raw) == len(train) and raw.index.equals(locations.index)
                and raw.index[named].equals(train.index[named])
                and np.array_equal(train.to_numpy() + val.to_numpy(), raw.to_numpy())):
            warnings.warn('Verified one missing split ID against cnts.csv and locs.csv for training')
            train.index = val.index = raw.index
    return train, val


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path, help='New experiment directory')
    parser.add_argument('--split', choices=['cs', 'rs'], default='cs')
    parser.add_argument('--generate-split', action='store_true',
                        help='Generate a new Python CS pair in the output even if frozen files exist')
    parser.add_argument('--embeddings', default='embeddings-combined-all_epoch_100_nstates_5.pickle')
    parser.add_argument('--rna-groups', default='gene-names-group-top50-expr.txt')
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--uq', action='store_true', help='Calibrate after prediction')
    add_uq_arguments(parser)
    args = parser.parse_args(argv)
    prefix = args.prefix.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    if out.exists():
        parser.error(f'Choose a new experiment directory: {out}')
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    if args.split == 'rs' and args.generate_split:
        parser.error('--generate-split applies only to --split cs')
    genes, sizes = load_group_info(prefix, args.rna_groups)
    check_uq_options(parser, args, prefix, genes, out / 'uq')

    from spenhance_data import get_locs
    from spenhance_rna import impute, load_embeddings, validate_spots
    coordinates = pd.read_csv(prefix / 'locs.csv', index_col=0)
    if args.split == 'cs':
        split_dir = prepare_count_split(prefix, out, args.generate_split)
        train, val = count_split(split_dir, genes, coordinates)
        split_source = 'python' if split_dir == out else 'frozen'
        validate_spots(train, coordinates)
        validate_spots(val, coordinates)
        val_path, loc_path = split_dir / 'cnts_val_seed_1.csv', prefix / 'locs.csv'
    else:
        split_source = 'random_spots'
        counts = read_gene_counts(prefix / 'cnts.csv', genes)
        validate_spots(counts, coordinates)
        tr, va = random_split(len(counts))
        train, val = counts.iloc[tr], counts.iloc[va]
        val_path, loc_path = out / 'cnts_val_seed_1.csv', out / 'locs_val_seed_1.csv'
    batch = max(1, min(len(train) // 16, 256))
    radius = int((prefix / 'radius.txt').read_text())
    embeddings = input_path(prefix, args.embeddings)
    embs = load_embeddings(embeddings, FEATURES, dtype=np.float32)
    tile = max(2, min(embs.shape[:2]) // 60)
    locs = get_locs(prefix, target_shape=embs.shape[:2])
    if split_source != 'python':
        out.mkdir(parents=True)
    locs_val = None
    if args.split == 'rs':
        train.to_csv(out / 'cnts_train_seed_1.csv')
        val.to_csv(val_path)
        coordinates.iloc[tr].to_csv(out / 'locs_train_seed_1.csv')
        coordinates.iloc[va].to_csv(loc_path)
        locs, locs_val = locs[tr], locs[va]
    config = dict(split=args.split, split_source=split_source, seed=1,
                  prefix=str(prefix), genes=genes, features=FEATURES,
                  embeddings=str(embeddings), epochs=args.epochs, states=1, bias=True,
                  batch_size=batch, tile_size=tile, stride=tile,
                  val=str(val_path), val_locations=str(loc_path))
    (out / 'benchmark.json').write_text(json.dumps(config, indent=2) + '\n')
    impute(embs, train, val, locs, radius / 16, sizes, radius, args.epochs, batch,
           str(out) + '/', locs_val=locs_val, bias=True, tile_size=tile, stride=tile, device=args.device)
    if args.uq:
        del embs
        run_uq(prefix, prediction_dir=out / DEFAULT_PREDICTIONS, val=val_path, locations=loc_path,
               genes=genes, mask=args.mask, truth_dir=args.truth_dir, output_dir=out / 'uq',
               map_genes=args.map_genes, workers=args.uq_workers)


if __name__ == '__main__':
    main()
