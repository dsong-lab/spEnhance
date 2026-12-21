"""Split cnts.csv into paired training and validation counts with the May Python sampler."""

import argparse
import csv
from pathlib import Path

import pandas as pd

from countsplit import countsplit


def generate_count_split(prefix, train_data_name='cnts_train', val_data_name='cnts_val',
                         seed=1, *, output_dir=None):
    """Write a fresh pair of full-gene CSVs, preserving input spot and gene order."""
    prefix = Path(prefix).expanduser()
    out = prefix if output_dir is None else Path(output_dir).expanduser()
    if seed < 0:
        raise ValueError('Seed must be nonnegative')
    if train_data_name == val_data_name:
        raise ValueError('Train and validation names must differ')
    paths = []
    for name in (train_data_name, val_data_name):
        if not name or Path(name).name != name:
            raise ValueError('Count file prefixes must be nonempty basenames')
        path = out / f'{name}_seed_{seed}.csv'
        if path.exists():
            raise FileExistsError(f'Split already exists: {path}. Choose another seed or --output-dir.')
        paths.append(path)

    source = prefix / 'cnts.csv'
    with source.open(newline='') as stream:
        header = next(csv.reader(stream), [])
    genes = header[1:]
    if not genes or not all(genes) or len(set(genes)) != len(genes):
        raise ValueError('cnts.csv requires nonempty, unique gene names')
    # Parsing the first column separately keeps literal IDs such as NA and 001.
    frame = pd.read_csv(source, dtype={0: str}, keep_default_na=False)
    ids = frame.pop(frame.columns[0])
    if frame.empty or not ids.is_unique or (ids == '').any():
        raise ValueError('cnts.csv requires nonempty, unique spot IDs')
    parts = countsplit(frame, random_state=seed)
    out.mkdir(parents=True, exist_ok=True)
    for path, part in zip(paths, parts):
        table = pd.DataFrame(part.toarray(), index=ids, columns=genes)
        table.to_csv(path, index_label=header[0], mode='x')
        print(f'Saved {path}')
    return tuple(paths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path, help='Directory containing cnts.csv')
    parser.add_argument('train_data_name', nargs='?', default='cnts_train')
    parser.add_argument('val_data_name', nargs='?', default='cnts_val')
    parser.add_argument('seed', nargs='?', type=int, default=1)
    parser.add_argument('--output-dir', type=Path, help='Destination for both files (default: prefix)')
    args = parser.parse_args(argv)
    generate_count_split(args.prefix, args.train_data_name, args.val_data_name,
                         args.seed, output_dir=args.output_dir)


if __name__ == '__main__':
    main()
