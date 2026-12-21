import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from itertools import chain
from pathlib import Path


def input_path(prefix, name):
    path = Path(name).expanduser()
    return (path if path.is_absolute() else Path(prefix).expanduser() / path).resolve()


def flatten(list_of_lists):
    return list(chain.from_iterable(list_of_lists))


def group_sizes(list_of_lists):
    return [len(group) for group in list_of_lists]


def load_group_info(prefix, group_name='gene-names-group.txt'):
    group_file = input_path(prefix, group_name)
    with open(group_file, 'r') as f:
        loaded_list = json.load(f)
    if not isinstance(loaded_list, list) or not loaded_list or any((not isinstance(group, list) or not group for group in loaded_list)):
        raise ValueError('Gene groups must be a nonempty list of nonempty lists')
    gene_names = flatten(loaded_list)
    validate_output_names(gene_names)
    cluster_size = group_sizes(loaded_list)
    return (gene_names, cluster_size)


def read_gene_counts(path, genes):
    """Read the spot ID and only the selected genes, in model-head order."""
    import pandas as pd
    with Path(path).open(newline='') as stream:
        header = next(csv.reader(stream))[1:]
    if len(set(header)) != len(header):
        raise ValueError(f'Duplicate gene names in {path}')
    selected = set(genes)
    missing = selected.difference(header)
    if missing:
        raise ValueError(f'Missing genes in {path}: {sorted(missing)}')
    columns = [0] + [i for i, name in enumerate(header, 1) if name in selected]
    return pd.read_csv(path, usecols=columns, index_col=0).loc[:, genes]


def validate_output_names(names):
    if len(names) == 0 or any((not isinstance(name, str) or not name or name in {'.', '..'} or any((c in name for c in '/\\\x00\n\r\t')) for name in names)):
        raise ValueError('Feature IDs must be nonempty safe filenames')
    if len(set(names)) != len(names):
        raise ValueError('Feature IDs must be unique')


def add_raw_arguments(parser, legacy_pixel_size=False):
    parser.add_argument('--image', default='he-raw.png')
    parser.add_argument('--rna-counts', default='cnts.csv')
    parser.add_argument('--rna-locations', default='locs-raw.csv')
    parser.add_argument('--radius-raw', default='radius-raw.txt')
    parser.add_argument('--pixel-size-raw', default='pixel-size-raw.txt')
    if legacy_pixel_size:
        group = parser.add_mutually_exclusive_group()
        group.add_argument('--pixel-size', type=float, help='Processed-image micrometers per pixel; output spacing is 16 times this value')
        group.add_argument('--pixel-size-file', help='File containing target output spacing in micrometers')
    else:
        parser.add_argument('--pixel-size-file', '--pixel-size', dest='pixel_size_file', default='pixel-size.txt', help='File containing target output spacing in micrometers')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stage_raw(prefix, output, *, image='he-raw.png', counts='cnts.csv', locations='locs-raw.csv', radius='radius-raw.txt', pixel_size_raw='pixel-size-raw.txt', pixel_size='pixel-size.txt', target_spacing=None):
    import math
    output = Path(output)
    source = {key: input_path(prefix, value) for key, value in dict(image=image, counts=counts, locations=locations, radius=radius, pixel_size_raw=pixel_size_raw, pixel_size=pixel_size).items()}
    if target_spacing is not None:
        source.pop('pixel_size')
    scalars = {key: float(source[key].read_text()) for key in ['radius', 'pixel_size_raw']}
    scalars['pixel_size'] = float(target_spacing) if target_spacing is not None else float(source['pixel_size'].read_text())
    if any(not math.isfinite(v) or v <= 0 for v in scalars.values()):
        raise ValueError('Radius and pixel sizes must be finite and positive')
    suffix = source['image'].suffix.lower()
    suffix = {'.jpeg': '.jpg', '.tif': '.tiff'}.get(suffix, suffix)
    if suffix not in {'.png', '.jpg', '.tiff'}:
        raise ValueError('H&E image must be PNG, JPEG, or TIFF')
    record = {'inputs': {k: {'path': str(v), 'sha256': digest(v)} for k, v in source.items()}, 'target_output_spacing_um': scalars['pixel_size'], 'image_pixel_size_um': scalars['pixel_size'] / 16, 'feature_stride_pixels': 16}
    names = dict(image='he-raw' + suffix, counts='cnts.csv', locations='locs-raw.csv', radius='radius-raw.txt', pixel_size_raw='pixel-size-raw.txt', pixel_size='output-pixel-size.txt')
    output.mkdir(parents=True, exist_ok=True)
    for key, name in names.items():
        if key in source:
            shutil.copy2(source[key], output / name)
    (output / 'output-pixel-size.txt').write_text(str(scalars['pixel_size']) + '\n')
    (output / 'pixel-size.txt').write_text(str(record['image_pixel_size_um']) + '\n')
    (output / 'input_manifest.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare custom raw files on the requested output grid; no count splitting or training')
    parser.add_argument('prefix', nargs='?', default='.')
    parser.add_argument('--output-dir', required=True)
    add_raw_arguments(parser)
    for modality in ['protein', 'metabolite', 'atac', 'isoform', 'apa']:
        parser.add_argument(f'--{modality}-counts')
        parser.add_argument(f'--{modality}-locations')
    args = parser.parse_args(argv)
    out = Path(args.output_dir).expanduser().resolve()
    if out.exists():
        parser.error('Output directory exists; choose a new directory')
    extra = {}
    for modality in ['protein', 'metabolite', 'atac', 'isoform', 'apa']:
        counts = getattr(args, modality + '_counts')
        locations = getattr(args, modality + '_locations')
        if bool(counts) != bool(locations):
            parser.error(f'Provide both --{modality}-counts and --{modality}-locations')
        if counts:
            extra[modality] = (input_path(args.prefix, counts), input_path(args.prefix, locations))
    record = stage_raw(args.prefix, out, image=args.image, counts=args.rna_counts, locations=args.rna_locations, radius=args.radius_raw, pixel_size_raw=args.pixel_size_raw, pixel_size=args.pixel_size_file)
    code = Path(__file__).resolve().parent
    for script, flags in [('check_inputs.py', ['--raw']), ('rescale.py', ['--image', '--locs', '--radius']), ('preprocess.py', ['--image'])]:
        subprocess.run([sys.executable, str(code / script), str(out) + '/', *flags], check=True)
    import numpy as np
    import pandas as pd
    scale = float((out / 'pixel-size-raw.txt').read_text()) / record['image_pixel_size_um']
    shutil.copy2(out / 'locs.csv', out / 'locs_RNA.csv')
    for modality, (counts, locations) in extra.items():
        table = pd.read_csv(counts, index_col=0)
        locs = pd.read_csv(locations, index_col=0)
        if not table.index.is_unique or not locs.index.is_unique or not table.index.equals(locs.index):
            raise ValueError(f'{modality}: count and location IDs/order must match')
        values = table.to_numpy(dtype=float)
        if not table.size or not table.columns.is_unique or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f'{modality}: counts must be finite and nonnegative with unique feature IDs')
        if not np.isfinite(locs[['x', 'y']].to_numpy(dtype=float)).all():
            raise ValueError(f'{modality}: coordinates must be finite')
        locs[['x', 'y']] = (locs[['x', 'y']] * scale).round().astype(int)
        stem = 'proteins' if modality == 'protein' else modality
        shutil.copy2(counts, out / f'{stem}.csv')
        locs.to_csv(out / f'locs_{stem}.csv')
        record['inputs'][modality] = {key: {'path': str(path), 'sha256': digest(path)} for key, path in [('counts', counts), ('locations', locations)]}
    record['status'] = 'complete'
    (out / 'input_manifest.json').write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
