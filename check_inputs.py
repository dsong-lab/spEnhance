import argparse
import json
from pathlib import Path
from spenhance_inputs import input_path
import numpy as np
from PIL import Image
from utils import get_disk_mask, load_csv

def check_raw(prefix):
    import csv
    p = Path(prefix).resolve()
    with (p / 'cnts.csv').open(newline='') as f:
        header = next(csv.reader(f))[1:]
    assert len(header) == len(set(header)), 'Duplicate raw gene IDs'
    tr = load_csv(str(p / 'cnts.csv'))
    locs = load_csv(str(p / 'locs-raw.csv'))
    assert tr.index.is_unique and locs.index.is_unique and tr.index.equals(locs.index), 'Raw count/location IDs or order differ'
    assert len(tr) > 0 and len(tr.columns) > 0, 'Empty counts'
    values = tr.to_numpy()
    assert np.isfinite(values).all() and (values >= 0).all() and np.equal(values, np.floor(values)).all(), 'countsplit requires nonnegative integer counts'
    assert np.isfinite(locs[['x', 'y']].to_numpy()).all(), 'Invalid raw coordinates'
    for n in ['radius-raw.txt', 'pixel-size-raw.txt', 'pixel-size.txt']:
        v = float((p / n).read_text())
        assert np.isfinite(v) and v > 0, 'Invalid ' + n
    return {'prefix': str(p), 'spots': len(tr), 'genes': len(tr.columns), 'counts_and_location_ids_match': True}

def check(prefix, train='cnts_train_seed_1.csv', val='cnts_val_seed_1.csv', features='vit,uni,combined', celltype=False, *, locations=None, image='he.jpg', embeddings=None, radius='radius.txt', groups='gene-names-group.txt', celltype_targets='proportion_celltype.csv', celltype_names='cell-type-names.txt'):
    from spenhance_rna import get_data, parse_feature_names
    from spenhance_data import spEnhanceSpotDataset as SpotDataset
    p = Path(prefix).resolve()
    location_file = locations or ('locs_celltype.csv' if celltype else 'locs.csv')
    raw_locs = load_csv(input_path(p, location_file))
    assert raw_locs.index.is_unique and np.isfinite(raw_locs[['x', 'y']].to_numpy()).all(), 'Invalid location IDs/coordinates'
    if celltype:
        from spenhance_celltype import get_data as get_celltype_data
        x, tr, locs = get_celltype_data(str(p) + '/', counts_name=celltype_targets, locs_name=location_file, names_file=celltype_names, embedding_name=embeddings or 'embeddings-hist-merged.pickle', image_name=image)
        va = tr
        sizes = [len(tr.columns)]
    else:
        x, tr, va, locs, sizes = get_data(str(p) + '/', train, val, parse_feature_names(features), locs_name=location_file, image_name=image, embedding_name=embeddings or 'embeddings-combined.pickle', group_name=groups)
    assert tr.index.is_unique and tr.columns.is_unique, 'Duplicate spot/gene IDs'
    assert tr.index.equals(va.index), 'Train/validation spot IDs or order differ'
    assert tr.index.equals(raw_locs.index), 'Count/location IDs or order differ'
    assert len(tr) >= (16 if celltype else 1), 'The batch configuration requires >=16 cell-type spots or >=1 RNA spot'
    with Image.open(input_path(p, image)) as im:
        assert (im.height, im.width) == tuple(np.array(x.shape[:2]) * 16), 'Image and feature grids must have a 16-pixel spacing ratio'
    assert min(x.shape[:2]) >= 10, 'GitHub inference tile=min(H,W)//5 and stride=tile//2 require both dimensions >=10'
    assert all((v > 0 for v in sizes)), 'Empty gene group'
    assert np.isfinite(x).all(), 'Embedding has nonfinite values'
    for a in [tr.to_numpy(), va.to_numpy()]:
        assert np.isfinite(a).all() and (a >= 0).all(), 'Invalid counts'
    radius_text = input_path(p, radius).read_text().strip()
    radius = int(radius_text)
    assert radius > 0
    shape = np.array(get_disk_mask(radius / 16).shape)
    assert min(shape) >= 2, 'Training graph needs at least a 2x2 patch'
    low = shape // 2
    high = shape - low
    assert ((locs - low >= 0) & (locs + high <= np.array(x.shape[:2]))).all(), 'Spot patch crosses feature boundary; explicit data filtering is required'
    for g in tr.columns:
        assert g and '/' not in g and ('\\' not in g) and (g not in ('.', '..')), 'Gene name cannot be a file path'
    if (p / 'mask-small.png').exists():
        with Image.open(p / 'mask-small.png') as im:
            assert (im.height, im.width) == x.shape[:2], 'Mask and embedding shapes differ'
    ds = SpotDataset(x, tr.to_numpy().astype(np.float32), locs, radius / 16)
    return {'prefix': str(p), 'train': train, 'validation': val, 'features': features, 'feature_shape': list(x.shape), 'spots': len(tr), 'genes': len(tr.columns), 'group_sizes': sizes, 'radius': radius, 'patch_shape': shape.tolist(), 'dataset_shape': list(ds.x.shape), 'finite': True}
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('prefix')
    ap.add_argument('--train', default='cnts_train_seed_1.csv')
    ap.add_argument('--val', default='cnts_val_seed_1.csv')
    ap.add_argument('--features', default='vit,uni,combined')
    ap.add_argument('--celltype', action='store_true')
    ap.add_argument('--raw', action='store_true')
    ap.add_argument('--locations', '--rna-locations', '--celltype-locations')
    ap.add_argument('--image', default='he.jpg')
    ap.add_argument('--embeddings')
    ap.add_argument('--radius', default='radius.txt')
    ap.add_argument('--rna-groups', default='gene-names-group.txt')
    ap.add_argument('--celltype-targets', default='proportion_celltype.csv')
    ap.add_argument('--celltype-names', default='cell-type-names.txt')
    a = ap.parse_args()
    report = check_raw(a.prefix) if a.raw else check(a.prefix, a.train, a.val, a.features, a.celltype, locations=a.locations, image=a.image, embeddings=a.embeddings, radius=a.radius, groups=a.rna_groups, celltype_targets=a.celltype_targets, celltype_names=a.celltype_names)
    name = 'raw-input-check.json' if a.raw else 'celltype-input-check.json' if a.celltype else 'input-check.json'
    (Path(a.prefix) / name).write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
