from pathlib import Path
from spenhance_inputs import input_path as resolve_input_path
import csv
import json
import re
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from spenhance_data import spEnhanceSpotDataset
from spenhance_rna import flatten, group_sizes, parse_feature_names, preprocess_cnts
from utils import load_csv, load_pickle, get_disk_mask

def safe_name(name):
    result = re.sub('[^A-Za-z0-9_]+', '_', str(name).strip().lower()).strip('_')
    if not result:
        raise ValueError('Modality/run name must contain letters or digits')
    return result

def input_path(prefix, name):
    path = resolve_input_path(prefix, name)
    if not path.is_file():
        raise FileNotFoundError(f'Required spEnhance input missing: {path}')
    return path.resolve()

def load_groups(path):
    groups = json.loads(Path(path).read_text())
    if not isinstance(groups, list) or not groups or any((not isinstance(g, list) or not g for g in groups)):
        raise ValueError(f'{path}: groups must be a nonempty JSON list of nonempty lists')
    names = flatten(groups)
    if any((not isinstance(n, str) or not n or n in {'.', '..'} or ('/' in n) or ('\\' in n) for n in names)):
        raise ValueError(f'{path}: feature names must be nonempty safe filenames')
    if len(set(names)) != len(names):
        raise ValueError(f'{path}: duplicate feature/group assignment')
    return (names, group_sizes(groups))

def validate_tables(train, val, label):
    for name, table in (('train', train), ('validation', val)):
        if table.empty or not table.index.is_unique or (not table.columns.is_unique):
            raise ValueError(f'{label} {name}: empty table or duplicate spot/feature IDs')
        try:
            finite = np.isfinite(table.to_numpy(dtype=np.float32)).all()
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{label} {name}: measurements must be numeric') from exc
        if not finite:
            raise ValueError(f'{label} {name}: measurements must be finite')
    if not train.index.equals(val.index):
        raise ValueError(f'{label} train/validation must have identical spot IDs and order')
    if not train.columns.equals(val.columns):
        raise ValueError(f'{label} train/validation must have identical feature order')

def load_measurements(train_path, val_path, names, label):
    if Path(train_path).resolve() == Path(val_path).resolve():
        raise ValueError(f'{label}: training and held-out validation files must differ')
    for path in (train_path, val_path):
        with Path(path).open(newline='') as stream:
            header = next(csv.reader(stream), [])
        if len(header) < 2 or len(set(header[1:])) != len(header[1:]):
            raise ValueError(f'{label}: empty or duplicate measurement column names in {path}')
    train, val = (load_csv(train_path), load_csv(val_path))
    for table in (train, val):
        if not table.columns.is_unique:
            raise ValueError(f'{label}: duplicate columns')
        missing = set(names) - set(table.columns)
        if missing:
            raise ValueError(f'{label}: missing grouped features {sorted(missing)[:5]}')
    train, val = (preprocess_cnts(train, names), preprocess_cnts(val, names))
    validate_tables(train, val, label)
    return (train, val)

def load_embeddings(path, feature_names):
    arrays = load_pickle(path)
    if not isinstance(arrays, dict):
        raise ValueError('Embedding pickle must map feature names to C x H x W arrays')
    selected = []
    for name in feature_names:
        if name not in arrays:
            raise ValueError(f'{path}: missing feature key {name}')
        array = np.asarray(arrays[name])
        if array.ndim != 3 or min(array.shape) < 1 or array.dtype.kind != 'f':
            raise ValueError(f'{name}: expected floating point C x H x W features')
        if not np.isfinite(array).all():
            raise ValueError(f'{name}: features contain nonfinite values')
        if selected and array.shape[1:] != selected[0].shape[1:]:
            raise ValueError('Selected feature grids must have matching spatial dimensions')
        selected.append(array)
    return np.concatenate(selected).transpose(1, 2, 0)

def load_locs(path, spot_ids, image_path, target_shape):
    table = load_csv(path)
    if not table.index.is_unique or not {'x', 'y'}.issubset(table.columns):
        raise ValueError(f'{path}: unique spot IDs and x/y columns are required')
    missing = spot_ids.difference(table.index)
    if len(missing):
        raise ValueError(f'{path}: missing coordinates for spots {list(missing[:5])}')
    locs = table.loc[spot_ids, ['y', 'x']].to_numpy(dtype=float)
    if not np.isfinite(locs).all():
        raise ValueError(f'{path}: coordinates must be finite image-pixel x/y values')
    with Image.open(image_path) as image:
        shape = np.array([image.height, image.width])
    if (locs < 0).any() or (locs >= shape).any():
        raise ValueError(f'{path}: coordinates are outside he.jpg image-pixel bounds')
    factor = shape // np.array(target_shape)
    if (factor < 1).any():
        raise ValueError('Feature grid cannot be larger than he.jpg')
    return (locs / factor).round().astype(int)

def validate_geometry(embs, locs, n_spots, radius, label):
    locs = np.asarray(locs)
    if locs.shape != (n_spots, 2):
        raise ValueError(f'{label}: expected {n_spots} x 2 coordinates, got {locs.shape}')
    if not np.isfinite(locs).all() or not np.array_equal(locs, locs.astype(int)):
        raise ValueError(f'{label}: API coordinates must be integer feature-grid (y, x)')
    mask = get_disk_mask(radius)
    shape = np.array(mask.shape)
    lo, hi = (locs - shape // 2, locs + shape - shape // 2)
    if (lo < 0).any() or (hi > np.array(embs.shape[:2])).any():
        raise ValueError(f'{label}: full spot patches must fit in the feature grid; check coordinate units/radius')

class spEnhancePairedDataset(Dataset):

    def __init__(self, rna, modality):
        if len(rna) != len(modality) or not np.array_equal(rna.locs, modality.locs):
            raise ValueError('Paired sampling requires identical coordinates and row order')
        self.rna, self.modality = (rna, modality)
        self.mask = rna.mask

    def __len__(self):
        return len(self.rna)

    def __getitem__(self, index):
        x, rna = self.rna[index]
        return (x, rna, self.modality.y[index])

def fit_minmax(values):
    values_min = values.min(0).astype(np.float32)
    values_max = values.max(0).astype(np.float32)
    return (values_min, values_max)

def apply_minmax(values, values_min, values_max):
    values = values.copy().astype(np.float32)
    values -= values_min
    values /= values_max - values_min + 1e-12
    return values

def normalize_matrix(train, val, val_normalization):
    train = train.copy().astype(np.float32)
    val = val.copy().astype(np.float32)
    train_min, train_max = fit_minmax(train)
    if val_normalization == 'separate':
        val_min, val_max = fit_minmax(val)
    elif val_normalization == 'train':
        val_min, val_max = (train_min, train_max)
    else:
        raise ValueError("val_normalization must be 'separate' or 'train'.")
    return (apply_minmax(train, train_min, train_max), apply_minmax(val, val_min, val_max), train_min, train_max)

def normalize(embs, cnts_train, cnts_val, protein_train, protein_val, val_normalization):
    embs = embs.copy()
    embs_mean = np.nanmean(embs, (0, 1))
    embs_std = np.nanstd(embs, (0, 1))
    embs -= embs_mean
    embs /= embs_std + 1e-12
    cnts_train, cnts_val, cnts_train_min, cnts_train_max = normalize_matrix(cnts_train, cnts_val, val_normalization)
    protein_train, protein_val, protein_train_min, protein_train_max = normalize_matrix(protein_train, protein_val, val_normalization)
    return (embs, cnts_train, (cnts_train_min, cnts_train_max), cnts_val, protein_train, (protein_train_min, protein_train_max), protein_val)
