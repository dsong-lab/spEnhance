from pathlib import Path
import csv, hashlib, json, os, sys, shutil
import numpy as np

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(16 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def write(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(p.suffix + '.tmp')
    q.write_text(json.dumps(value, indent=2, allow_nan=False))
    q.replace(p)

def forbid_truth():

    def guard(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
            s = os.fsdecode(args[0]).lower()
            if '/truth/' in s or '/data/truth/' in s:
                raise PermissionError('Truth is forbidden in the isoform/APA training/inference pipeline: ' + s)
    sys.addaudithook(guard)

def safe_ids(values, label):
    if not values or len(values) != len(set(values)):
        raise ValueError(label + ' must be nonempty and unique')
    for v in values:
        if not isinstance(v, str) or not v or v in ['.', '..'] or any((c in v for c in ['/', '\\', '\x00', '\n', '\r', '\t'])):
            raise ValueError('Unsafe ' + label + ': ' + repr(v))

def validate_counts(x, label):
    if x.ndim != 2 or not np.isfinite(x).all() or np.any(x < 0) or np.any(x != np.floor(x)):
        raise ValueError(label + ' must be a finite nonnegative integer-valued spot x feature count matrix; continuous APA intensity is not Poisson count supervision')

def validate_meta(m):
    for k in ['names', 'parents', 'parent_index', 'group_sizes', 'radius', 'mask_size']:
        if k not in m:
            raise ValueError('Missing metadata field ' + k)
    safe_ids(m['names'], 'feature IDs')
    safe_ids(m['parents'], 'gene IDs')
    pi = np.asarray(m['parent_index'])
    gs = np.asarray(m['group_sizes'])
    if len(pi) != len(m['names']) or not np.issubdtype(pi.dtype, np.integer) or set(pi.tolist()) != set(range(len(m['parents']))):
        raise ValueError('Incomplete parent mapping')
    if not len(gs) or np.any(gs <= 0) or np.any(gs != gs.astype(int)) or (sum(gs) != len(pi)):
        raise ValueError('Invalid independent output head group sizes')
    if 'groups' in m and [x for g in m['groups'] for x in g] != m['names']:
        raise ValueError('Group feature order mismatch')
    from utils import get_disk_mask
    mask = get_disk_mask(float(m['radius']) / 16).reshape(-1).astype(bool)
    if mask.sum() != m['mask_size'] or m['radius'] <= 0:
        raise ValueError('radius/mask_size inconsistent with frozen spEnhanceIsoform geometry')
    return mask

def load_cache(root, verify=True):
    c = Path(root).resolve()
    m = json.load(open(c / 'metadata.json'))
    mask = validate_meta(m)
    if verify:
        z = json.load(open(c / 'SHA256.json'))
        for n in ['metadata.json', 'patches.npy', 'train.npy', 'val.npy', 'histology.npy']:
            if n not in z or digest(c / n) != z[n]:
                raise ValueError('Prepared-cache checksum mismatch: ' + n)
    tr = np.load(c / 'train.npy')
    va = np.load(c / 'val.npy')
    x = np.load(c / 'patches.npy', mmap_mode='r')
    f = np.load(c / 'histology.npy', mmap_mode='r')
    validate_counts(tr, 'TRAIN')
    validate_counts(va, 'VAL')
    if tr.shape != va.shape or tr.shape != (len(x), len(m['names'])) or x.ndim != 3 or (x.shape[1] != len(mask)) or (f.ndim != 3) or (f.shape[-1] != x.shape[-1]):
        raise ValueError('Count/patch/histology shape mismatch')
    if not tr.sum() > 0 or not va.sum() > 0:
        raise ValueError('TRAIN and VAL must each contain observations for validation-based model selection')
    if len(m.get('spot_ids', range(len(tr)))) != len(tr):
        raise ValueError('Spot ID count mismatch')
    return (m, x, tr, va)

def prepare(a):
    import pandas as pd
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    d = Path(a.input_dir).expanduser().resolve()
    out = Path(a.output_dir).resolve()
    if out.exists():
        raise FileExistsError('New prepared output required: ' + str(out))
    sources = {}

    def source(p):
        from spenhance_inputs import input_path
        p = input_path(d, p)
        if not p.is_file():
            raise FileNotFoundError(p)
        sources[str(p)] = digest(p)
        return p

    def table(path):
        path = source(path)
        with path.open(newline='') as f:
            header = next(csv.reader(f))[1:]
        safe_ids(header, 'count table columns')
        t = pd.read_csv(path, index_col=0, dtype=str)
        t.index = t.index.astype(str)
        safe_ids(t.index.tolist(), 'spot IDs')
        return t
    if source(a.train_name).resolve() == source(a.val_name).resolve():
        raise ValueError('TRAIN and VAL must use different source files')
    tr = table(a.train_name)
    va = table(a.val_name)
    if tr.index.tolist() != va.index.tolist():
        raise ValueError('TRAIN/VAL spot IDs and order must match exactly')
    if tr.columns.tolist() != va.columns.tolist():
        raise ValueError('TRAIN/VAL feature names/order must match exactly')
    groups = json.load(open(source(a.groups)))
    if not isinstance(groups, list) or not groups or any((not isinstance(g, list) or not g for g in groups)):
        raise ValueError('Groups must be a JSON list of nonempty feature lists')
    names = [n for group in groups for n in group]
    safe_ids(names, 'grouped feature IDs')
    if any((n not in tr.columns for n in names)):
        raise ValueError('Grouped features missing from count CSV')
    if a.mapping:
        mp = source(a.mapping)
        sep = '\t' if mp.suffix.lower() in ['.tsv', '.txt'] else ','
        tab = pd.read_csv(mp, sep=sep, dtype=str, keep_default_na=False)
        if not {'feature_id', 'gene_id'} <= set(tab):
            raise ValueError('Mapping requires feature_id,gene_id columns')
        safe_ids(tab.feature_id.tolist(), 'mapping feature IDs')
        mapping = dict(zip(tab.feature_id, tab.gene_id))
        policy = 'explicit feature_id to gene_id table'
    elif a.feature_type == 'apa' and a.apa_gene_from_prefix:
        mapping = {}
        for n in names:
            g, sep, tail = n.partition(':')
            if not sep or not g or (not tail):
                raise ValueError('APA prefix mapping requires GENE:OPAQUE_SITE_ID; provide explicit --mapping otherwise')
            mapping[n] = g
        policy = 'explicit opt-in: prefix before first colon; suffix opaque, not genome-validated'
    else:
        raise ValueError('Provide --mapping (feature_id,gene_id); APA can explicitly opt into --apa-gene-from-prefix')
    if any((n not in mapping or not mapping[n] for n in names)):
        raise ValueError('Every selected feature needs exactly one nonempty parent gene')
    parents = list(dict.fromkeys((mapping[n] for n in names)))
    safe_ids(parents, 'gene IDs')
    pi = [parents.index(mapping[n]) for n in names]
    train = tr.loc[:, names].to_numpy(np.float32)
    val = va.loc[:, names].to_numpy(np.float32)
    validate_counts(train, 'TRAIN')
    validate_counts(val, 'VAL')
    if not train.sum() > 0 or not val.sum() > 0:
        raise ValueError('Empty TRAIN or VAL supervision')
    if a.histology_npy:
        fp = source(a.histology_npy)
        raw = np.load(fp, mmap_mode='r')
        feature_kind = 'HWC npy, no normalization'
    else:
        import pickle
        fp = source(a.embedding_name)
        with fp.open('rb') as f:
            emb = pickle.load(f)
        selected = a.features.split(',')
        if not selected or any((k not in emb for k in selected)):
            raise ValueError('Requested feature keys missing from embedding file')
        raw = np.concatenate([emb[k] for k in selected]).transpose(1, 2, 0)
        feature_kind = 'original CHW concatenation -> HWC; no normalization'
    if raw.ndim != 3 or not np.issubdtype(raw.dtype, np.floating) or (not np.isfinite(raw).all()):
        raise ValueError('Expected finite floating HWC histology features')
    image = source(a.image_name)
    with Image.open(image) as img:
        factor = np.array([img.height, img.width]) // np.array(raw.shape[:2])
    if np.any(factor != 16):
        raise ValueError('Frozen spEnhanceIsoform radius/coordinate contract requires a 16-pixel histology grid; do not silently change resolution')
    loc = table(a.locs_name)
    if loc.index.tolist() != tr.index.tolist() or not {'x', 'y'} <= set(loc):
        raise ValueError('locs must contain x,y and identical spot IDs/order')
    xy = (loc[['y', 'x']].to_numpy(float) / factor).round().astype(int)
    radius = float(source(a.radius_name).read_text().strip())
    rc = int(radius / 16)
    from utils import get_disk_mask
    mask = get_disk_mask(radius / 16)
    side = 2 * rc + 1
    if radius <= 0 or mask.shape != (side, side):
        raise ValueError('Unsupported radius')
    if np.any(xy - rc < 0) or np.any(xy + rc >= np.array(raw.shape[:2])):
        raise ValueError('Spot patch crosses histology boundary; provide compatible prepared geometry')
    tissue = np.asarray(Image.open(source(a.tissue_mask_name))) > 0
    if tissue.shape[:2] != raw.shape[:2]:
        raise ValueError('Tissue mask shape must match histology feature grid')
    out.mkdir(parents=True, exist_ok=False)
    if a.histology_npy:
        shutil.copy2(fp, out / 'histology.npy')
    else:
        np.save(out / 'histology.npy', raw)
    patches = np.lib.format.open_memmap(out / 'patches.npy', mode='w+', dtype=raw.dtype, shape=(len(xy), side * side, raw.shape[-1]))
    for i, (y, x) in enumerate(xy):
        patches[i] = raw[y - rc:y + rc + 1, x - rc:x + rc + 1].reshape(-1, raw.shape[-1])
    patches.flush()
    del patches
    for n, v in [('train', train), ('val', val), ('locs', xy), ('mask', mask), ('tissue_mask', tissue)]:
        np.save(out / (n + '.npy'), v)
    m = dict(names=names, groups=groups, group_sizes=list(map(len, groups)), parents=parents, parent_index=pi, spot_ids=tr.index.tolist(), radius=radius, mask_size=int(mask.sum()), shape=list(raw.shape), features=a.features.split(','), feature_dtype=str(raw.dtype), coordinate_factor=factor.tolist(), feature_type=a.feature_type, mapping_policy=policy, preprocessing=feature_kind, source_sha256=sources, truth_used=False, excluded_count_columns=[n for n in tr.columns if n not in names])
    validate_meta(m)
    write(out / 'metadata.json', m)
    write(out / 'SHA256.json', {p.name: digest(p) for p in out.iterdir() if p.is_file()})
    print('Prepared', len(names), 'features,', len(parents), 'genes;', a.feature_type, flush=True)
