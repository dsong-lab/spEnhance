from pathlib import Path
import json, pickle, time
import numpy as np, torch
from spenhance_isoform_data import digest, write, validate_meta
from spenhance_isoform_training import load_model, sources, seed
from spenhance_isoform_graph import build_grid_edge_index
from spenhance_isoform_hierarchy import group_sum
from spenhance_model import batch_edge_index
from spenhance_data import pad_sliding

def compatible(model, meta, checkpoint):
    validate_meta(meta)
    if model.parents.cpu().tolist() != meta['parent_index'] or [h.linear.out_features for h in model.output] != meta['group_sizes'] or model.gene.ori_radius != meta['radius']:
        raise ValueError('Checkpoint and feature/gene metadata differ')
    old = checkpoint.get('isoform_metadata')
    if old:
        for key in ['names', 'parents', 'parent_index', 'group_sizes', 'radius', 'mask_size', 'features']:
            if old.get(key) != meta.get(key):
                raise ValueError('Checkpoint ' + key + ' order/identity mismatch')
    else:
        raise ValueError('Checkpoint lacks feature IDs: migrate it with an explicit verified cache first')

def predict(a):
    seed(a.seed)
    m, c = load_model(a.checkpoint)
    out = Path(a.output_dir)
    if a.cache:
        cache = Path(a.cache)
        meta = json.load(open(cache / 'metadata.json'))
        file = cache / 'histology.npy'
        z = json.load(open(cache / 'SHA256.json'))
        if digest(cache / 'metadata.json') != z['metadata.json'] or digest(file) != z['histology.npy']:
            raise ValueError('Inference cache checksum mismatch')
    else:
        if not a.histology_npy:
            raise ValueError('Provide --cache or --histology-npy')
        file = Path(a.histology_npy)
        meta = json.load(open(a.metadata)) if a.metadata else c.get('isoform_metadata')
        if not meta:
            raise ValueError('Feature/gene metadata required')
    compatible(m, meta, c)
    f = np.load(file, mmap_mode='r')
    h, w, n = f.shape
    if n != m.gene.conv1.conv.in_channels:
        raise ValueError('Histology channel count differs from checkpoint')
    tile = a.tile_size or min(h, w) // 5
    stride = a.stride or tile // 2
    if tile < 2 or stride < 1 or tile > min(h, w) or (stride > tile):
        raise ValueError('Invalid sliding geometry; select an explicit tile >=2 fitting the feature map')
    config = dict(checkpoint_sha256=digest(a.checkpoint), histology_sha256=digest(file), feature_metadata=meta, source_sha256=sources(), tile=tile, stride=stride, batch_size=a.inference_batch_size, device=a.device, seed=a.seed, exposure=1, product_before_overlap=True)
    if a.graph_cache:
        if not a.graph_cache_sha256 or digest(a.graph_cache) != a.graph_cache_sha256:
            raise ValueError('External graph cache requires an exact explicit --graph-cache-sha256')
    config['graph_cache_sha256'] = digest(a.graph_cache) if a.graph_cache else None
    if (out / 'inference_config.json').exists():
        if not a.resume:
            raise FileExistsError('Output exists; explicit --resume required')
        if json.load(open(out / 'inference_config.json')) != config:
            raise ValueError('Resume inference source/input/config changed')
        if (out / 'COMPLETE').exists():
            hs = json.load(open(out / 'prediction_sha256.json'))
            if set(hs) != set(meta['names']):
                raise ValueError('Completed prediction manifest has missing or extra feature IDs')
            if not all((digest(out / 'cnts-super' / (k + '.pickle')) == v for k, v in hs.items())):
                raise ValueError('Completed output checksum mismatch')
            print('Verified completed inference', out, flush=True)
            return
    elif out.exists():
        raise FileExistsError('New inference output required')
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'inference_config.json', config)
    dest = out / 'cnts-super'
    dest.mkdir(exist_ok=True)
    if a.graph_cache:
        if not a.graph_cache_sha256 or digest(a.graph_cache) != a.graph_cache_sha256:
            raise ValueError('External graph cache requires an exact explicit --graph-cache-sha256')
        edges = np.load(a.graph_cache)
        if edges.dtype != np.int64 or edges.ndim != 2 or edges.shape[0] != 2 or (edges.size == 0) or (edges.min() < 0) or (edges.max() >= tile * tile):
            raise ValueError('Invalid graph cache')
        base = torch.from_numpy(edges)
    else:
        base = build_grid_edge_index(tile, tile)
    m.to(a.device).eval()
    padded = pad_sliding(f, tile, stride)
    ph, pw = padded.shape[:2]
    coords = [(i, j) for i in range(0, ph - tile + 1, stride) for j in range(0, pw - tile + 1, stride)]
    acc = np.lib.format.open_memmap(out / 'working.npy', mode='w+', dtype='float32', shape=(ph, pw, len(meta['names'])))
    acc[:] = 0
    weights = np.zeros((ph, pw), np.float32)
    maxerr = 0.0
    start = time.time()
    if a.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    with torch.no_grad():
        for k in range(0, len(coords), a.inference_batch_size):
            cc = coords[k:k + a.inference_batch_size]
            x = torch.tensor(np.stack([padded[i:i + tile, j:j + tile].reshape(-1, n) for i, j in cc]), dtype=torch.float32, device=a.device)
            edges = batch_edge_index(base, len(cc), tile * tile).to(a.device)
            iso, G, u = m.nodes(x, edges)
            rec = group_sum(iso.reshape(-1, iso.shape[-1]), m.parents, len(m.sizes)).reshape_as(G)
            maxerr = max(maxerr, (rec - G).abs().max().item())
            assert torch.allclose(rec, G, rtol=3e-06, atol=3e-06)
            result = (iso / meta['mask_size']).reshape(len(cc), tile, tile, -1).cpu().numpy()
            for t, (i, j) in enumerate(cc):
                acc[i:i + tile, j:j + tile] += result[t]
                weights[i:i + tile, j:j + tile] += 1
            del x, edges, iso, G, u, rec, result
            if k % 20 == 0:
                print('inference windows', k, len(coords), flush=True)
    if not (weights[:h, :w] > 0).all():
        raise ValueError('Uncovered pixels in original sliding geometry')
    weights[weights == 0] = 1
    for i in range(0, ph, 16):
        acc[i:i + 16] /= weights[i:i + 16, :, None]
    hashes = {}
    for j, name in enumerate(meta['names']):
        x = np.asarray(acc[:h, :w, j])
        assert np.isfinite(x).all() and (x >= 0).all()
        b = pickle.dumps(x)
        (dest / (name + '.pickle')).write_bytes(b)
        hashes[name] = __import__('hashlib').sha256(b).hexdigest()
    acc.flush()
    del acc
    (out / 'working.npy').unlink()
    if a.device.startswith('cuda'):
        torch.cuda.synchronize()
    write(out / 'prediction_sha256.json', hashes)
    write(out / 'feature_metadata.json', meta)
    write(out / 'inference.json', dict(checkpoint_sha256=config['checkpoint_sha256'], shape=[h, w, len(meta['names'])], tile=tile, stride=stride, batch_size=a.inference_batch_size, windows=len(coords), gene_conservation_max_abs=maxerr, seconds=time.time() - start, peak_gpu_allocated=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None, product_before_overlap=True, exposure=1, truth_read=False, graph_cache_sha256=digest(a.graph_cache) if a.graph_cache else None))
    (out / 'COMPLETE').write_text('complete\n')
