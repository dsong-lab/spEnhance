import argparse
import multiprocessing
import os
from spenhance_inputs import flatten, group_sizes, input_path, load_group_info, validate_output_names
import numpy as np
import torch
from tqdm import tqdm
from spenhance_data import spEnhanceSpotDataset, get_locs, pad_sliding
from spenhance_model import spEnhance
from spenhance_training import load_rna_model as train_load_model
from spenhance_uq import add_uq_arguments, check_uq_options, run_uq
from utils import load_csv, load_pickle, read_string, save_pickle
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
torch.use_deterministic_algorithms(True)

def preprocess_cnts(cnts, gene_names):
    cnts = cnts.iloc[:, cnts.var().to_numpy().argsort()[::-1]]
    cnts = cnts[gene_names]
    return cnts

def parse_feature_names(feature_names_raw):
    feature_names = [name.strip() for name in feature_names_raw.split(',') if name.strip()]
    valid = {'vit', 'uni', 'combined'}
    invalid = [name for name in feature_names if name not in valid]
    if invalid:
        raise ValueError(f'Unsupported features: {invalid}. Valid options are: {sorted(valid)}')
    if not feature_names:
        raise ValueError('At least one feature must be selected.')
    return feature_names

def get_data(prefix, cnts_train_name, cnts_val_name, feature_names, *, locs_name='locs.csv', image_name='he.jpg', embedding_name='embeddings-combined.pickle', group_name='gene-names-group.txt'):
    gene_names, cluster_size = load_group_info(prefix, group_name)
    if input_path(prefix, cnts_train_name) == input_path(prefix, cnts_val_name):
        raise ValueError('Training and validation files must differ')
    cnts_train = preprocess_cnts(load_csv(input_path(prefix, cnts_train_name)), gene_names)
    cnts_val = preprocess_cnts(load_csv(input_path(prefix, cnts_val_name)), gene_names)
    coordinates = load_csv(input_path(prefix, locs_name))
    validate_spots(cnts_train, coordinates)
    validate_spots(cnts_val, coordinates)
    embs = load_embeddings(input_path(prefix, embedding_name), feature_names)
    locs = get_locs(prefix, target_shape=embs.shape[:2], locs_name=locs_name, image_name=image_name)
    return (embs, cnts_train, cnts_val, locs, cluster_size)


def validate_spots(counts, coordinates):
    for table in (counts, coordinates):
        if table.empty or not table.index.is_unique or table.index.hasnans:
            raise ValueError('Input tables must have nonempty unique spot IDs')
    if not counts.index.equals(coordinates.index):
        raise ValueError('RNA TRAIN, VAL and location spot IDs/order must match exactly')
    if not {'x', 'y'}.issubset(coordinates.columns):
        raise ValueError('Location table requires x and y columns')
    if not all(np.isfinite(table.to_numpy(dtype=float)).all() for table in (counts, coordinates[['x', 'y']])):
        raise ValueError('Counts and coordinates must be finite')
    if (counts.to_numpy() < 0).any():
        raise ValueError('RNA counts must be nonnegative')


def load_embeddings(path, feature_names, dtype=None):
    embs = load_pickle(path)
    return np.concatenate([np.asarray(embs[name], dtype=dtype) for name in feature_names]).transpose(1, 2, 0)


def normalize(embs, cnts_train, cnts_val):
    # Embeddings are used as supplied. Only the two count matrices are scaled.
    cnts_train = cnts_train.copy()
    cnts_val = cnts_val.copy()

    def normalize_cnts(cnts):
        cnts_min = cnts.min(0)
        cnts_max = cnts.max(0)
        cnts -= cnts_min
        cnts /= cnts_max - cnts_min + 1e-12
        return (cnts, cnts_min, cnts_max)
    cnts_train, cnts_train_min, cnts_train_max = normalize_cnts(cnts_train)
    cnts_val, cnts_val_min, cnts_val_max = normalize_cnts(cnts_val)
    return (cnts_train, (cnts_train_min, cnts_train_max), cnts_val, (cnts_val_min, cnts_val_max))

def predict_single(model, x, y_range):
    x = torch.tensor(x, device=model.device)
    y = model.forward(x)
    y = y.cpu().detach().numpy()
    y *= y_range[:, 1] - y_range[:, 0]
    y += y_range[:, 0]
    return y

def predict(h, w, img_feature, model_list, names_list, prefix, y_range, patch_size=7, stride=1, batch_size=8, device='cuda'):
    height, width, channels = img_feature.shape
    validate_output_names(names_list)
    num_genes = len(names_list)
    coords = [(i, j) for i in range(0, height - patch_size + 1, stride) for j in range(0, width - patch_size + 1, stride)]
    first_map = None
    for model_idx, model in enumerate(model_list):
        print(f'\nUsing model {model_idx + 1}/{len(model_list)}')
        gene_expr_sum = np.zeros((height, width, num_genes), dtype=np.float32)
        gene_expr_weight = np.zeros((height, width, 1), dtype=np.float32)
        model = model.to(device).eval()
        with torch.no_grad():
            pbar = tqdm(range(0, len(coords), batch_size), desc=f'Model {model_idx + 1}')
            for start in pbar:
                end = min(start + batch_size, len(coords))
                patches = np.stack([img_feature[i:i + patch_size, j:j + patch_size, :].reshape(-1, channels) for i, j in coords[start:end]], axis=0)
                batch = torch.tensor(patches, dtype=torch.float32, device=device)
                pred = model.forward(batch).cpu().detach().numpy()
                pred *= y_range[:, 1] - y_range[:, 0]
                pred += y_range[:, 0]
                pred = pred.reshape(pred.shape[0], patch_size, patch_size, num_genes)
                for local_idx, (i, j) in enumerate(coords[start:end]):
                    gene_expr_sum[i:i + patch_size, j:j + patch_size, :] += pred[local_idx]
                    gene_expr_weight[i:i + patch_size, j:j + patch_size, :] += 1
        gene_expr_weight[gene_expr_weight == 0] = 1
        gene_expr_sum /= gene_expr_weight
        gene_expr_sum = gene_expr_sum[:h, :w, :]
        if model_idx == 0:
            first_map = gene_expr_sum
        del gene_expr_sum
        print('Finished')
    out_dir = os.path.join(prefix, 'Prediction_val_baseline', 'cnts-super')
    os.makedirs(out_dir, exist_ok=True)
    for gene_idx, gene in enumerate(names_list):
        gene_array = first_map[:, :, gene_idx]
        save_pickle(gene_array, f'{out_dir}/{gene}.pickle')
        print(f'{gene}.pickle saved to {out_dir}/{gene}.pickle')

def get_model_kwargs(kwargs):
    return get_model(**kwargs)

def get_model(x_train, y_train, x_val, y_val, locs, radius, ori_radius, cluster_size,
              prefix, batch_size, epochs, lr, graph_model, gat_heads, load_saved=False,
              device='cuda', _datasets=None, locs_val=None, bias=False):
    if _datasets is None:
        dataset = spEnhanceSpotDataset(x_train, y_train, locs, radius)
        val_dataset = spEnhanceSpotDataset(x_val, y_val, locs if locs_val is None else locs_val, radius)
    else:
        dataset, val_dataset = _datasets
    model_kwargs = dict(num_features=x_train.shape[-1], num_genes=cluster_size, ori_radius=ori_radius,
                        lr=lr, graph_model=graph_model, gat_heads=gat_heads, bias=bias)
    model = train_load_model(model_class=spEnhance, model_kwargs=model_kwargs, dataset=dataset,
                             val_dataset=val_dataset, prefix=prefix, batch_size=batch_size,
                             epochs=epochs, load_saved=load_saved, device=device)
    model.eval()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return (model, dataset)

def impute(embs, cnts_train, cnts_val, locs, radius, cluster_size, ori_radius, epochs,
           batch_size, prefix, graph_model='gcn', gat_heads=1, n_states=1, load_saved=False,
           device='cuda', n_jobs=1, *, locs_val=None, bias=False, tile_size=None, stride=None):
    names = cnts_train.columns
    cnts_train = cnts_train.to_numpy().astype(np.float32)
    cnts_val = cnts_val.to_numpy().astype(np.float32)
    cnts_train, (cnts_train_min, cnts_train_max), cnts_val, (_, _) = normalize(embs, cnts_train, cnts_val)
    kwargs_list = [
        dict(x_train=embs, y_train=cnts_train, x_val=embs, y_val=cnts_val,
             locs=locs, locs_val=locs_val, bias=bias, radius=radius, ori_radius=ori_radius,
             cluster_size=cluster_size, batch_size=batch_size, epochs=epochs, lr=0.0001,
             graph_model=graph_model, gat_heads=gat_heads, prefix=f'{prefix}states_baseline/{idx:02d}-val/',
             load_saved=load_saved, device=device)
        for idx in range(n_states)
    ]
    if n_jobs is None or n_jobs < 1:
        n_jobs = n_states
    if n_jobs == 1:
        dataset = spEnhanceSpotDataset(embs, cnts_train, locs, radius)
        validation = (dataset.with_targets(cnts_val) if locs_val is None else
                      spEnhanceSpotDataset(embs, cnts_val, locs_val, radius))
        shared_datasets = (dataset, validation)
        for kwargs in kwargs_list:
            kwargs['_datasets'] = shared_datasets
        out_list = [get_model_kwargs(kwargs) for kwargs in kwargs_list]
    else:
        with multiprocessing.Pool(processes=n_jobs) as pool:
            out_list = pool.map(get_model_kwargs, kwargs_list)
    model_list = [out[0] for out in out_list]
    dataset_list = [out[1] for out in out_list]
    mask_size = dataset_list[0].mask.sum()
    cnts_train_range = np.stack([cnts_train_min, cnts_train_max], -1)
    cnts_train_range /= mask_size
    h, w = (embs.shape[0], embs.shape[1])
    if tile_size is None:
        tile_size = max(2, min(h, w) // 30)
    step_size = tile_size // 2 if stride is None else stride
    embs_padded = pad_sliding(embs, kernel_size=tile_size, stride=step_size)
    del embs
    predict(h=h, w=w, img_feature=embs_padded, model_list=model_list, names_list=names, prefix=prefix, y_range=cnts_train_range, patch_size=tile_size, stride=step_size, batch_size=batch_size, device=device)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', type=str)
    parser.add_argument('--cnts_train_name', '--rna-train', type=str, required=True)
    parser.add_argument('--cnts_val_name', '--rna-val', type=str, required=True)
    parser.add_argument('--rna-locations', '--locs-name', dest='locs_name', default='locs.csv')
    parser.add_argument('--image', default='he.jpg')
    parser.add_argument('--embeddings', default='embeddings-combined.pickle')
    parser.add_argument('--rna-groups', default='gene-names-group.txt')
    parser.add_argument('--radius', default='radius.txt')
    parser.add_argument('--features', type=str, default='combined')
    parser.add_argument('--graph-model', type=str, choices=['gcn', 'gat'], default='gcn')
    parser.add_argument('--gat-heads', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n_states', type=int, default=5)
    parser.add_argument('--load_saved', action='store_true')
    parser.add_argument('--uq', action='store_true', help='Calibrate local intervals after RNA prediction')
    add_uq_arguments(parser)
    args = parser.parse_args()
    genes = load_group_info(args.prefix, args.rna_groups)[0] if args.uq else None
    check_uq_options(parser, args, args.prefix, genes, input_path(args.prefix, 'uq'))
    return args

def main():
    args = get_args()
    args.prefix = str(input_path(args.prefix, '.')) + '/'
    feature_names = parse_feature_names(args.features)
    embs, cnts_train, cnts_val, locs, cluster_size = get_data(args.prefix, args.cnts_train_name, args.cnts_val_name, feature_names, locs_name=args.locs_name, image_name=args.image, embedding_name=args.embeddings, group_name=args.rna_groups)
    ori_radius = int(read_string(input_path(args.prefix, args.radius)))
    radius = ori_radius / 16
    n_train = cnts_train.shape[0]
    batch_size = max(1, min(16, n_train // 16))
    impute(embs=embs, cnts_train=cnts_train, cnts_val=cnts_val, locs=locs, radius=radius, cluster_size=cluster_size, ori_radius=ori_radius, epochs=args.epochs, batch_size=batch_size, prefix=args.prefix, graph_model=args.graph_model, gat_heads=args.gat_heads, n_states=args.n_states, load_saved=args.load_saved, device=args.device, n_jobs=1)
    if args.uq:
        del embs
        run_uq(args.prefix, val=args.cnts_val_name, locations=args.locs_name, genes=list(cnts_train.columns),
               radius=args.radius, image=args.image, mask=args.mask, truth_dir=args.truth_dir,
               map_genes=args.map_genes, workers=args.uq_workers)


if __name__ == '__main__':
    main()
