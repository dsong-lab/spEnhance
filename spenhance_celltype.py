import multiprocessing
import torch
from torch.utils.data import Dataset
import numpy as np
from utils import read_lines, read_string, save_pickle, load_pickle, load_tsv, load_image, get_disk_mask, load_csv
from spenhance_training import load_celltype_model as train_load_model
from scipy.spatial.distance import cdist
from spenhance_celltype_model import spEnhanceCellType
from spenhance_data import spEnhanceSpotDataset, get_celltype_locs as get_locs, pad_sliding, pad, get_patches_flat
import os
import argparse
from spenhance_inputs import input_path

def get_data(prefix, *, counts_name='proportion_celltype.csv', locs_name='locs_celltype.csv', names_file='cell-type-names.txt', embedding_name='embeddings-hist-merged.pickle', image_name='he.jpg'):
    gene_names = read_lines(input_path(prefix, names_file))
    from spenhance_rna import validate_output_names
    validate_output_names(gene_names)
    cnts = load_csv(input_path(prefix, counts_name))
    if not cnts.index.is_unique or not cnts.columns.is_unique:
        raise ValueError('Duplicate cell-type matrix identifiers')
    values = cnts.to_numpy(dtype=float)
    if not len(cnts) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Cell-type targets must be finite, nonnegative and nonempty')
    coordinates = load_csv(input_path(prefix, locs_name))
    if not np.isfinite(coordinates[['x', 'y']].to_numpy(dtype=float)).all():
        raise ValueError('Cell-type coordinates must be finite')
    if not coordinates.index.equals(cnts.index):
        raise ValueError('Cell-type targets and coordinates must have identical spot order')
    cnts = cnts.iloc[:, cnts.var().to_numpy().argsort()[::-1]]
    cnts = cnts[gene_names]
    embs = load_pickle(input_path(prefix, embedding_name))
    embs = np.concatenate([embs['vit'], embs['uni']]).transpose(1, 2, 0)
    locs = get_locs(prefix, target_shape=embs.shape[:2], locs_name=locs_name, image_name=image_name)
    return (embs, cnts, locs)

def get_model_kwargs(kwargs):
    return get_model(**kwargs)

def get_model(x, y, locs, radius, ori_radius, prefix, batch_size, epochs, lr, load_saved=False, device='cuda'):
    print('x:', x.shape, ', y:', y.shape)
    x = x.copy()
    dataset = spEnhanceSpotDataset(x, y, locs, radius)
    model = train_load_model(model_class=spEnhanceCellType, model_kwargs=dict(num_features=x.shape[-1], num_genes=y.shape[-1], ori_radius=ori_radius, lr=lr), dataset=dataset, prefix=prefix, batch_size=batch_size, epochs=epochs, load_saved=load_saved, device=device)
    model.eval()
    if device == 'cuda':
        torch.cuda.empty_cache()
    return (model, dataset)

def normalize(embs, cnts):
    embs = embs.copy()
    cnts = cnts.copy()
    embs_mean = np.nanmean(embs, (0, 1))
    embs_std = np.nanstd(embs, (0, 1))
    embs -= embs_mean
    embs /= embs_std + 1e-12
    cnts_min = cnts.min(0)
    cnts_max = cnts.max(0)
    cnts -= cnts_min
    cnts /= cnts_max - cnts_min + 1e-12
    return (embs, cnts, (embs_mean, embs_std), (cnts_min, cnts_max))

def predict_single_out(model, z, indices, names, y_range):
    z = torch.tensor(z, device=model.device)
    y = model.get_gene(z, indices=indices)
    y = y.cpu().detach().numpy()
    y *= y_range[:, 1] - y_range[:, 0]
    y += y_range[:, 0]
    return y

def predict_single_lat(model, x):
    x = torch.tensor(x, device=model.device)
    z = model.get_hidden(x)
    z = z.cpu().detach().numpy()
    return z

def predict_single(model, x, y_range, indices=None):
    x = torch.tensor(x, device=model.device)
    x = model.get_hidden(x)
    y = model.get_gene(x, indices=indices)
    y = y.cpu().detach().numpy()
    y *= y_range[:, 1] - y_range[:, 0]
    y += y_range[:, 0]
    return y
import torch
import torch.nn.functional as F

def predict(h, w, img_feature, model, names_list, prefix, y_range, patch_size=7, stride=1, device='cuda'):
    H, W, C = img_feature.shape
    G = len(names_list)
    gene_expr_sum = np.zeros((H, W, G))
    gene_expr_weight = np.zeros((H, W, G))
    model = model.to(device)
    model.eval()
    for i in range(0, H - patch_size + 1, stride):
        for j in range(0, W - patch_size + 1, stride):
            patch_feat = img_feature[i:i + patch_size, j:j + patch_size, :]
            patch_feat_reshaped = patch_feat.reshape(1, -1, patch_feat.shape[-1])
            patch_feat_tensor = torch.tensor(patch_feat_reshaped, dtype=torch.float32).to(device)
            patch_pred = predict_single(model=model, x=patch_feat_tensor, y_range=y_range)
            patch_pred = patch_pred.reshape(patch_size, patch_size, G)
            gene_expr_sum[i:i + patch_size, j:j + patch_size, :] += patch_pred
            gene_expr_weight[i:i + patch_size, j:j + patch_size, :] += 1
    gene_expr_weight[gene_expr_weight == 0] = 1
    gene_expr_map = gene_expr_sum / gene_expr_weight
    gene_expr_map = gene_expr_map[:h, :w, :]
    for i, gene in enumerate(names_list):
        gene_array = gene_expr_map[:, :, i]
        save_pickle(gene_array, f'{prefix}/Cell_proportion/cnts-super/{gene}.pickle')
        print(f'{gene}.pickle saved to {prefix}/Cell_proportion/cnts-super/{gene}.pickle')

def impute(embs, cnts, locs, radius, ori_radius, epochs, batch_size, prefix, n_states=1, load_saved=False, device='cuda', n_jobs=1):
    names = cnts.columns
    cnts = cnts.to_numpy()
    cnts = cnts.astype(np.float32)
    __, cnts, __, (cnts_min, cnts_max) = normalize(embs, cnts)
    kwargs_list = [dict(x=embs, y=cnts, locs=locs, radius=radius, ori_radius=ori_radius, batch_size=batch_size, epochs=epochs, lr=0.0001, prefix=f'{prefix}states/{i:02d}/', load_saved=load_saved, device=device) for i in range(n_states)]
    if n_jobs is None or n_jobs < 1:
        n_jobs = n_states
    if n_jobs == 1:
        out_list = [get_model_kwargs(kwargs) for kwargs in kwargs_list]
    else:
        with multiprocessing.Pool(processes=n_jobs) as pool:
            out_list = pool.map(get_model_kwargs, kwargs_list)
    model_list = [out[0] for out in out_list]
    dataset_list = [out[1] for out in out_list]
    mask_size = dataset_list[0].mask.sum()
    cnts_range = np.stack([cnts_min, cnts_max], -1)
    cnts_range /= mask_size
    gra_size = 7
    h, w = (embs.shape[0], embs.shape[1])
    embs_1 = pad_sliding(embs, kernel_size=7, stride=2)
    batch_size_row = gra_size
    n_batches_row = embs_1.shape[0] // batch_size_row
    batch_size_col = gra_size
    n_batches_col = embs_1.shape[1] // batch_size_col
    embs_batches = np.array_split(embs_1, n_batches_row, axis=0)
    embs_batches = [np.array_split(i, n_batches_col, axis=1) for i in embs_batches]
    predict(h, w, img_feature=embs_1, model=model_list[0], names_list=names, prefix=prefix, y_range=cnts_range, patch_size=7, stride=2, device=device)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', type=str)
    parser.add_argument('--celltype-targets', default='proportion_celltype.csv')
    parser.add_argument('--celltype-locations', default='locs_celltype.csv')
    parser.add_argument('--celltype-names', default='cell-type-names.txt')
    parser.add_argument('--image', default='he.jpg')
    parser.add_argument('--embeddings', default='embeddings-hist-merged.pickle')
    parser.add_argument('--radius', default='radius.txt')
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n_states', type=int, default=5)
    parser.add_argument('--load_saved', action='store_true')
    args = parser.parse_args()
    return args

def main():
    args = get_args()
    prefix = str(input_path(args.prefix, '.')) + '/'
    epochs = args.epochs
    device = args.device
    n_states = args.n_states
    load_saved = args.load_saved
    embs, cnts, locs = get_data(prefix, counts_name=args.celltype_targets, locs_name=args.celltype_locations, names_file=args.celltype_names, embedding_name=args.embeddings, image_name=args.image)
    factor = 16
    ori_radius = int(read_string(input_path(prefix, args.radius)))
    radius = ori_radius / factor
    n_train = cnts.shape[0]
    batch_size = max(1, min(1024, n_train // 16))
    impute(embs=embs, cnts=cnts, locs=locs, radius=radius, ori_radius=ori_radius, epochs=epochs, batch_size=batch_size, n_states=n_states, prefix=prefix, load_saved=load_saved, device=device, n_jobs=1)
if __name__ == '__main__':
    main()
