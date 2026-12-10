from einops import reduce
import numpy as np
from PIL import Image
from utils import smoothen

def extract_rgb_features(prefix):
    img = np.array(Image.open(f'{prefix}he.jpg').convert('RGB'))
    h, w, _ = img.shape
    assert h % 16 == 0 and w % 16 == 0, 'Image height and width must be divisible by 16'
    rgb_emb = np.stack([reduce(img[..., i].astype(np.float32) / 255.0, '(h h_block) (w w_block) -> h w', 'mean', h_block=16, w_block=16) for i in range(3)])
    return rgb_emb

def normalize_data(data, k=1):
    min_vals = np.min(data, axis=(0, 1), keepdims=True)
    max_vals = np.max(data, axis=(0, 1), keepdims=True)
    normalized_data = (data - min_vals) / (max_vals - min_vals) * k
    return normalized_data

def embeddings(embs, size, kernel, method='cv', device='cuda'):
    smoothened = [smoothen(c[..., np.newaxis], size=size, kernel=kernel, backend=method, device=device)[..., 0] for c in embs]
    return smoothened

def create_coordinates_matrix(h, w):
    coordinates = np.zeros((2, h, w), dtype=int)
    for i in range(h):
        coordinates[0, i, :] = i
    for j in range(w):
        coordinates[1, :, j] = j
    return coordinates

def extract_position_features(prefix, img_emb):
    h, w = (img_emb[0].shape[0], img_emb[0].shape[1])
    coordinates_matrix = create_coordinates_matrix(h, w)
    pos_emb = [[], []]
    pos_emb[0] = coordinates_matrix[0].astype('float32')
    pos_emb[0] = normalize_data(pos_emb[0])
    pos_emb[1] = coordinates_matrix[1].astype('float32')
    pos_emb[1] = normalize_data(pos_emb[1])
    pos_emb = embeddings(pos_emb, size=4, kernel='uniform', method='cv', device='cuda')
    return pos_emb
