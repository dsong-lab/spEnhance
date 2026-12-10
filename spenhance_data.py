import numpy as np
from torch.utils.data import Dataset
from spenhance_inputs import input_path
from utils import get_disk_mask, load_csv, load_image

def pad_sliding(arr, kernel_size=7, stride=4):
    H, W, C = arr.shape

    def get_pad(size):
        return (np.ceil((size - kernel_size) / stride) + 1) * stride + kernel_size - stride
    new_H = int(get_pad(H))
    new_W = int(get_pad(W))
    pad_bottom = new_H - H
    pad_right = new_W - W
    padded_arr = np.pad(arr, ((0, pad_bottom), (0, pad_right), (0, 0)), mode='constant')
    return padded_arr

def pad(emd, num):
    h, w = (emd.shape[0], emd.shape[1])
    pad_h = (num - h % num) % num
    pad_w = (num - w % num) % num
    padded_matrix = np.pad(emd, ((0, pad_h), (0, pad_w), (0, 0)), 'constant', constant_values=0)
    new_h, new_w = padded_matrix.shape[:2]
    assert new_h % num == 0 and new_w % num == 0
    return padded_matrix

class spEnhanceSpotDataset(Dataset):

    def __init__(self, x_all, y, locs, radius):
        super().__init__()
        mask = get_disk_mask(radius)
        x = get_patches_flat(x_all, locs, mask)
        self.x = x
        self.y = y
        self.locs = locs
        self.size = x_all.shape[:2]
        self.radius = radius
        self.mask = mask

    def with_targets(self, targets):
        result = object.__new__(type(self))
        result.__dict__ = self.__dict__.copy()
        result.y = targets
        return result

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return (self.x[idx], self.y[idx])

def get_patches_flat(img, locs, mask):
    shape = np.array(mask.shape)
    mask = np.ones_like(mask, dtype=bool)
    center = shape // 2
    r = np.stack([-center, shape - center], -1)
    x_list = []
    for s in locs:
        patch = img[s[0] + r[0][0]:s[0] + r[0][1], s[1] + r[1][0]:s[1] + r[1][1]]
        x = patch[mask]
        x_list.append(x)
    x_list = np.stack(x_list)
    return x_list

def get_locs(prefix, target_shape=None, locs_name='locs.csv', image_name='he.jpg'):
    locs = load_csv(input_path(prefix, locs_name))
    locs = np.stack([locs['y'], locs['x']], -1)
    if target_shape is not None:
        wsi = load_image(input_path(prefix, image_name))
        current_shape = np.array(wsi.shape[:2])
        rescale_factor = current_shape // target_shape
        locs = locs.astype(float)
        locs /= rescale_factor
    locs = locs.round().astype(int)
    return locs

def get_celltype_locs(prefix, target_shape=None, locs_name='locs_celltype.csv', image_name='he.jpg'):
    locs = load_csv(input_path(prefix, locs_name))
    locs = np.stack([locs['y'], locs['x']], -1)
    if target_shape is not None:
        wsi = load_image(input_path(prefix, image_name))
        current_shape = np.array(wsi.shape[:2])
        rescale_factor = current_shape // target_shape
        locs = locs.astype(float)
        print(rescale_factor)
        locs /= rescale_factor
    locs = np.nan_to_num(locs, nan=0, posinf=0, neginf=0)
    locs = locs.round().astype(int)
    return locs
