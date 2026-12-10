from spenhance_uni_config import DEFAULT_UNI_TILING, UNI_TILING_MODES, resolve_uni_tiling
from spenhance_uni import main as his_ex
from spenhance_features import extract_position_features as pos_ex
from spenhance_features import extract_rgb_features as rgb_ex
import pickle
import argparse
import json
from pathlib import Path
import os

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('prefix', type=str)
    parser.add_argument('--login', type=str)
    parser.add_argument('--uni-tiling', choices=UNI_TILING_MODES, default=DEFAULT_UNI_TILING, help='UNI tiling and fusion preset (default: overlap-average)')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    parser.add_argument('--seed', type=int, default=None, help='Optional NumPy/Torch seed; the Colon command pipeline uses 1')
    args = parser.parse_args()
    return args

def main():
    args = get_args()
    if args.seed is not None:
        import numpy as np
        import torch
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    login = args.login or os.environ.get('HF_TOKEN')
    stride, blend = resolve_uni_tiling(args.uni_tiling)
    print(f'spEnhance UNI: {args.uni_tiling}, stride={stride}, blend={blend}')
    img_emb = his_ex(args.prefix, login, device=args.device, tiling=args.uni_tiling, batch_size=32, num_workers=0, min_blend_weight=0.05, pad_mode='reflect', use_amp=False)
    print('Shape of img feature: ' + str(img_emb[0].shape))
    rgb_emb = rgb_ex(args.prefix)
    print('Shape of rgb feature: ' + str(rgb_emb[0].shape))
    pos_emb = pos_ex(args.prefix, img_emb)
    print('Shape of pos feature: ' + str(pos_emb[0].shape))
    embs = dict(his=img_emb, rgb=rgb_emb, pos=pos_emb)
    with open(args.prefix + 'embeddings-hist-uni.pickle', 'wb') as file:
        pickle.dump(embs, file)
    (Path(args.prefix) / 'uni_extraction.json').write_text(json.dumps({'tiling': args.uni_tiling, 'variant': 'non-overlapping' if stride == 224 else 'overlap', 'tile_size': 224, 'stride': stride, 'batch_size': 32, 'blend': blend, 'gaussian_sigma_tokens': 3.5 if blend == 'gaussian' else None, 'min_blend_weight': 0.05, 'pad_mode': 'reflect', 'use_amp': False, 'seed': args.seed, 'device_argument': args.device, 'shape': [len(img_emb), *img_emb[0].shape]}, indent=2))
    print('embeddings-hist-uni saved!')
if __name__ == '__main__':
    main()
