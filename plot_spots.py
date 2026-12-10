import sys
import numpy as np
from einops import reduce
from utils import load_image, load_tsv, read_lines, read_string, load_csv
from visual import plot_spots

def plot_spots_multi(cnts, locs, gene_names, radius, img, prefix, disk_mask=True):
    for i, gname in enumerate(gene_names):
        ct = cnts[:, i]
        outfile = f'{prefix}{gname}.png'
        plot_spots(img=img, cnts=ct, locs=locs, radius=radius, cmap='turbo', weight=1.0, disk_mask=disk_mask, outfile=outfile)

def main():
    prefix = sys.argv[1]
    factor = 16
    infile_cnts = f'{prefix}cnts.csv'
    infile_locs = f'{prefix}locs.csv'
    infile_img = f'{prefix}he.jpg'
    infile_genes = f'{prefix}gene-names.txt'
    infile_radius = f'{prefix}radius.txt'
    cnts = load_csv(infile_cnts)
    locs = load_csv(infile_locs)
    spot_radius = int(read_string(infile_radius))
    img = load_image(infile_img)
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    if img.ndim == 2:
        img = np.tile(img[..., np.newaxis], 3)
    gene_names = read_lines(infile_genes)
    cnts = cnts[gene_names]
    cnts = cnts.to_numpy()
    locs = locs.astype(float)
    locs = np.stack([locs['y'], locs['x']], -1)
    locs /= factor
    locs = locs.round().astype(int)
    img = reduce(img.astype(float), '(h1 h) (w1 w) c -> h1 w1 c', 'mean', h=factor, w=factor).astype(np.uint8)
    spot_radius = np.round(spot_radius / factor).astype(int)
    plot_spots_multi(cnts=cnts, locs=locs, gene_names=gene_names, radius=spot_radius, disk_mask=True, img=img, prefix=prefix + 'spots/')
if __name__ == '__main__':
    main()
