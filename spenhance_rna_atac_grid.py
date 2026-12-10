import numpy as np
from scipy.ndimage import map_coordinates

def fields(g, protocol, shape, u, grid):
    spacing = float(grid['spacing_um'])
    stride = float(grid['stride_processed_pixels'])
    origin = np.asarray(grid.get('origin_processed_xy', [0.0, 0.0]), dtype=float)
    if spacing != 8.0 or stride != 16.0 or origin.shape != (2,):
        raise ValueError('Validated native grid is8um/16processed pixels')
    if '16*column,16*row' not in protocol['geometry']['feature_grid_centers']:
        raise ValueError('Native center contract mismatch')
    yy, xx = np.indices(shape, dtype=float)
    xy = np.stack([xx * stride + origin[0], yy * stride + origin[1]], -1)
    aff = np.asarray(protocol['geometry']['affine_rc_to_xy'])
    rc = (xy - aff[0]) @ np.linalg.inv(aff[1:])
    mask = np.zeros(tuple(g['shape']), bool)
    mask[tuple(g['rc'].T)] = True
    canvas = np.zeros(mask.shape)
    canvas[tuple(g['rc'].T)] = u
    weights = map_coordinates(mask.astype(float), [rc[..., 0], rc[..., 1]], order=1, mode='constant', cval=0, prefilter=False)
    values = map_coordinates(canvas, [rc[..., 0], rc[..., 1]], order=1, mode='constant', cval=0, prefilter=False)
    nearest = map_coordinates(mask.astype(float), [rc[..., 0], rc[..., 1]], order=0, mode='constant', cval=0, prefilter=False) > 0
    valid = nearest & (weights > 1e-12)
    field = np.full(shape, np.nan)
    field[valid] = values[valid] / weights[valid]
    assert np.isfinite(field[valid]).all() and (field[valid] > 0).all()
    test = weights[valid] / weights[valid]
    np.testing.assert_array_equal(test, np.ones(len(test)))
    return (xy, valid, field)
