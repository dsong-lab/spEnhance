DEFAULT_UNI_TILING = 'overlap-average'
UNI_TILING_MODES = ('non-overlapping', 'overlap-average', 'overlap-hann', 'overlap-gaussian')

def resolve_uni_tiling(tiling=None, stride=None, blend=None):
    if tiling is not None:
        if tiling not in UNI_TILING_MODES:
            raise ValueError(f'Unknown UNI tiling mode: {tiling!r}')
        expected_stride = 224 if tiling == 'non-overlapping' else 112
        expected_blend = {'non-overlapping': 'uniform', 'overlap-average': 'uniform', 'overlap-hann': 'hann', 'overlap-gaussian': 'gaussian'}[tiling]
        if stride is not None and stride != expected_stride:
            raise ValueError('stride conflicts with the selected UNI tiling preset')
        if blend is not None and blend != expected_blend:
            raise ValueError('blend conflicts with the selected UNI tiling preset')
        return (expected_stride, expected_blend)
    return (112 if stride is None else stride, 'uniform' if blend is None else blend)
