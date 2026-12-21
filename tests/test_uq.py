import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import convolve

import spenhance_uq as uq
from spenhance_benchmark import count_split, random_split
from utils import get_disk_mask


class CircularIntervals(unittest.TestCase):
    def test_fractional_disks_and_full_denominator(self):
        disk = get_disk_mask(55 / 16)
        self.assertEqual(disk.sum(), 37)
        self.assertEqual(get_disk_mask(100 / 16).sum(), 121)
        image = np.ones((15, 15), np.float32)
        tissue = np.zeros_like(image, bool)
        tissue[0, 0] = True
        maps, stats = uq.local_intervals(image, disk, tissue, 0.2, image)
        self.assertEqual(stats['tissue_pixels'], 1)
        self.assertAlmostEqual(maps['local_prediction'][0, 0], disk[3:, 3:].sum() / 37)
        self.assertAlmostEqual(maps['lower'][7, 7], (np.sqrt(37.375) - .2)**2 / 37 - .375 / 37)
        np.testing.assert_array_equal(maps['local_prediction'], maps['local_truth'])

    def test_split_before_boundary_filter_and_spot_aggregation(self):
        # The two IDs in each pair have identical checksums. Preserve row order.
        ids = ['ba', 'ab', 'dc', 'cd', 'fe', 'ef', 'hg', 'gh']
        fit, cal, test = uq.split_spots(ids)
        np.testing.assert_array_equal(np.flatnonzero(fit), [0, 1])
        np.testing.assert_array_equal(np.flatnonzero(cal), [2, 3])
        np.testing.assert_array_equal(np.flatnonzero(test), [4, 5, 6, 7])
        disk = get_disk_mask(55 / 16)
        coords = np.array([[0, 0], [80, 56], [128, 176], [208, 208]])
        valid, indices = uq.spot_pixels(coords, (15, 15), [16, 16], disk)
        np.testing.assert_array_equal(valid, [False, True, True, False])
        image = np.random.default_rng(3).random((15, 15), dtype=np.float32)
        expected = convolve(image, disk, mode='constant')[[5, 8], [4, 11]]
        np.testing.assert_array_equal(image[indices].sum(1, dtype=np.float64).astype(np.float32), expected)

    def test_quantile_and_cohort_floor(self):
        self.assertEqual(uq.conformal_quantile(np.arange(1, 21)), 20)
        self.assertEqual(uq.conformal_quantile(np.arange(1, 101)), 96)
        rows = pd.DataFrame(dict(status=['ok'] * 3 + ['skipped'], residual_q95=[0., 1., 3., np.nan]))
        uq.apply_floor(rows)
        np.testing.assert_allclose(rows.effective_residual_q95, [1.2, 1.2, 3., np.nan])

    def test_fit_on_sums_then_adjust_each_pixel(self):
        pixels = np.arange(1, 241, dtype=np.float32).reshape(80, 3) / 20
        fit, cal, test = np.split(np.arange(80), [20, 40])
        observed = (1.1 * np.sqrt(pixels.sum(axis=1) + .375) + .2)**2 - .375
        adjusted = (1.1 * np.sqrt(pixels[cal] + .375) + .2)**2 - .375
        residuals = np.abs(np.sqrt(observed[cal] + .375) - np.sqrt(adjusted.sum(axis=1) + .375))
        observed[test] = 1e6
        row = uq.calibrate('A', pixels, observed, (fit, cal, test))
        self.assertAlmostEqual(row['slope'], 1.1, places=5)
        self.assertAlmostEqual(row['intercept'], .2, places=5)
        self.assertAlmostEqual(row['residual_q95'], residuals.max(), places=5)

    def test_positive_target_and_weak_distributed_prediction(self):
        disk = get_disk_mask(55 / 16)
        pred = np.full((15, 15), .1, dtype=np.float32)
        truth = np.zeros_like(pred)
        truth[7, 8] = .5
        tissue = np.zeros_like(pred, dtype=bool)
        tissue[7, 7] = True
        maps, stats = uq.local_intervals(pred, disk, tissue, 1.010328769683838, truth)
        self.assertAlmostEqual(maps['local_truth'][7, 7], .5 / 37)
        self.assertTrue(maps['truth_positive'][7, 7])
        self.assertFalse(maps['prediction_positive'][7, 7])
        self.assertTrue(maps['selected'][7, 7])
        self.assertEqual(maps['decision'][7, 7], 3)
        self.assertTrue(np.isnan(stats['local_pred_precision']))
        self.assertEqual(stats['local_pred_f1'], 0.)
        self.assertEqual(stats['highconf_f1'], 1.)

    def test_random_split_matches_legacy_order(self):
        train, val = random_split(10)
        np.testing.assert_array_equal(train, [2, 9, 6, 4, 0, 3, 1, 7])
        np.testing.assert_array_equal(val, [5, 8])


class SavedMaps(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = p = Path(temp.name)
        (p / 'radius.txt').write_text('16')
        (p / 'groups.json').write_text(json.dumps([['A'], ['B']]))
        Image.new('L', (16, 16), color=255).save(p / 'mask-small.png')
        (p / 'pred').mkdir()
        (p / 'truth').mkdir()
        rng = np.random.default_rng(41)
        coords = np.mgrid[2:14, 2:14].reshape(2, -1).T
        ids = [f'spot-{i}' for i in range(len(coords))]
        locs = pd.DataFrame(coords * 16, columns=['y', 'x'], index=ids)
        locs.iloc[::-1].to_csv(p / 'locs.csv')
        counts = pd.DataFrame(index=ids)
        for gene in ['A', 'B', 'extra']:
            pred = rng.random((16, 16), dtype=np.float32)
            with (p / 'pred' / f'{gene}.pickle').open('wb') as stream:
                pickle.dump(pred, stream)
            if gene != 'extra':
                counts[gene] = rng.poisson(4, len(coords))
                with (p / 'truth' / f'{gene}.pickle').open('wb') as stream:
                    pickle.dump(rng.poisson(.1, (9, 9)), stream)
        counts.to_csv(p / 'cnts_val_seed_1.csv')

    def test_saved_maps_without_and_with_cropped_truth(self):
        p = self.root
        args = [str(p), '--prediction-dir', 'pred', '--rna-groups', 'groups.json', '--map-genes', 'B']
        uq.main(args)
        uq.main(args + ['--truth-dir', 'truth', '--output-dir', str(p / 'evaluated'), '--uq-workers', '2'])
        self.assertEqual((p / 'uq/circular_calibration.csv').read_bytes(),
                         (p / 'evaluated/circular_calibration.csv').read_bytes())
        plain = pd.read_csv(p / 'uq/intervals_per_gene.csv')
        evaluated = pd.read_csv(p / 'evaluated/coverage_circular_no_filter_per_gene.csv')
        self.assertEqual(plain.gene.tolist(), ['A', 'B'])
        self.assertNotIn('highconf_precision', plain)
        np.testing.assert_array_equal(plain.heldout_spot_coverage, evaluated.heldout_spot_coverage)
        np.testing.assert_array_equal(evaluated.n_eval_spots, [72, 72])
        self.assertEqual(list((p / 'uq/example_maps').iterdir()), [p / 'uq/example_maps/B_circular_local_maps.npz'])
        with np.load(p / 'evaluated/example_maps/B_circular_local_maps.npz') as maps:
            self.assertEqual(maps['tissue'].shape, (9, 9))
            np.testing.assert_array_equal(maps['selected'], maps['lower'] > 0)
            self.assertTrue((maps['lower'] <= maps['upper']).all())
        with self.assertRaises(FileExistsError):
            uq.main(args)

    def test_no_usable_genes(self):
        p = self.root
        path = p / 'cnts_val_seed_1.csv'
        pd.read_csv(path, index_col=0).iloc[:60].to_csv(path)
        with self.assertRaisesRegex(ValueError, '20 usable spots'):
            uq.run_uq(p, prediction_dir='pred', genes=['A'])
        self.assertEqual(pd.read_csv(p / 'uq/skipped_genes.csv').gene.tolist(), ['A'])

    def test_top50_directory_ignores_stale_maps(self):
        p = self.root
        (p / 'pred').rename(p / 'pred-top50')
        (p / 'groups.json').rename(p / 'gene-names-group-top50-expr.txt')
        results = uq.run_uq(p, prediction_dir='pred-top50', map_genes=[])
        self.assertEqual(results.gene.tolist(), ['A', 'B'])
        self.assertFalse((p / 'uq/example_maps').exists())

    def test_missing_split_id_repaired_only_with_matching_raw_counts(self):
        p = self.root
        val = pd.read_csv(p / 'cnts_val_seed_1.csv', index_col=0)
        locs = pd.read_csv(p / 'locs.csv', index_col=0).iloc[::-1]
        (2 * val).to_csv(p / 'cnts.csv')
        val.index = [''] + list(val.index[1:])
        for split in ['train', 'val']:
            val.to_csv(p / f'cnts_{split}_seed_1.csv')
        with self.assertWarnsRegex(UserWarning, 'Verified'):
            train, _ = count_split(p, ['A'], locs)
        self.assertTrue(train.index.equals(locs.index))
        raw = pd.read_csv(p / 'cnts.csv', index_col=0)
        raw.iloc[0, 0] += 1
        raw.to_csv(p / 'cnts.csv')
        train, _ = count_split(p, ['A'], locs)
        self.assertTrue(train.index.hasnans)


if __name__ == '__main__':
    unittest.main()
