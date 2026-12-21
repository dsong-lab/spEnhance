import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from countsplit import countsplit
from generate_count_split import generate_count_split, main
from spenhance_benchmark import prepare_count_split


class CountSplitTests(unittest.TestCase):
    def test_legacy_seed_one_and_order(self):
        x = np.array([[3, 0, 2, 8], [0, 7, 1, 0], [3, 6, 0, 11]])
        # Recorded from spEnhance_old using its column-major nonzero traversal.
        expected = [[2, 0, 1, 5], [0, 2, 0, 0], [3, 5, 0, 5]]
        for matrix in (x, pd.DataFrame(x), sparse.csr_matrix(x)):
            train, val = countsplit(matrix, random_state=1)
            self.assertTrue(sparse.isspmatrix_csc(train))
            np.testing.assert_array_equal(train.toarray(), expected)
            np.testing.assert_array_equal((train + val).toarray(), x)

    def test_fold_options_preserve_counts(self):
        for x in [np.zeros((3, 3)), np.arange(9).reshape(3, 3)]:
            for probs in [[.5, .5], [.6, .4], [.1, .3, .6]]:
                params = dict(folds=len(probs), epsilon=probs, overdisps=[0., .3, np.inf])
                parts = countsplit(x, random_state=np.random.default_rng(9), **params)
                np.testing.assert_array_equal(sum(parts).toarray(), x)
                for a, b in zip(parts, countsplit(x, random_state=9, **params)):
                    self.assertTrue((a.data >= 0).all())
                    np.testing.assert_array_equal(a.toarray(), b.toarray())

    def test_invalid_inputs(self):
        for value in [-1., .2, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                countsplit([[value]])
        for options in [dict(folds=0), dict(epsilon=[.2, .2]), dict(overdisps=[-1.])]:
            with self.assertRaises(ValueError):
                countsplit([[1]], **options)


class SplitFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / 'output'
        (self.root / 'cnts.csv').write_text('spot,A.B,C-D\n001,2,3\nNA,10,0\n')

    def test_legacy_arguments_and_labels(self):
        main([str(self.root), 'first', 'second', '3', '--output-dir', str(self.out)])
        files = [self.out / f'{name}_seed_3.csv' for name in ('first', 'second')]
        for path in files:
            with path.open() as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ['spot', 'A.B', 'C-D'])
            self.assertEqual([row[0] for row in rows[1:]], ['001', 'NA'])
        total = sum(pd.read_csv(f, index_col=0).to_numpy() for f in files)
        np.testing.assert_array_equal(total, [[2, 3], [10, 0]])

    def test_benchmark_reuses_pair_and_generates_only_in_output(self):
        self.assertEqual(prepare_count_split(self.root, self.out), self.out)
        self.assertFalse((self.root / 'cnts_train_seed_1.csv').exists())
        train, val = generate_count_split(self.root)
        self.assertEqual(prepare_count_split(self.root, self.root / 'unused'), self.root)
        self.assertFalse((self.root / 'unused').exists())
        with self.assertRaises(FileExistsError):
            generate_count_split(self.root)
        new = self.root / 'fresh'
        self.assertEqual(prepare_count_split(self.root, new, generate=True), new)
        for path in (train, val):
            self.assertEqual(path.read_bytes(), (new / path.name).read_bytes())

    def test_incomplete_pair_and_invalid_counts(self):
        (self.root / 'cnts_val_seed_1.csv').write_text('frozen')
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            prepare_count_split(self.root, self.out)
        self.assertFalse(self.out.exists())
        for data in [',A,A\na,1,2\n', ',A\nx,1\nx,2\n', ',A\na,2.5\n']:
            (self.root / 'cnts.csv').write_text(data)
            with self.assertRaises(ValueError):
                generate_count_split(self.root, output_dir=self.out)
            self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
