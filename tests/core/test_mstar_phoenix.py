"""Non-square chips expose a stride bug that square-only tests cannot detect."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from advdetect.datasets.phoenix import read_display_amplitude, read_native_amplitude
from advdetect.datasets.mstar import validate_mstar_dataset, validate_classifier_dataset


def write_chip(path, image, *, truncate=False):
    rows, cols = image.shape
    length = 512
    size = length + rows * cols * 8
    text = (f'PhoenixHeaderLength= {length}\nPhoenixSigSize= {size}\n'
            f'NumberOfRows= {rows}\nNumberOfColumns= {cols}\nEndofPhoenixHeader\n').encode('ascii')
    magnitude = image.astype('>f4').tobytes(order='C')
    phase = np.full_like(image, -12345.).astype('>f4').tobytes(order='C')
    payload = text.ljust(length, b' ') + magnitude + phase
    path.write_bytes(payload[:-4] if truncate else payload)


class PhoenixTests(unittest.TestCase):
    def test_linear_display_uses_shared_scale_and_clips_at_upper_bound(self):
        from advdetect.datasets.mstar_display import LINEAR, amplitude_to_gray
        amplitude = np.array([[0., .25, 1., 4., 16.]], dtype=np.float32)
        gray = amplitude_to_gray(amplitude, (0., 4.), LINEAR)
        np.testing.assert_array_equal(np.rint(gray * 255), [[0., 16., 64., 255., 255.]])
        with self.assertRaisesRegex(ValueError, 'zero lower'):
            amplitude_to_gray(amplitude, (.25, 4.), LINEAR)

    def test_sqrt_display_keeps_global_scale_and_zero(self):
        from advdetect.datasets.mstar_display import SQRT, amplitude_to_gray
        # A quiet chip must stay darker than a bright chip: no per-image scaling.
        a = np.array([[0., .25, 1., 4., 16.]], dtype=np.float32)
        np.testing.assert_allclose(amplitude_to_gray(a, (0., 4.), SQRT),
                                   [[0., .25, .5, 1., 1.]])
        self.assertEqual(float(amplitude_to_gray(np.array([[.25]]), (0., 4.), SQRT)[0, 0]), .25)
        for invalid in [np.nan, np.inf, -1.]:
            with self.assertRaises(ValueError):
                amplitude_to_gray(np.array([[invalid]]), (0., 4.), SQRT)
        with self.assertRaisesRegex(ValueError, 'zero lower'):
            amplitude_to_gray(a, (1., 4.), SQRT)

    def test_sqrt_range_uses_only_supplied_fit_chips(self):
        from unittest.mock import patch
        from scripts.training.mstar.convert_mstar_raw import fit_display_range
        from advdetect.datasets.mstar_display import SQRT
        train = [np.array([[0., 1., 4., 9.]], dtype=np.float32)]
        with patch('scripts.training.mstar.convert_mstar_raw.read_amplitude', side_effect=train) as reader:
            low, high = fit_display_range(['train-only'], 0., 100., 4, 12, SQRT)
        self.assertEqual((low, high), (0., 9.))
        reader.assert_called_once_with('train-only')

    def test_legacy_study_readers_also_reject_retracted_data(self):
        from scripts.studies.mechanisms.run_mstar_shared_reference import ImageFolderIndexed
        from scripts.studies.sar_layer_fusion.run_probe_response import IndexedImageFolder
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'DATASET_STATUS.json').write_text(json.dumps({'status': 'retracted'}), encoding='utf-8')
            for reader in [ImageFolderIndexed, IndexedImageFolder]:
                with self.subTest(reader=reader.__name__), self.assertRaisesRegex(ValueError, 'retracted'):
                    reader(root / 'test')

    def test_non_square_plane_coordinates_and_phase_boundary(self):
        image = np.arange(33 * 32, dtype=np.float32).reshape(33, 32)
        image[10:14, 14:18] = 10000
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'chip.001'; write_chip(path, image)
            np.testing.assert_array_equal(read_native_amplitude(path), image)
            np.testing.assert_array_equal(read_display_amplitude(path), image.T)
            wrong = image.ravel().reshape(33, 32, order='F')
            self.assertNotEqual(wrong.shape, read_display_amplitude(path).shape)

    def test_square_orientation_unchanged_and_zero_is_valid(self):
        image = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'chip.003'; write_chip(path, image)
            np.testing.assert_array_equal(read_display_amplitude(path), image.ravel().reshape(32, 32, order='F'))
            self.assertEqual(float(read_native_amplitude(path)[0, 0]), 0.)

    def test_invalid_values_and_truncated_files_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'chip.003'
            for value in [np.nan, np.inf, -1.]:
                image = np.ones((32, 33), dtype=np.float32); image[4, 5] = value
                write_chip(path, image)
                with self.assertRaisesRegex(ValueError, 'Invalid Phoenix amplitude'):
                    read_native_amplitude(path)
            write_chip(path, np.ones((32, 33)), truncate=True)
            with self.assertRaisesRegex(ValueError, 'Unexpected chip size'):
                read_native_amplitude(path)

    def test_retracted_dataset_and_legacy_classifier_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'DATASET_STATUS.json').write_text(json.dumps({'status': 'retracted'}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'retracted'):
                validate_mstar_dataset(root)
            manifest = root / 'conversion_manifest.json'
            manifest.write_text(json.dumps({'format_version': 2, 'dataset_version': 'v2'}), encoding='utf-8')
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            (root / 'DATASET_STATUS.json').write_text(json.dumps({'status': 'ready', 'conversion_manifest_sha256': digest}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Classifier was not trained'):
                validate_classifier_dataset({}, root)
            validate_classifier_dataset({'dataset_manifest_sha256': digest}, root)
            manifest.write_text('{}', encoding='utf-8')
            # The readiness marker still protects edited manifests, including
            # an attempted downgrade of format_version.
            with self.assertRaisesRegex(ValueError, 'binding changed'):
                validate_mstar_dataset(root)


if __name__ == '__main__': unittest.main()
