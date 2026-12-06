import unittest

import torch

from advdetect.detectors.proposed.jad import jpeg_batch


class JADJPEGInputTests(unittest.TestCase):
    def test_preserves_grayscale_and_rgb_batch_shapes(self):
        generator = torch.Generator().manual_seed(42)
        for channels in (1, 3):
            with self.subTest(channels=channels):
                images = torch.rand((2, channels, 17, 19), generator=generator)
                sanitized = jpeg_batch(images, quality=75)
                self.assertEqual(sanitized.shape, images.shape)
                self.assertEqual(sanitized.dtype, torch.float32)
                self.assertGreaterEqual(float(sanitized.min()), 0.0)
                self.assertLessEqual(float(sanitized.max()), 1.0)

    def test_rejects_unsupported_channel_count(self):
        with self.assertRaisesRegex(ValueError, 'grayscale or RGB'):
            jpeg_batch(torch.zeros(1, 2, 16, 16), quality=75)


if __name__ == '__main__':
    unittest.main()
