import tempfile
import unittest
from pathlib import Path

from captcha import Captcha, load_characters

ROOT = Path(__file__).parent
SAMPLES = ROOT / 'sampleCaptchas'


class TestCaptcha(unittest.TestCase):
    def test_slices(self):
        parts = load_characters(SAMPLES / 'input' / 'input00.jpg')
        self.assertEqual([p.shape for p in parts], [(10, 9)] * 4 + [(10, 8)])

    def test_reads_training_samples(self):
        # A check of the saved model and pipeline, not of accuracy on new images
        captcha = Captcha(ROOT / 'captcha_model.pth')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out.txt'
            for image in sorted((SAMPLES / 'input').glob('*.jpg')):
                expected = SAMPLES / 'output' / f'{image.stem.replace("input", "output")}.txt'
                self.assertEqual(captcha(image, out), expected.read_text().strip(), image.name)
                self.assertEqual(out.read_text(), expected.read_text().strip())

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_characters('nope.jpg')


if __name__ == '__main__':
    unittest.main()
