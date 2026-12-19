import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image

import split_data
from config import DEVICE, NUM_CLASSES
from model import build_model, image_transform
from predict import predict


class ProjectTests(unittest.TestCase):
    def test_frozen_backbone(self):
        model = build_model(NUM_CLASSES)
        self.assertEqual(model.fc.out_features, 38)
        self.assertEqual([k for k, p in model.named_parameters() if p.requires_grad],
                         ['fc.weight', 'fc.bias'])

    def test_preprocessing(self):
        image = Image.new('RGB', (320, 160))
        for training in (True, False):
            x = image_transform(training)(image)
            self.assertEqual(tuple(x.shape), (3, 224, 224))
            self.assertTrue(torch.isfinite(x).all())

    def test_prediction_order_and_scores(self):
        scores = torch.arange(6, dtype=torch.float32)
        top = predict(Image.new('L', (80, 60)), lambda x: scores[None].to(DEVICE),
                      list('abcdef'))
        self.assertEqual([name for name, _ in top], list('fedcb'))
        for (_, value), expected in zip(top, scores.softmax(0).flip(0)):
            self.assertAlmostEqual(value, expected.item(), places=5)

    def test_split_deduplicates_and_protects_existing_files(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            folder = data / 'raw' / 'apple'
            folder.mkdir(parents=True)
            for i in range(11):
                Image.new('RGB', (2, 2), (i % 10, 0, 0)).save(folder / f'{i}.png')
            with patch.multiple(split_data, DATA=data, RAW=data / 'raw', NUM_CLASSES=1):
                split_data.main()
                groups = [list((data / s).glob('*/*.png')) for s in ('train', 'val', 'test')]
                self.assertEqual(list(map(len, groups)), [8, 1, 1])
                self.assertEqual(len({p.read_bytes() for g in groups for p in g}), 10)
                with self.assertRaises(FileExistsError):
                    split_data.main()
