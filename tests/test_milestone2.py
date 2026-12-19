import unittest

import torch

from src.data.captions import Vocabulary
from src.data.colorization import lab_to_rgb, rgb_to_lab
from src.evaluation.generation_metrics import caption_metrics, corpus_bleu, mae, psnr, rouge_l, ssim
from src.models.caption_decoder import beam_search, build_decoder
from src.models.colorization_unet import ColorizationUNet
from src.models.transfer_cnn import TransferCNN


class ColorizationTests(unittest.TestCase):
    def test_lab_round_trip(self):
        rgb = torch.rand(2, 3, 16, 16)
        self.assertLess((lab_to_rgb(rgb_to_lab(rgb)) - rgb).abs().max().item(), 1e-3)

    def test_known_lab_values(self):
        white = rgb_to_lab(torch.ones(1, 3, 1, 1)).flatten()
        self.assertAlmostEqual(white[0].item(), 100.0, places=1)
        self.assertLess(white[1:].abs().max().item(), 0.5)

    def test_image_metrics(self):
        x = torch.rand(2, 3, 32, 32)
        self.assertGreater(psnr(x, x).min().item(), 90)
        self.assertAlmostEqual(mae(x, x).max().item(), 0.0)
        self.assertAlmostEqual(ssim(x, x).min().item(), 1.0, places=4)
        self.assertAlmostEqual(mae(torch.zeros(1, 3, 4, 4), torch.ones(1, 3, 4, 4)).item(), 255.0)

    def test_unet_shapes_and_freezing(self):
        model = ColorizationUNet(TransferCNN(pretrained=False), freeze_stages=2)
        out = model(torch.randn(2, 3, 72, 72))
        self.assertEqual(out.shape, (2, 2, 72, 72))
        self.assertFalse(any(p.requires_grad for p in model.stem.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.stages[3].parameters()))


class CaptionTests(unittest.TestCase):
    def test_bleu_rouge_perfect_and_disjoint(self):
        refs = [["a red bird with black wings", "small red bird"]]
        self.assertAlmostEqual(corpus_bleu(["a red bird with black wings"], refs)["bleu4"], 100.0)
        self.assertEqual(corpus_bleu(["zzz yyy xxx www"], refs)["bleu1"], 0.0)
        self.assertAlmostEqual(rouge_l(["small red bird"], refs), 100.0)
        two = refs + [["a blue jay on a branch", "blue bird perched"]]
        self.assertGreater(caption_metrics(["small red bird", "a blue jay"], two)["cider_d"], 0)

    def test_vocabulary_round_trip(self):
        vocab = Vocabulary.build(["a red bird", "a blue bird"], min_freq=1)
        ids = vocab.encode("a red penguin", 10)
        self.assertEqual(vocab.decode(ids[1:]), "a red <unk>")

    def test_decoders_and_beam_search(self):
        features = torch.randn(3, 512, 7, 7)
        tokens = torch.randint(4, 20, (3, 6))
        for kind in ("transformer", "lstm"):
            model = build_decoder(kind, 20).eval()
            self.assertEqual(model(features, tokens).shape, (3, 6, 20))
            greedy = beam_search(model, features, 1, 2, beam_size=1, max_len=5)
            beam = beam_search(model, features, 1, 2, beam_size=3, max_len=5)
            self.assertEqual(len(greedy), 3)
            self.assertEqual(len(beam), 3)


if __name__ == "__main__":
    unittest.main()
