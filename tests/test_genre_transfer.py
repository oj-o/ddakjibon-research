"""Run with: python -m unittest discover -s tests -v"""
import json
import math
import random
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_genre_transfer as an
import genre_transfer as gt

DATA = ROOT / "data/transfer"
CUDA = torch.cuda.is_available()


def tiny(context=16, vocab=30):
    torch.manual_seed(0)
    return gt.CharLM(vocab_size=vocab, context=context, width=16, layers=2, heads=2, dropout=0.0)


class Evaluator(unittest.TestCase):
    def test_matches_evaluate_bpc_windowing(self):
        model, rng = tiny(), random.Random(1)
        for n in (2, 5, 16, 17, 63, 200):
            ids = [rng.randrange(1, 30) for _ in range(n)]
            got = gt.char_nll(model, ids, torch.device("cpu"))
            model.eval()
            want = []
            for start in range(1, n, 4):  # literal loop from evaluate_bpc.py, context 16
                end = min(start + 4, n)
                begin = max(0, end - 16)
                with torch.no_grad():
                    logits, _ = model(torch.tensor([ids[begin:end - 1]]))
                y = torch.tensor(ids[begin + 1:end])
                loss = F.cross_entropy(logits[0], y, reduction="none")
                want += loss[start - begin - 1:].tolist()
            self.assertEqual(len(got), n - 1)
            self.assertTrue(torch.allclose(got, torch.tensor(want, dtype=torch.float64), atol=1e-5))

    def test_model_is_causal(self):
        model = tiny().eval()
        a = torch.randint(1, 30, (1, 16))
        b = a.clone()
        b[0, 10:] = (b[0, 10:] + 1) % 30
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(a)[0][:, :10], model(b)[0][:, :10], atol=1e-6))


class NGram(unittest.TestCase):
    def setUp(self):
        rng = random.Random(2)
        self.a = [rng.randrange(1, 9) for _ in range(400)]
        self.b = [rng.randrange(1, 9) for _ in range(400)]

    def test_normalised_for_every_order(self):
        model = gt.WittenBell(4, 8)
        model.update(self.a)
        for k in range(4):
            total = sum(math.exp(-model.nll(self.b[:20] + [c])[k][-1].item()) for c in range(1, 9))
            self.assertAlmostEqual(total, 1.0, places=9)

    def test_removal_restores_model(self):
        model = gt.WittenBell(4, 8)
        model.update(self.a)
        before = model.nll(self.b)
        model.update(self.b)
        model.update(self.b, -1)
        for x, y in zip(before, model.nll(self.b)):
            self.assertTrue(torch.allclose(x, y))


class Sampling(unittest.TestCase):
    def test_windows_stay_inside_documents(self):
        docs = [[d] * (20 + d) for d in range(1, 6)]
        x, y = gt.Sampler(docs, 16, torch.device("cpu"), 3).batch(500)
        self.assertTrue(((x == x[:, :1]).all(1) & (y == x[:, :1]).all(1)).all())
        self.assertEqual(set(x[:, 0].tolist()), {1, 2, 3, 4, 5})


class Statistics(unittest.TestCase):
    def test_sign_flip(self):
        self.assertAlmostEqual(an.sign_flip([1.0] * 9), 2 / 512)
        self.assertAlmostEqual(an.sign_flip([1.0, -1.0]), 1.0)

    def test_bootstrap_interval_contains_mean(self):
        low, high = an.ci([0.1, 0.2, 0.3, 0.4])
        self.assertTrue(low < 0.25 < high)


@unittest.skipUnless(CUDA, "needs CUDA")
class Training(unittest.TestCase):
    def test_returns_best_state_not_last(self):
        model = tiny().cuda()
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        values = iter([1.0, 2.0, 3.0])
        sampler = gt.Sampler([[1, 2, 3, 4] * 20], 16, torch.device("cuda"), 1)
        best, step, _ = gt.train(model, sampler, 2, 1e-2, 4, lambda: next(values), 1, 0, 1, False, False)
        self.assertEqual((best, step), (1.0, 0))
        self.assertTrue(all(torch.equal(initial[k], v) for k, v in model.state_dict().items()))


@unittest.skipUnless(DATA.exists(), "needs data/transfer")
class Corpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exp = gt.Experiment(DATA)

    def test_no_document_crosses_roles(self):
        pre = {d["record_id"] for d in self.exp.pre_train}
        valid = {d["record_id"] for d in self.exp.pre_valid}
        held = {i for f in self.exp.folds for g in ("mystery", "control") for i in f[f"{g}_ids"]}
        self.assertFalse(pre & valid or pre & held or valid & held)
        for genre in ("mystery", "control"):
            for fold in range(9):
                train, val = self.exp.split(genre, fold)
                sets = [{d["work_key"] for d in x} for x in (train, val, self.exp.docs(genre, fold))]
                self.assertEqual([len(s) for s in sets], [7, 1, 1])
                self.assertEqual(len(set.union(*sets)), 9)

    def test_held_out_works_have_low_overlap(self):
        for f in self.exp.folds:
            self.assertLess(f["mystery_max_overlap"], 0.03)
            self.assertLess(f["control_max_overlap"], 0.03)


if __name__ == "__main__":
    unittest.main()
