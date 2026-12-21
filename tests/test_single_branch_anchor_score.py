"""Independent arithmetic for the single-branch attribute-attention scorer."""

import json
import math
import unittest

import torch

from daw_gad.scoring_base import (
    METRICS, _weights, score_from_profiles, single_branch_profiles,
)


class SingleBranchAnchorScoreTests(unittest.TestCase):
    def setUp(self):
        self.z = torch.tensor([[1., 0.], [0., 2.], [-1., 0.], [0., -3.],
                               [1., 1.], [0., 0.]], dtype=torch.float64)
        self.f = torch.tensor([[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.],
                               [0., -1., 0.], [1., 1., 0.], [0., 0., 0.]], dtype=torch.float64)
        self.normal, self.anomaly = torch.tensor([0, 1]), torch.tensor([2, 3])
        self.temperatures = (.001, .1, 1., math.inf)

    @staticmethod
    def cosine(left, right):
        scale = sum(value ** 2 for value in left) ** .5 * sum(value ** 2 for value in right) ** .5
        return 0. if scale == 0 else sum(x * y for x, y in zip(left, right)) / scale

    def test_all_distances_match_hand_computed_attributes_and_embeddings(self):
        profiles, _ = single_branch_profiles(self.z, self.f, self.normal, self.anomaly,
                                            self.temperatures, chunk_size=3)
        z, f = self.z.tolist(), self.f.tolist()
        self.assertEqual(set(profiles), set(METRICS))
        for tau in self.temperatures:
            for query in range(len(z)):
                for class_index, indices in enumerate((self.normal.tolist(), self.anomaly.tolist())):
                    q = [self.cosine(f[query], f[anchor]) for anchor in indices]
                    w = ([1.] * len(q) if math.isinf(tau)
                         else [math.exp((value - max(q)) / tau) for value in q])
                    w = [value / sum(w) for value in w]
                    for metric in METRICS:
                        if metric == "cosine":
                            d = [1 - self.cosine(z[query], z[anchor]) for anchor in indices]
                        elif metric == "euclidean":
                            d = [sum((x - y) ** 2 for x, y in zip(z[query], z[anchor])) ** .5
                                 for anchor in indices]
                        else:
                            d = [sum(abs(x - y) for x, y in zip(z[query], z[anchor]))
                                 for anchor in indices]
                        self.assertAlmostEqual(float(profiles[metric][tau][class_index][query]),
                                               sum(weight * distance for weight, distance in zip(w, d)),
                                               places=13)

    def test_all_zero_and_equal_distances_are_neutral(self):
        zeros = torch.zeros(4, 3, dtype=torch.float64)
        profiles, _ = single_branch_profiles(zeros, zeros, torch.tensor([0]), torch.tensor([1]),
                                            self.temperatures)
        for values in profiles.values():
            for gn, ga in values.values():
                torch.testing.assert_close(score_from_profiles(gn, ga), torch.zeros(4, dtype=zeros.dtype))
                torch.testing.assert_close(score_from_profiles(gn, ga, "relative"),
                                           torch.full((4,), .5, dtype=zeros.dtype))

    def test_score_formulas_and_relative_overflow_stability(self):
        gn = torch.tensor([0., 2., 4., 5., 1e308], dtype=torch.float64)
        ga = torch.tensor([0., 2., 0., 15., 1e308], dtype=torch.float64)
        torch.testing.assert_close(score_from_profiles(gn, ga, "relative"),
                                   gn.new_tensor([.5, .5, 1., .25, .5]))
        torch.testing.assert_close(score_from_profiles(gn[:4], ga[:4], rho=2),
                                   gn.new_tensor([0., -2., 4., -25.]))

    def test_class_swap_reverses_difference_and_complements_relative(self):
        forward, metadata = single_branch_profiles(self.z, self.f, self.normal, self.anomaly,
                                                  self.temperatures)
        reverse, swapped = single_branch_profiles(self.z, self.f, self.anomaly, self.normal,
                                                 self.temperatures)
        for metric in METRICS:
            for tau in self.temperatures:
                gn, ga = forward[metric][tau]
                swapped_gn, swapped_ga = reverse[metric][tau]
                torch.testing.assert_close(swapped_gn, ga, rtol=0, atol=0)
                torch.testing.assert_close(swapped_ga, gn, rtol=0, atol=0)
                torch.testing.assert_close(score_from_profiles(swapped_gn, swapped_ga),
                                           -score_from_profiles(gn, ga), rtol=0, atol=0)
                torch.testing.assert_close(score_from_profiles(swapped_gn, swapped_ga, "relative"),
                                           1 - score_from_profiles(gn, ga, "relative"))
        for tau in self.temperatures:
            self.assertEqual(metadata["temperature_stats"][str(tau)]["normal"],
                             swapped["temperature_stats"][str(tau)]["anomaly"])

    def test_temperature_controls_concentration_and_infinity_is_uniform(self):
        q = torch.tensor([[1., .4, -.1], [.3, .1, .1]], dtype=torch.float64)
        maxima = []
        for tau in (.001, .01, .1, 1., 10., math.inf):
            weights = _weights(q, tau)
            torch.testing.assert_close(weights.sum(1), torch.ones(2, dtype=q.dtype))
            maxima.append(weights.max(1).values)
            self.assertTrue(bool((weights[:, :-1] >= weights[:, 1:]).all()))
        for left, right in zip(maxima[:-1], maxima[1:]):
            self.assertTrue(bool((left >= right).all()))
        torch.testing.assert_close(_weights(q, math.inf), torch.full_like(q, 1 / 3), rtol=0, atol=0)
        _, metadata = single_branch_profiles(self.z, self.f, self.normal, self.anomaly, (math.inf,))
        json.dumps(metadata, allow_nan=False)
        for class_stats in metadata["temperature_stats"]["inf"].values():
            self.assertEqual(class_stats["gain_mean"], 1.)
            self.assertEqual(class_stats["gain_median"], 1.)

    def test_single_anchor_and_unequal_classes_include_self(self):
        profiles, _ = single_branch_profiles(self.z, self.f, torch.tensor([0]),
                                            torch.tensor([2, 3]), self.temperatures)
        for tau in self.temperatures:
            self.assertEqual(float(profiles["euclidean"][tau][0][0]), 0.)
            self.assertEqual(float(profiles["manhattan"][tau][0][0]), 0.)
            self.assertEqual(float(profiles["cosine"][tau][0][0]), 0.)

    def test_chunk_dtype_device_and_tiny_temperature(self):
        reference, _ = single_branch_profiles(self.z, self.f, self.normal, self.anomaly,
                                             self.temperatures)
        for chunk_size in (1, 2, 3, 4096):
            actual, _ = single_branch_profiles(self.z, self.f, self.normal, self.anomaly,
                                              self.temperatures, chunk_size)
            for metric in METRICS:
                for tau in self.temperatures:
                    for expected, value in zip(reference[metric][tau], actual[metric][tau]):
                        torch.testing.assert_close(value, expected, rtol=1e-13, atol=1e-13)
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            actual, metadata = single_branch_profiles(self.z.to(dtype).requires_grad_(), self.f.to(dtype),
                                                     self.normal, self.anomaly, (1e-320, 1e300))
            json.dumps(metadata, allow_nan=False)
            for values in actual.values():
                for profiles in values.values():
                    for profile in profiles:
                        self.assertEqual(profile.dtype, dtype)
                        self.assertEqual(profile.device, self.z.device)
                        self.assertFalse(profile.requires_grad)
                        self.assertTrue(bool(torch.isfinite(profile).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cpu_cuda_equivalence(self):
        cpu, _ = single_branch_profiles(self.z, self.f, self.normal, self.anomaly, self.temperatures)
        cuda, _ = single_branch_profiles(self.z.cuda(), self.f.cuda(), self.normal, self.anomaly,
                                        self.temperatures, chunk_size=3)
        for metric in METRICS:
            for tau in self.temperatures:
                for left, right in zip(cpu[metric][tau], cuda[metric][tau]):
                    torch.testing.assert_close(left, right.cpu(), rtol=1e-12, atol=1e-12)

    def test_invalid_profile_inputs(self):
        base = dict(embedding=self.z, affinity_features=self.f,
                    normal_indices=self.normal, anomaly_indices=self.anomaly,
                    temperatures=self.temperatures)
        cases = ({"embedding": self.z.long()}, {"affinity_features": self.f[:-1]},
                 {"normal_indices": torch.tensor([], dtype=torch.long)},
                 {"normal_indices": torch.tensor([0, 0])},
                 {"normal_indices": torch.tensor([0., 1.])},
                 {"normal_indices": torch.tensor([0, 6])},
                 {"anomaly_indices": torch.tensor([1, 3])},
                 {"temperatures": ()}, {"temperatures": (.1, .1)},
                 {"temperatures": (0.,)}, {"temperatures": (math.nan,)},
                 {"temperatures": (True,)}, {"chunk_size": 0}, {"chunk_size": True})
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                single_branch_profiles(**{**base, **case})

    def test_invalid_score_inputs(self):
        base = dict(GN=torch.ones(3), GA=torch.ones(3))
        cases = ({"GA": torch.ones(2)}, {"GA": torch.ones(3).double()},
                 {"GA": -torch.ones(3)}, {"GN": torch.ones(1, 3)},
                 {"GA": torch.full((3,), math.inf)}, {"kind": "rank"},
                 {"rho": 0}, {"rho": math.nan}, {"rho": True})
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValueError):
                score_from_profiles(**{**base, **case})


if __name__ == "__main__":
    unittest.main()
