"""Exact-formula invariants for validation-only single-branch searches."""

import json
import math
import unittest
from unittest.mock import patch

import torch

from daw_gad.scoring_base import single_branch_profiles
from daw_gad.scoring import (
    class_distance_prefixes, encode_prefix_states, euclidean_anchor_profiles,
)
from daw_gad.preprocessing import Affinity_Gated_Residual_Encoder


class SingleBranchTuningCoreTests(unittest.TestCase):
    def setUp(self):
        self.z = torch.tensor([[1., 0.], [0., 2.], [-1., 0.], [0., -3.],
                               [1., 1.], [0., 0.], [4., 2.], [-3., -1.]], dtype=torch.float64)
        self.x = torch.cat((self.z, self.z[:, :1] + 1), dim=1)
        self.normal = torch.tensor([0, 1, 4])
        self.anomaly = torch.tensor([3, 2, 7])
        self.taus = (.001, .1, 1., math.inf)

    def test_fixed_profiles_equal_prior_accepted_euclidean_formula(self):
        reference, _ = single_branch_profiles(self.z, self.x, self.normal, self.anomaly,
                                             self.taus, chunk_size=2)
        profiles, metadata = euclidean_anchor_profiles(
            self.z, self.x, self.normal, self.anomaly, self.taus, chunk_size=2)
        for tau in self.taus:
            for expected, value in zip(reference["euclidean"][tau], profiles[tau]):
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
        json.dumps(metadata, allow_nan=False)

    def test_query_subset_matches_full_profiles_and_preserves_order_and_duplicates(self):
        full, _ = euclidean_anchor_profiles(self.z, self.x, self.normal, self.anomaly, self.taus)
        queries = torch.tensor([6, 0, 3, 6, 1])
        subset, metadata = euclidean_anchor_profiles(
            self.z, self.x, self.normal, self.anomaly, self.taus, query_indices=queries, chunk_size=2)
        for tau in self.taus:
            for reference, values in zip(full[tau], subset[tau]):
                torch.testing.assert_close(values, reference[queries], rtol=1e-13, atol=1e-13)
        self.assertEqual(metadata["query_count"], len(queries))
        self.assertTrue(metadata["query_subset"])

    def test_all_K_prefixes_match_separate_full_evaluations(self):
        queries = torch.tensor([5, 2, 0, 6])
        prefixes = class_distance_prefixes(
            self.z, self.x, self.normal, self.anomaly, (3, 1, 2), self.taus,
            query_indices=queries, chunk_size=2)
        for k in (1, 2, 3):
            full, _ = euclidean_anchor_profiles(
                self.z, self.x, self.normal[:k], self.anomaly[:k], self.taus)
            for tau in self.taus:
                for expected, values in zip(full[tau], prefixes[k, tau]):
                    torch.testing.assert_close(values, expected[queries], rtol=1e-13, atol=1e-13)

    def test_only_maxK_distances_are_computed_for_each_query_chunk(self):
        original_cdist = torch.cdist
        with patch("daw_gad.scoring.torch.cdist", wraps=original_cdist) as cdist:
            class_distance_prefixes(self.z, self.x, self.normal, self.anomaly,
                                    (1, 2, 3), self.taus, query_indices=torch.tensor([1, 6, 0]),
                                    chunk_size=2)
        self.assertEqual(cdist.call_count, 4)  # Two query chunks, two classes.
        for call in cdist.call_args_list:
            self.assertEqual(call.args[1].shape[0], 3)
            self.assertLessEqual(call.args[0].shape[0], 2)

    def test_prefix_temperature_shift_prevents_small_prefix_underflow(self):
        z = torch.arange(8, dtype=torch.float64).unsqueeze(1)
        x = torch.tensor([[-1., 0.], [0., 1.], [1., 0.], [1., 0.],
                          [-1., 0.], [0., 1.], [1., 0.], [1., 0.]], dtype=torch.float64)
        profiles = class_distance_prefixes(z, x, torch.tensor([0, 1, 2]),
                                          torch.tensor([4, 5, 6]), (1, 2, 3), (1e-320,),
                                          query_indices=torch.tensor([3]))
        self.assertEqual(float(profiles[1, 1e-320][0][0]), 3.)
        self.assertEqual(float(profiles[2, 1e-320][0][0]), 2.)
        self.assertEqual(float(profiles[3, 1e-320][0][0]), 1.)
        for values in profiles.values():
            for value in values:
                self.assertTrue(bool(torch.isfinite(value).all()))

    def test_full_anchor_self_inclusion_single_anchor_and_zeros(self):
        z = torch.zeros(4, 2, dtype=torch.float64)
        profiles = class_distance_prefixes(z, z, torch.tensor([0]), torch.tensor([2]),
                                          (1,), self.taus)
        for values in profiles.values():
            for value in values:
                torch.testing.assert_close(value, torch.zeros(4, dtype=z.dtype), rtol=0, atol=0)
        profiles, _ = euclidean_anchor_profiles(self.z, self.x, torch.tensor([0]),
                                                torch.tensor([3]), self.taus)
        for gn, ga in profiles.values():
            self.assertEqual(float(gn[0]), 0.)
            self.assertEqual(float(ga[3]), 0.)

    def test_class_swap_chunk_and_low_precision_output(self):
        reference = class_distance_prefixes(self.z, self.x, self.normal, self.anomaly,
                                            (1, 3), self.taus)
        reverse = class_distance_prefixes(self.z, self.x, self.anomaly, self.normal,
                                          (1, 3), self.taus, chunk_size=1)
        for key in reference:
            torch.testing.assert_close(reference[key][0], reverse[key][1], rtol=1e-13, atol=1e-13)
            torch.testing.assert_close(reference[key][1], reverse[key][0], rtol=1e-13, atol=1e-13)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            profiles = class_distance_prefixes(self.z.to(dtype).requires_grad_(), self.x.to(dtype),
                                              self.normal, self.anomaly, (1, 3), (.001, 1.))
            for values in profiles.values():
                for value in values:
                    self.assertEqual(value.dtype, dtype)
                    self.assertFalse(value.requires_grad)
                    self.assertTrue(bool(torch.isfinite(value).all()))

    def test_encoder_matches_original_random_prefixes_and_does_not_mutate(self):
        generator = torch.Generator().manual_seed(919)
        for dtype in (torch.float32, torch.float64):
            states = [torch.randn(9, 5, generator=generator, dtype=dtype) for _ in range(6)]
            original = [state.clone() for state in states]
            references = list(states)
            for L in (1, 2, 3, 5):
                expected = Affinity_Gated_Residual_Encoder([state.clone() for state in states[:L + 1]])
                actual = encode_prefix_states(states, L)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for state, before, reference in zip(states, original, references):
                self.assertIs(state, reference)
                torch.testing.assert_close(state, before, rtol=0, atol=0)

    def test_encoder_zero_and_two_hop_hand_arithmetic(self):
        zeros = [torch.zeros(4, 2, dtype=torch.float64) for _ in range(4)]
        torch.testing.assert_close(encode_prefix_states(zeros, 3), zeros[0], rtol=0, atol=0)
        states = [torch.tensor([[1., 0.]], dtype=torch.float64),
                  torch.tensor([[1., 0.]], dtype=torch.float64),
                  torch.tensor([[0., 1.]], dtype=torch.float64)]
        cosine_hop1 = 1 / (1 + 1e-10) ** 2
        weight_hop2 = 1 / (math.exp(cosine_hop1) + 1)
        expected = states[0].new_tensor([[.5 + .5 * weight_hop2, .5 - .5 * weight_hop2]])
        torch.testing.assert_close(encode_prefix_states(states, 2), expected, rtol=0, atol=1e-15)
        differentiable = [state.clone().requires_grad_() for state in states]
        encode_prefix_states(differentiable, 2).sum().backward()
        self.assertTrue(all(state.grad is not None for state in differentiable))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_small_matrix_cuda_cpu_and_original_encoder_equivalence(self):
        cpu = class_distance_prefixes(self.z, self.x, self.normal, self.anomaly, (1, 3), self.taus)
        cuda = class_distance_prefixes(self.z.cuda(), self.x.cuda(), self.normal, self.anomaly,
                                      (1, 3), self.taus, chunk_size=2)
        for key in cpu:
            for left, right in zip(cpu[key], cuda[key]):
                torch.testing.assert_close(left, right.cpu(), rtol=1e-12, atol=1e-12)
        states = [self.z.cuda(), (self.z * 2).cuda(), self.z.flip(0).cuda()]
        expected = Affinity_Gated_Residual_Encoder([state.clone() for state in states])
        torch.testing.assert_close(encode_prefix_states(states, 2), expected, rtol=0, atol=0)

    def test_invalid_search_and_encoder_inputs(self):
        for ks in ((), (0,), (4,), (1, 1), (True,), (1.5,)):
            with self.subTest(ks=ks), self.assertRaises(ValueError):
                class_distance_prefixes(self.z, self.x, self.normal, self.anomaly, ks, self.taus)
        for queries in (torch.tensor([], dtype=torch.long), torch.tensor([8]), torch.tensor([1.])):
            with self.subTest(queries=queries), self.assertRaises(ValueError):
                class_distance_prefixes(self.z, self.x, self.normal, self.anomaly, (1,), self.taus,
                                        query_indices=queries)
        for L in (0, -1, 1.5, True, 4):
            with self.subTest(L=L), self.assertRaises(ValueError):
                encode_prefix_states([self.z, self.z], L)


if __name__ == "__main__":
    unittest.main()
