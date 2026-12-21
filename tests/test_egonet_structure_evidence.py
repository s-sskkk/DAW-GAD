"""Small exact topology checks; no real dataset or learned model is loaded."""

import hashlib
import json
from pathlib import Path
import unittest

import networkx as nx
import numpy as np
import scipy.sparse as sp

from daw_gad.structure import (
    counts_from_network, egonet_residual_from_counts, normalize_network,
    source_metadata, topology_evidence,
)


def reference(network):
    # The original small-graph probe's exact normalization and arithmetic.
    adjacency = sp.csr_matrix(network)
    adjacency = adjacency.maximum(adjacency.T).astype(bool).astype(np.int8)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.sort_indices()
    graph = nx.from_scipy_sparse_array(adjacency, create_using=nx.Graph)
    degree = np.array([graph.degree(i) for i in range(adjacency.shape[0])], dtype=np.int64)
    mapping = nx.triangles(graph)
    triangles = np.array([mapping[i] for i in range(adjacency.shape[0])], dtype=np.int64)
    x, y = np.log1p(degree), np.log1p(degree + triangles)
    if np.ptp(x) == 0:
        alpha, beta = 0., float(np.mean(y))
    else:
        alpha, beta = np.linalg.lstsq(np.column_stack([x, np.ones(x.size)]), y, rcond=None)[0]
    residual = np.abs(y - (alpha * x + beta))
    if not np.any(triangles):
        residual = np.zeros_like(y)
    return degree, triangles, residual


class EgonetStructureEvidenceTests(unittest.TestCase):
    def assert_reference(self, adjacency, backend="dotnet"):
        expected_degree, expected_triangles, expected_residual = reference(adjacency)
        evidence, degree, triangles, metadata = topology_evidence(adjacency, backend=backend)
        np.testing.assert_array_equal(degree, expected_degree)
        np.testing.assert_array_equal(triangles, expected_triangles)
        np.testing.assert_allclose(evidence["egonet_residual"], expected_residual, rtol=0, atol=1e-12)
        self.assertEqual(degree.dtype, np.int64)
        self.assertEqual(triangles.dtype, np.int64)
        self.assertEqual(metadata["triangle_count"], int(triangles.sum() // 3))
        json.dumps(metadata, allow_nan=False)
        return evidence, degree, triangles, metadata

    def test_triangle_and_egonet_edge_definition(self):
        evidence, degree, triangles, metadata = self.assert_reference(sp.csr_matrix(np.ones((3, 3))))
        np.testing.assert_array_equal(degree, [2, 2, 2])
        np.testing.assert_array_equal(triangles, [1, 1, 1])
        np.testing.assert_array_equal(degree + triangles, [3, 3, 3])
        np.testing.assert_array_equal(evidence["egonet_residual"], np.zeros(3))
        self.assertTrue(metadata["degenerate_constant_degree"])

    def test_star_isolates_triangle_free_exact_zero(self):
        graph = nx.star_graph(5)
        graph.add_nodes_from([6, 7])
        evidence, degree, triangles, metadata = self.assert_reference(nx.to_scipy_sparse_array(graph))
        np.testing.assert_array_equal(evidence["egonet_residual"], np.zeros(8))
        np.testing.assert_array_equal(triangles, np.zeros(8, dtype=np.int64))
        self.assertEqual(metadata["triangle_free_nodes"], 8)
        self.assertEqual(degree[-1], 0)

    def test_empty_edges_single_node(self):
        evidence, degree, triangles, _ = self.assert_reference(sp.csr_matrix((1, 1)))
        np.testing.assert_array_equal(degree, [0])
        np.testing.assert_array_equal(triangles, [0])
        np.testing.assert_array_equal(evidence["degree_tail"], [0.])

    def test_random_weighted_directional_input(self):
        for seed in (4, 17, 86):
            generator = np.random.RandomState(seed)
            dense = (generator.rand(29, 29) < .12) * generator.uniform(.2, 3., (29, 29))
            self.assert_reference(sp.csr_matrix(dense))

    def test_duplicates_loops_and_union_preserve_indices(self):
        rows = [0, 0, 1, 2, 2, 3, 3]
        cols = [1, 1, 2, 0, 2, 3, 1]
        network = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(6, 6))
        before = network.copy()
        _, degree, triangles, _ = self.assert_reference(network)
        np.testing.assert_array_equal(degree, [2, 3, 2, 1, 0, 0])
        np.testing.assert_array_equal(triangles, [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(network.row, before.row)
        np.testing.assert_array_equal(network.data, before.data)

    def test_constant_degree_mixed_triangles_intercept_fallback(self):
        graph = nx.disjoint_union(nx.complete_graph(3), nx.cycle_graph(4))
        evidence, _, _, metadata = self.assert_reference(nx.to_scipy_sparse_array(graph))
        expected_intercept = float(np.mean(np.log1p([3, 3, 3, 2, 2, 2, 2])))
        self.assertEqual(metadata["fit_alpha"], 0.)
        self.assertEqual(metadata["fit_intercept"], expected_intercept)
        self.assertGreater(float(np.ptp(evidence["egonet_residual"])), 0.)

    def test_compiled_and_python_reference_exact(self):
        graph = nx.fast_gnp_random_graph(61, .18, seed=72)
        adjacency = nx.to_scipy_sparse_array(graph)
        _, degree, triangles, metadata = self.assert_reference(adjacency)
        other_degree, other_triangles, other_metadata = counts_from_network(adjacency, backend="python")
        np.testing.assert_array_equal(degree, other_degree)
        np.testing.assert_array_equal(triangles, other_triangles)
        self.assertEqual(metadata["backend"], "dotnet_csharp_exact")
        self.assertEqual(other_metadata["backend"], "python_reference_exact")

    def test_degree_tail_inclusive_empirical_ties(self):
        adjacency = nx.to_scipy_sparse_array(nx.star_graph(3))
        evidence, _, _, _ = topology_evidence(adjacency)
        np.testing.assert_allclose(evidence["degree_tail"], -np.log([.25, .75, .75, .75]), rtol=0, atol=1e-12)

    def test_source_provenance_and_reconstruct_from_counts(self):
        metadata = source_metadata()
        source = Path(metadata["source_file"])
        self.assertEqual(metadata["source_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
        evidence, degree, triangles, _ = topology_evidence(nx.to_scipy_sparse_array(nx.complete_graph(5)))
        residual, fit = egonet_residual_from_counts(degree, triangles)
        np.testing.assert_array_equal(residual, evidence["egonet_residual"])
        self.assertFalse(fit["uses_X_H1_Z_for_evidence"])

    def test_invalid_inputs_and_signed_weight_union(self):
        for invalid in (sp.csr_matrix((0, 0)), sp.csr_matrix((2, 3))):
            with self.assertRaises(ValueError):
                normalize_network(invalid)
        with self.assertRaises(TypeError):
            normalize_network(np.eye(2))
        with self.assertRaises(ValueError):
            normalize_network(sp.csr_matrix([[0., np.nan], [0., 0.]]))
        for degree, triangles in (([1., 1.], [0, 0]), ([0, 1], [1, 0]), ([1, -1], [0, 0])):
            with self.assertRaises(ValueError):
                egonet_residual_from_counts(degree, triangles)
        adjacency = normalize_network(sp.csr_matrix([[0., -2.], [0., 0.]]))
        np.testing.assert_array_equal(adjacency.toarray(), [[0, 1], [1, 0]])


if __name__ == "__main__":
    unittest.main()
