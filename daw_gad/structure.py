"""Exact, label-free egonet structural evidence with linear graph storage.

Only topology is used.  The compiled worker orients each simple edge by
``(degree, node_id)`` and enumerates each triangle once.  It never forms A**2.
On this Windows installation the existing .NET C# compiler is used; no new
Python dependency is required.  ``backend='python'`` is a small-graph reference.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

import numpy as np
import scipy.sparse as sp


_INT32_MAX = np.iinfo(np.int32).max
_INPUT_MAGIC = b"EGONET01"
_OUTPUT_MAGIC = b"EGOTRI01"

# This code uses only the .NET runtime supplied with Windows.  All graph-sized
# storage is one-dimensional CSR/vector storage, and counts are signed int64.
_CSHARP_SOURCE = r'''
using System;
using System.IO;
using System.Diagnostics;

public static class ExactEgonetTriangles {
    static void ReadArray(FileStream stream, Array target, int itemBytes) {
        byte[] buffer = new byte[1 << 20];
        long total = (long)target.Length * itemBytes;
        long offset = 0;
        while (offset < total) {
            int wanted = (int)Math.Min(buffer.Length, total - offset);
            int filled = 0;
            while (filled < wanted) {
                int got = stream.Read(buffer, filled, wanted - filled);
                if (got == 0) throw new EndOfStreamException();
                filled += got;
            }
            Buffer.BlockCopy(buffer, 0, target, checked((int)offset), wanted);
            offset += wanted;
        }
    }
    static void WriteArray(FileStream stream, Array source, int itemBytes) {
        byte[] buffer = new byte[1 << 20];
        long total = (long)source.Length * itemBytes;
        long offset = 0;
        while (offset < total) {
            int wanted = (int)Math.Min(buffer.Length, total - offset);
            Buffer.BlockCopy(source, checked((int)offset), buffer, 0, wanted);
            stream.Write(buffer, 0, wanted);
            offset += wanted;
        }
    }
    static bool Forward(int u, int v, int[] degree) {
        return degree[u] < degree[v] || (degree[u] == degree[v] && u < v);
    }
    public static int Main(string[] args) {
        try {
            if (args.Length != 2) throw new ArgumentException("input and output paths required");
            Stopwatch timer = Stopwatch.StartNew();
            int n, nnz;
            int[] ptr, indices;
            using (FileStream input = File.OpenRead(args[0])) {
                BinaryReader reader = new BinaryReader(input);
                string magic = System.Text.Encoding.ASCII.GetString(reader.ReadBytes(8));
                if (magic != "EGONET01") throw new InvalidDataException("bad input magic");
                n = reader.ReadInt32(); nnz = reader.ReadInt32();
                if (n < 1 || nnz < 0) throw new InvalidDataException("invalid shape");
                ptr = new int[n + 1]; indices = new int[nnz];
                ReadArray(input, ptr, 4); ReadArray(input, indices, 4);
                if (input.Position != input.Length || ptr[0] != 0 || ptr[n] != nnz)
                    throw new InvalidDataException("invalid CSR payload");
            }
            int[] degree = new int[n];
            int[] forwardPtr = new int[n + 1];
            for (int u = 0; u < n; ++u) degree[u] = ptr[u + 1] - ptr[u];
            for (int u = 0; u < n; ++u) {
                int count = 0;
                for (int p = ptr[u]; p < ptr[u + 1]; ++p)
                    if (Forward(u, indices[p], degree)) ++count;
                forwardPtr[u + 1] = checked(forwardPtr[u] + count);
            }
            if ((long)forwardPtr[n] * 2 != nnz)
                throw new InvalidDataException("input is not simple symmetric CSR");
            if (n >= 5000)
                Console.WriteLine("{\"stage\":\"forward_csr\",\"nodes\":" + n +
                                  ",\"edges\":" + forwardPtr[n] + "}");
            int[] forward = new int[forwardPtr[n]];
            for (int u = 0; u < n; ++u) {
                int dest = forwardPtr[u];
                for (int p = ptr[u]; p < ptr[u + 1]; ++p)
                    if (Forward(u, indices[p], degree)) forward[dest++] = indices[p];
            }
            // The full symmetric neighbor list is not needed during enumeration.
            indices = null; ptr = null; degree = null;
            GC.Collect();
            int[] marker = new int[n];
            long[] triangles = new long[n];
            long totalTriangles = 0;
            for (int u = 0; u < n; ++u) {
                int stamp = u + 1;
                for (int p = forwardPtr[u]; p < forwardPtr[u + 1]; ++p)
                    marker[forward[p]] = stamp;
                for (int p = forwardPtr[u]; p < forwardPtr[u + 1]; ++p) {
                    int v = forward[p];
                    for (int q = forwardPtr[v]; q < forwardPtr[v + 1]; ++q) {
                        int w = forward[q];
                        if (marker[w] == stamp) {
                            ++triangles[u]; ++triangles[v]; ++triangles[w];
                            ++totalTriangles;
                        }
                    }
                }
                if (n >= 5000 && ((u + 1) % 5000 == 0 || u + 1 == n))
                    Console.WriteLine("{\"stage\":\"triangles\",\"completed_nodes\":" + (u + 1) +
                                      ",\"nodes\":" + n + ",\"elapsed_ms\":" + timer.ElapsedMilliseconds + "}");
            }
            using (FileStream output = File.Create(args[1])) {
                BinaryWriter writer = new BinaryWriter(output);
                writer.Write(System.Text.Encoding.ASCII.GetBytes("EGOTRI01"));
                writer.Write(n); writer.Flush();
                WriteArray(output, triangles, 8);
            }
            Console.WriteLine("{\"triangle_count\":" + totalTriangles +
                              ",\"elapsed_ms\":" + timer.ElapsedMilliseconds + "}");
            return 0;
        } catch (Exception error) {
            Console.Error.WriteLine(error.ToString());
            return 1;
        }
    }
}
'''


def _sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_metadata():
    """JSON-ready provenance for caching evidence without loading any graph."""
    return {
        "source_file": str(Path(__file__).resolve()),
        "source_sha256": _sha(__file__),
        "triangle_worker_source_sha256": hashlib.sha256(_CSHARP_SOURCE.encode("utf-8")).hexdigest(),
    }


def normalize_network(network):
    """Return a simple binary symmetric CSR, preserving isolated node indices.

    A nonzero matrix entry is an edge, irrespective of its weight or direction.
    Duplicate sparse entries are coalesced using SciPy matrix semantics first.
    """
    if not sp.issparse(network):
        raise TypeError("network must be a SciPy sparse matrix or sparse array")
    if network.ndim != 2 or network.shape[0] != network.shape[1] or network.shape[0] == 0:
        raise ValueError("network must be a nonempty square sparse matrix")
    if network.shape[0] >= _INT32_MAX:
        raise ValueError("the compiled CSR backend requires fewer than 2^31-1 nodes")
    adjacency = sp.csr_matrix(network, copy=True)
    adjacency.sum_duplicates()
    if not np.all(np.isfinite(adjacency.data)):
        raise ValueError("network contains nonfinite weights")
    adjacency.eliminate_zeros()
    if np.any(adjacency.diagonal()):
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()
    adjacency.data = np.ones(adjacency.nnz, dtype=np.int8)
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    adjacency.sum_duplicates()
    adjacency.sort_indices()
    if adjacency.nnz > _INT32_MAX // 4:
        # .NET Buffer.BlockCopy uses a signed int byte offset.  This is over
        # 268 million undirected edges, well beyond the current datasets.
        raise ValueError("CSR payload exceeds the compiled backend's 2 GiB array limit")
    return adjacency


def _compiler_path():
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    candidates = [system_root / "Microsoft.NET" / arch / "v4.0.30319" / "csc.exe"
                  for arch in ("Framework64", "Framework")]
    located = shutil.which("csc")
    if located:
        candidates.append(Path(located))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError("No existing .NET C# compiler found; use backend='python' only for small graphs")


def _subprocess_options():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _compiled_worker():
    compiler = _compiler_path()
    source_digest = hashlib.sha256(_CSHARP_SOURCE.encode("utf-8")).hexdigest()
    cache = Path(tempfile.gettempdir()) / "daw_gad_exact_egonet" / source_digest
    cache.mkdir(parents=True, exist_ok=True)
    executable, source, manifest = (cache / "triangles.exe", cache / "triangles.cs", cache / "build.json")
    if executable.is_file() and manifest.is_file():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (saved.get("worker_source_sha256") == source_digest
                and saved.get("executable_sha256") == _sha(executable)):
            return executable, saved
    source.write_text(_CSHARP_SOURCE, encoding="utf-8")
    command = [str(compiler), "/nologo", "/optimize+", "/platform:x64", "/target:exe",
               "/out:" + str(executable), str(source)]
    completed = subprocess.run(command, capture_output=True, text=True, **_subprocess_options())
    if completed.returncode:
        raise RuntimeError("C# triangle worker compilation failed: " + completed.stdout + completed.stderr)
    saved = {"worker_source_sha256": source_digest, "compiler_path": str(compiler),
             "compiler_sha256": _sha(compiler), "executable_sha256": _sha(executable),
             "compiler_flags": ["/optimize+", "/platform:x64", "/target:exe"]}
    manifest.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return executable, saved


def _dotnet_triangles(adjacency):
    executable, build_metadata = _compiled_worker()
    n = adjacency.shape[0]
    with tempfile.TemporaryDirectory(prefix="daw_gad_egonet_") as temporary:
        input_path, output_path = Path(temporary) / "csr.bin", Path(temporary) / "triangles.bin"
        with input_path.open("wb") as stream:
            stream.write(_INPUT_MAGIC)
            stream.write(struct.pack("<ii", n, adjacency.nnz))
            np.asarray(adjacency.indptr, dtype="<i4").tofile(stream)
            np.asarray(adjacency.indices, dtype="<i4").tofile(stream)
        # Forward at most one short progress line per 5000 nodes.  Reading the
        # pipe continuously also avoids accumulating worker output in memory.
        worker_metadata = None
        with subprocess.Popen([str(executable), str(input_path), str(output_path)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, **_subprocess_options()) as process:
            for line in process.stdout:
                message = json.loads(line)
                if "stage" in message:
                    print(json.dumps({"egonet_triangle_progress": message}), flush=True)
                else:
                    worker_metadata = message
            error = process.stderr.read()
            if process.wait():
                raise RuntimeError("Exact triangle worker failed: " + error)
        if worker_metadata is None:
            raise RuntimeError("Triangle worker did not report a completion record")
        with output_path.open("rb") as stream:
            if stream.read(8) != _OUTPUT_MAGIC or struct.unpack("<i", stream.read(4))[0] != n:
                raise RuntimeError("Triangle worker output has an invalid header")
            triangles = np.fromfile(stream, dtype="<i8", count=n)
            if triangles.size != n or stream.read(1):
                raise RuntimeError("Triangle worker output has an invalid length")
    worker_metadata.update(build_metadata)
    return triangles, worker_metadata


def _python_triangles(adjacency):
    """Same oriented algorithm as the compiled backend, for small tests only."""
    if adjacency.shape[0] > 5000 or adjacency.nnz > 200000:
        raise ValueError("Python reference backend is restricted to small graphs")
    degree = np.diff(adjacency.indptr)
    forward = []
    for u in range(adjacency.shape[0]):
        neighbors = adjacency.indices[adjacency.indptr[u]:adjacency.indptr[u + 1]]
        forward.append(neighbors[(degree[u] < degree[neighbors])
                                 | ((degree[u] == degree[neighbors]) & (u < neighbors))])
    triangles = np.zeros(adjacency.shape[0], dtype=np.int64)
    marker = np.zeros(adjacency.shape[0], dtype=np.int64)
    for u, neighbors in enumerate(forward):
        marker[neighbors] = u + 1
        for v in neighbors:
            for w in forward[v]:
                if marker[w] == u + 1:
                    triangles[u] += 1
                    triangles[v] += 1
                    triangles[w] += 1
    return triangles, {"triangle_count": int(triangles.sum() // 3)}


def counts_from_network(network, *, backend="auto"):
    """Return ``degree, per_node_triangles, metadata`` without a dense graph.

    ``auto`` uses the installed C# compiler/runtime.  Memory is O(N+M), with
    one forward-neighbor array and one marker vector during triangle counting.
    """
    if backend not in ("auto", "dotnet", "python"):
        raise ValueError("backend must be 'auto', 'dotnet', or 'python'")
    started = time.perf_counter()
    adjacency = normalize_network(network)
    degree = np.diff(adjacency.indptr).astype(np.int64)
    if backend == "python":
        triangles, worker = _python_triangles(adjacency)
        actual_backend = "python_reference_exact"
    else:
        triangles, worker = _dotnet_triangles(adjacency)
        actual_backend = "dotnet_csharp_exact"
    if np.any(triangles < 0) or int(triangles.sum()) % 3:
        raise RuntimeError("Triangle worker returned inconsistent counts")
    if np.any(triangles > degree * (degree - 1) // 2):
        raise RuntimeError("Triangle counts exceed the per-node combinatorial bound")
    metadata = {
        **source_metadata(), "backend": actual_backend,
        "simple_undirected_graph": True, "self_loops_removed": True,
        "unweighted": True, "symmetrization": "union of nonzero directed entries",
        "node_count": int(adjacency.shape[0]), "edge_count": int(adjacency.nnz // 2),
        "triangle_count": int(triangles.sum() // 3),
        "triangle_algorithm": "degree/node-id oriented CSR forward-neighbor marking; count each triangle once and increment all three endpoints",
        "memory_complexity": "O(N+M); no dense adjacency, adjacency square, or NetworkX graph",
        "uses_X_H1_Z_for_evidence": False,
        "elapsed_seconds": float(time.perf_counter() - started), "worker": worker,
    }
    return degree, triangles, metadata


def _validate_counts(degree, triangles):
    degree, triangles = np.asarray(degree), np.asarray(triangles)
    if degree.ndim != 1 or not degree.size or triangles.shape != degree.shape:
        raise ValueError("degree and triangles must be nonempty vectors of equal length")
    for name, value in (("degree", degree), ("triangles", triangles)):
        if (not np.issubdtype(value.dtype, np.integer) or np.any(value < 0)
                or np.any(value > _INT32_MAX * (_INT32_MAX - 1) // 2)):
            raise ValueError(name + " must contain nonnegative integer counts")
    degree, triangles = degree.astype(np.int64, copy=False), triangles.astype(np.int64, copy=False)
    if np.any(degree >= _INT32_MAX) or np.any(triangles > degree * (degree - 1) // 2):
        raise ValueError("counts exceed the simple graph combinatorial bound")
    return degree, triangles


def egonet_residual_from_counts(degree, triangles):
    """Reproduce the existing probe's float64 OLS absolute log residual."""
    degree, triangles = _validate_counts(degree, triangles)
    x, y = np.log1p(degree), np.log1p(degree + triangles)
    constant = bool(np.ptp(x) == 0)
    if constant:
        alpha, beta = 0., float(np.mean(y))
    else:
        design = np.column_stack([x, np.ones(x.size)])
        alpha, beta = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = np.abs(y - (alpha * x + beta))
    triangle_free = bool(not np.any(triangles))
    if triangle_free:
        residual = np.zeros_like(y)
    return residual, {
        "fit_alpha": float(alpha), "fit_intercept": float(beta),
        "fit_scope": "all topology nodes; ordinary least squares without labels",
        "egonet_definition": "edges in subgraph induced by node plus its neighbors: degree+triangles",
        "degenerate_constant_degree": constant,
        "egonet_residual_uninformative_triangle_free": triangle_free,
        "degree_zero_or_one_nodes": int(np.sum(degree <= 1)),
        "triangle_free_nodes": int(np.sum(triangles == 0)),
        "uses_X_H1_Z_for_evidence": False,
    }


def topology_evidence(network, *, backend="auto"):
    """Drop-in evidence schema of ``probe_topology_anchor.topology_evidence``."""
    degree, triangles, count_metadata = counts_from_network(network, backend=backend)
    residual, fit_metadata = egonet_residual_from_counts(degree, triangles)
    _, inverse, counts = np.unique(degree, return_inverse=True, return_counts=True)
    cumulative = np.cumsum(counts)
    left = cumulative[inverse] / degree.size
    right = (degree.size - cumulative[inverse] + counts[inverse]) / degree.size
    tail = -np.log(np.minimum(left, right))
    return {"egonet_residual": residual, "degree_tail": tail}, degree, triangles, {
        **count_metadata, **fit_metadata,
    }


egonet_structure_evidence = topology_evidence
