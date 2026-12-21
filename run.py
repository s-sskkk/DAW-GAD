"""Run the complete improved method with frozen per-dataset parameters.

All imports and default paths belong to this independent project. Labels are
loaded only after inference, for optional evaluation; no parameter search runs.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import scipy
import scipy.io as sio
import scipy.sparse as sp
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from daw_gad.anchors import weighted_rank_anchor_order
from daw_gad.encoder import embedding_stream
from daw_gad.preprocessing import preprocess_features, process_adj, set_seed
from daw_gad.scoring import euclidean_anchor_profiles
from daw_gad.structure import counts_from_network, egonet_residual_from_counts

ROOT = Path(__file__).resolve().parent
DATASETS = ('cora', 'Amazon', 'tolokers', 'elliptic', 'questions', 'tfinance', 'YelpChi')
TUNED_SIX = ('Amazon', 'tolokers', 'elliptic', 'questions', 'tfinance', 'YelpChi')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def as_array(tensor):
    return tensor.detach().cpu().numpy().copy()


def parameters(document, dataset):
    source = document['datasets'][dataset]
    if source.get('family') != 'egonet_residual':
        raise ValueError('This project supports the new egonet evidence only')
    for key in ('L', 'K'):
        if isinstance(source[key], bool) or not isinstance(source[key], int) or source[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    for key in ('lambda_weight', 'temperature', 'rho'):
        v = source[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(key + ' must be finite')
    if not 0 <= source['lambda_weight'] <= 1 or min(source['temperature'], source['rho']) <= 0:
        raise ValueError('Invalid lambda, temperature or rho')
    return source


def graph_without_labels(path, dataset):
    data = sio.loadmat(path, variable_names=('Network', 'Attributes'))
    network = data['Network']
    attributes = sp.lil_matrix(data['Attributes'])
    if network.ndim != 2 or network.shape[0] != network.shape[1] or network.shape[0] != attributes.shape[0]:
        raise ValueError('Network and Attributes have incompatible shapes')
    if dataset in ('cora', 'Amazon', 'tolokers', 'elliptic', 'tfinance'):
        attributes = preprocess_features(attributes)
    # YelpChi's original experiment uses raw attributes and no added self-loops.
    # Other datasets retain their own historical preprocessing and loops.
    normalized = process_adj(network if dataset == 'YelpChi' else network + sp.eye(network.shape[0]))
    return network, normalized, attributes.toarray()


def get_encoding(dataset, spec, provenance, adjacency, attributes, device, mode):
    if mode == 'recorded' and provenance['encoding']:
        values = []
        for name in ('raw', 'z_L' + str(spec['L'])):
            record = provenance['encoding'].get(name)
            if record is None:
                raise ValueError('The recorded encoding does not contain the requested L; use --encoding-source fresh')
            path = ROOT / record['path']
            if sha256(path) != record['sha256']:
                raise ValueError('Recorded label-free encoding checksum mismatch: ' + name)
            values.append(torch.from_numpy(np.load(path, mmap_mode='c', allow_pickle=False)).to(device))
        raw, z = values
        if raw.shape != attributes.shape or z.shape != raw.shape:
            raise ValueError('Recorded representation shape mismatch')
        return raw, z, 'verified recorded label-free native encoding'
    # Cora/Amazon had no native encoding bank; reproduce their original CPU
    # encoder from the graph even when --encoding-source recorded is requested.
    stream = embedding_stream(adjacency, attributes, (spec['L'],), device)
    _, raw, one, z = next(stream)
    stream.close()
    del stream, one
    return raw, z, 'fresh streaming propagation from Network and Attributes'


def get_structure(dataset, provenance, network, mode, backend):
    if mode == 'cached':
        path = ROOT / 'reference_cache/structure' / (dataset + '.npz')
        if sha256(path) != provenance['structure_cache_sha256']:
            raise ValueError('Structural count cache checksum mismatch')
        with np.load(path, allow_pickle=False) as bank:
            degree, triangles = bank['degree'].copy(), bank['triangles'].copy()
        metadata = {'count_source': 'verified exact topology count cache'}
    else:
        degree, triangles, metadata = counts_from_network(network, backend=backend)
        metadata['count_source'] = 'recomputed from the input Network'
    if len(degree) != network.shape[0]:
        raise ValueError('Structural count vector length mismatch')
    residual, fit = egonet_residual_from_counts(degree, triangles)
    return residual, degree, triangles, {**metadata, **fit}


def load_splits(dataset, n):
    with np.load(ROOT / 'configs/splits' / (dataset + '.npz'), allow_pickle=False) as bank:
        val, test = bank['validation_mask'].copy(), bank['test_mask'].copy()
    if (val.dtype != np.bool_ or test.dtype != np.bool_ or val.shape != (n,) or test.shape != (n,)
            or np.any(val & test) or not np.all(val | test)):
        raise ValueError('Frozen validation/test masks are incompatible with the graph')
    return val, test


def metrics(labels, scores, mask):
    y, s = labels[mask], scores[mask]
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Evaluation requires binary labels with both classes in each partition')
    return {'count': int(len(y)), 'positives': int(y.sum()),
            'auroc': float(roc_auc_score(y, s)), 'ap': float(average_precision_score(y, s))}


def verify_reference(dataset, arrays, current_metrics, reference_dir=None, expected_sha256=None):
    path = (reference_dir or ROOT / 'reference_results/scores') / (dataset + '.npz')
    if expected_sha256 is not None and sha256(path) != expected_sha256:
        raise ValueError('Reference bank checksum mismatch: ' + dataset)
    with np.load(path, allow_pickle=False) as reference:
        checks = {}
        for now, old in (('normal_indices', 'selected__normal_indices'), ('anomaly_indices', 'selected__anomaly_indices'),
                         ('validation_mask', 'validation_mask'), ('test_mask', 'test_mask')):
            checks[now + '_equal'] = bool(np.array_equal(arrays[now], reference[old]))
        for now, old in (('s', 'selected'), ('GN', 'selected__GN'), ('GA', 'selected__GA')):
            difference = np.abs(arrays[now] - reference[old])
            checks[now + '_equal'] = bool(np.array_equal(arrays[now], reference[old]))
            checks[now + '_within_tolerance'] = bool(np.allclose(arrays[now], reference[old], atol=1e-6, rtol=1e-6))
            checks[now + '_max_absolute_difference'] = float(difference.max())
        if current_metrics:
            expected = metrics(reference['labels'], reference['selected'], reference['test_mask'])
            checks['auroc_absolute_difference'] = abs(current_metrics['test']['auroc'] - expected['auroc'])
            checks['ap_absolute_difference'] = abs(current_metrics['test']['ap'] - expected['ap'])
            checks['metrics_within_tolerance'] = (checks['auroc_absolute_difference'] <= 1e-5
                                                  and checks['ap_absolute_difference'] <= 1e-5)
            checks['metrics_equal'] = (checks['auroc_absolute_difference'] == 0
                                        and checks['ap_absolute_difference'] == 0)
    flags = [v for k, v in checks.items() if k.endswith('_equal') or k.endswith('_within_tolerance')]
    return {'passed': all(flags), 'criterion': 'exact array equality and exact metric equality; tolerances are diagnostics only',
            'score_atol': 1e-6, 'score_rtol': 1e-6, 'metric_atol': 1e-5,
            'checks': checks, 'reference_scores_used_for_inference': False}


@torch.no_grad()
def run_dataset(args, dataset, spec, provenance, output):
    start = time.perf_counter()
    device_name = spec['reference_device'] if args.device == 'reference' else args.device
    device = torch.device(device_name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required by this reference configuration; use --device cpu for a separately recorded CPU run')
    path = args.data_dir / (dataset + '.mat')
    actual_hash = sha256(path)
    if actual_hash != provenance['data_sha256']:
        raise ValueError('Dataset checksum differs from the frozen experiment: ' + dataset)
    set_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print('[{}] device={}, L={}, K={}: load graph and encode'.format(dataset, device, spec['L'], spec['K']), flush=True)
    network, adjacency, attributes = graph_without_labels(path, dataset)
    raw, z, encoding_source = get_encoding(dataset, spec, provenance, adjacency, attributes, device, args.encoding_source)
    residual, degree, triangles, fit = get_structure(dataset, provenance, network, args.structure_source, args.triangle_backend)
    order = weighted_rank_anchor_order(z, raw, torch.from_numpy(residual.astype(np.float32)).to(device), spec['lambda_weight'])
    k = spec['K']
    if 2 * k > order.numel():
        raise ValueError('Two anchor sets would overlap')
    normal, anomaly = order[:k], order[-k:].flip(0)
    val, test = load_splits(dataset, raw.shape[0])
    chunk_size = args.chunk_size if args.chunk_size is not None else spec['reference_chunk_size']
    arrays = {'GN': np.empty(raw.shape[0], dtype=np.float64), 'GA': np.empty(raw.shape[0], dtype=np.float64),
              'normal_indices': as_array(normal), 'anomaly_indices': as_array(anomaly),
              'validation_mask': val, 'test_mask': test, 'structural_residual': residual,
              'degree': degree, 'triangles': triangles}
    for partition, mask in (('validation', val), ('test', test)):
        ids = np.flatnonzero(mask)
        queries = torch.from_numpy(ids).long().to(device)
        profiles, _ = euclidean_anchor_profiles(z, raw, normal, anomaly, (spec['temperature'],),
                                                query_indices=queries, chunk_size=chunk_size)
        arrays['GN'][ids], arrays['GA'][ids] = (as_array(v).astype(np.float64) for v in profiles[spec['temperature']])
        print('[{}] {} scores calculated'.format(dataset, partition), flush=True)
    # Preserve the prior experiment's float64 contrast of float32 profiles.
    arrays['s'] = arrays['GN'] - spec['rho'] * arrays['GA']
    arrays['ranking_descending'] = np.argsort(-arrays['s'], kind='stable')
    evaluated = None
    if not args.no_evaluate:
        labels = sio.loadmat(path, variable_names=('Label',))['Label'].reshape(-1)
        if labels.shape != arrays['s'].shape:
            raise ValueError('Label length mismatch')
        arrays['labels'] = labels
        evaluated = {name: metrics(labels, arrays['s'], mask) for name, mask in (('validation', val), ('test', test))}
    comparison = (verify_reference(dataset, arrays, evaluated, args.reference_dir,
                  provenance.get('reference_bank_sha256')) if args.verify_reference else None)
    with (output / (dataset + '_scores.npz')).open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    result = {'dataset': dataset, 'method': 'improved 4.1 + structure 4.2 + attribute-weighted 4.3',
              'parameters': spec, 'device': str(device), 'encoding_source': encoding_source,
              'structure_source': args.structure_source, 'chunk_size': chunk_size,
              'data_sha256': actual_hash, 'score_formula': 's=GN-rho*GA; higher is more anomalous',
              'weights_from': 'cosine similarity in preprocessed X; softmax within each class',
              'distance_from': 'Euclidean distance in unnormalized Z; all K anchors including self',
              'structural_fit': fit, 'labels_used_by_model': False,
              'metrics': evaluated, 'reference_comparison': comparison,
              'elapsed_seconds': time.perf_counter() - start}
    write_json(output / (dataset + '_result.json'), result)
    if evaluated:
        print('[{}] test AUROC={:.6f}% AP={:.6f}%'.format(dataset, 100 * evaluated['test']['auroc'], 100 * evaluated['test']['ap']), flush=True)
    if comparison:
        print('[{}] reference verification: {}'.format(dataset, 'PASS' if comparison['passed'] else 'FAIL'), flush=True)
    del network, adjacency, attributes, raw, z, order, profiles, arrays
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', nargs='+', default=['tuned-six'], help='tuned-six (default: six updated graphs), all (also Cora), or explicit dataset names; T-Finance alias supported')
    p.add_argument('--params', type=Path, default=ROOT / 'configs/final_params_20261018.json')
    p.add_argument('--data-dir', type=Path, default=ROOT / 'dataset')
    p.add_argument('--device', choices=('reference', 'cpu', 'cuda'), default='reference', help='reference preserves each dataset historical backend')
    p.add_argument('--encoding-source', choices=('fresh', 'recorded'), default='recorded', help='default recorded reproduces exact historical encodings; fresh reruns the encoder')
    p.add_argument('--structure-source', choices=('cached', 'recompute'), default='cached', help='both refit OLS; recompute also counts exact triangles from Network')
    p.add_argument('--triangle-backend', choices=('auto', 'dotnet', 'python'), default='auto')
    p.add_argument('--chunk-size', type=int, help='default: historical 512 or 256 per dataset')
    p.add_argument('--threads', type=int, default=4, help='historical CPU thread count; changing it can change rounding')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--verify-reference', action='store_true', default=True, help='default: require exact equality of recomputed anchors, GN, GA, scores and metrics')
    p.add_argument('--no-verify-reference', dest='verify_reference', action='store_false', help='explicitly disable historical equality checks for a new independent experiment')
    p.add_argument('--no-evaluate', action='store_true', help='do not load Label or report evaluation metrics')
    p.add_argument('--list-params', action='store_true')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    document = read_json(args.params)
    # The source-only package keeps the dataset checksums in the fixed
    # parameter file; recorded caches and reference scores are not bundled.
    provenance = {
        'datasets': {
            name: {
                'data_sha256': spec['data_sha256'],
                'encoding': {},
                'structure_cache_sha256': None,
                'reference_bank_sha256': None,
            }
            for name, spec in document['datasets'].items()
        }
    }
    args.reference_dir = ROOT / document.get('reference_scores_dir', 'reference_results/scores')
    aliases = {d.lower(): d for d in DATASETS}
    aliases.update({'t-finance': 'tfinance', 't_finance': 'tfinance'})
    requested = [d.lower() for d in args.dataset]
    if requested == ['all']:
        targets = tuple(d for d in DATASETS if d in document['datasets'])
    elif requested == ['tuned-six']:
        targets = TUNED_SIX
    else:
        try:
            targets = tuple(aliases[d.lower()] for d in args.dataset)
        except KeyError as error:
            raise ValueError('Unknown dataset: ' + str(error))
        if len(set(targets)) != len(targets):
            raise ValueError('Duplicate dataset names')
    missing = [d for d in targets if d not in document['datasets']]
    if missing:
        raise ValueError('Dataset absent from the selected configuration: ' + ', '.join(missing)
                         + '; use --dataset all for its available datasets')
    specs = {d: parameters(document, d) for d in targets}
    if args.list_params:
        print(json.dumps(specs, ensure_ascii=False, indent=2))
        return 0
    if args.threads < 1 or (args.chunk_size is not None and not 1 <= args.chunk_size <= 4096):
        raise ValueError('Invalid threads or chunk size')
    torch.set_num_threads(args.threads)
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    output = (args.output_dir or ROOT / 'outputs' / timestamp).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError('Use a new empty output directory; existing results are preserved')
    output.mkdir(parents=True, exist_ok=True)
    run = {'started_utc': datetime.now(timezone.utc).isoformat(), 'datasets': list(targets), 'complete': False,
           'params_sha256': sha256(args.params), 'params_file': str(args.params.resolve()),
           'reference_scores_dir': str(args.reference_dir.resolve()),
           'python': sys.version, 'torch': torch.__version__,
           'numpy': np.__version__, 'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__,
           'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           'platform': platform.platform(), 'threads': args.threads,
           'settings': {'device': args.device, 'encoding_source': args.encoding_source,
                        'structure_source': args.structure_source, 'chunk_size_override': args.chunk_size},
           'no_search_or_parameter_selection': True}
    write_json(output / 'run_started.json', run)
    rows = []
    try:
        for dataset in targets:
            rows.append(run_dataset(args, dataset, specs[dataset], provenance['datasets'][dataset], output))
    except Exception as error:
        write_json(output / 'run_failed.json', {**run, 'completed_datasets': [r['dataset'] for r in rows],
                                               'error': str(error), 'error_type': type(error).__name__})
        raise
    checks = [r['reference_comparison'] for r in rows if r['reference_comparison'] is not None]
    success = all(c['passed'] for c in checks)
    write_json(output / 'summary.json', {**run, 'complete': True, 'verification_passed': success if checks else None,
                                        'results': rows, 'output_dir': str(output)})
    with (output / 'metrics.csv').open('x', newline='', encoding='utf-8-sig') as stream:
        fields = ('dataset', 'auroc_percent', 'ap_percent', 'device', 'L', 'K', 'lambda_weight', 'temperature', 'rho')
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            m = row['metrics']['test'] if row['metrics'] else None
            writer.writerow({'dataset': row['dataset'], 'auroc_percent': 100 * m['auroc'] if m else '',
                             'ap_percent': 100 * m['ap'] if m else '', 'device': row['device'],
                             **{k: row['parameters'][k] for k in fields[4:]}})
    print('Saved: ' + str(output), flush=True)
    return 0 if success else 2


if __name__ == '__main__':
    sys.exit(main())
