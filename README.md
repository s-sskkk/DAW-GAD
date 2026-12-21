# DAW-GAD — source code

This package contains the method implementation and the seven benchmark datasets for
**DAW-GAD**.

## Method

![DAW-GAD framework](image.png)

## Contents

- `daw_gad/`: core implementation (encoding, structure evidence, anchor selection,
  similarity-weighted scoring).
- `run.py`: fixed-parameter inference and evaluation entry point.
- `configs/final_params_20261018.json`: fixed parameters for the six tuned datasets.
- `configs/splits/`: fixed validation/test masks (small protocol files).
- `dataset/`: the seven benchmark MAT files (`cora`, `Amazon`, `tolokers`, `elliptic`,
  `questions`, `tfinance`, `YelpChi`).
- `tests/`: unit tests for the core numerical components.
- `requirements.txt`, `requirements-test.txt`, `source_provenance_20261018.json`.

## Environment

```powershell
conda create -n daw-gad python=3.8
conda activate daw-gad
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

A CUDA build is optional. The current code does not require PyTorch Geometric or DGL.
For tests, also install `pip install -r requirements-test.txt`.

## Run

From the package root:

```powershell
python run.py --dataset tuned-six --encoding-source fresh --structure-source recompute --no-verify-reference --device cpu
```

Use `--device cuda` for GPU, `--dataset all` to include Cora, and `--no-evaluate` to
skip label loading. The three source flags are required because the corresponding
recorded caches and reference outputs are not included. Results are written to
`outputs/<timestamp>/`. See `python run.py --list-params` for the fixed parameters.

## Notes

- `dataset/` contains the raw MAT files (`Network`, `Attributes`, `Label`); no raw
  experiment outputs are included. Labels are used only for optional evaluation.
- The exact triangle counter compiles an embedded C# worker using `csc` (tested with
  Windows .NET Framework). Elsewhere, provide a compatible `csc` on `PATH`; the
  `--triangle-backend python` fallback is limited to small graphs (≤5,000 nodes,
  ≤200,000 nonzeros).
- CPU/GPU and thread/chunk differences can cause small floating-point differences
  from the recorded results; the method and fixed parameters are unchanged.


