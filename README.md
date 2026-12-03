# CoDef

CoDef combines temporal and spectral forecasts with gated fusion. The repository contains the original CoDef training recipes for 14 multivariate datasets. The four ETT datasets are bundled, and the remaining recipes take external data files.

## Architecture

![CoDef architecture with temporal and spectral branches and gated fusion](assets/codef-architecture.png)

The variate mixer and spectral linear extrapolator are enabled per dataset configuration.

## Environment

Create a Python 3.10–3.12 environment and run the commands below from the project directory. For an NVIDIA GPU, install the PyTorch 2.8.0 build that matches the system before installing the remaining dependencies. The example uses CUDA 12.8. [PyTorch installation options](https://pytorch.org/get-started/previous-versions/)

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For a CPU environment, use `https://download.pytorch.org/whl/cpu` for the first command and run with `--device cpu --mamba-backend torch`. For full GPU runs, set `--device cuda` and choose the Mamba backend explicitly. Install compatible `mamba-ssm` and `causal-conv1d` builds to use `--mamba-backend official`, or select `--mamba-backend torch` for the bundled PyTorch implementation. The default `auto` uses the fused implementation when it imports on CUDA. Keep the backend, package versions and hardware fixed when comparing runs. [Mamba installation instructions](https://github.com/state-spaces/mamba#installation)

## Run the experiments

```sh
python scripts/multivariate/ETTh1.py
python scripts/multivariate/ETTh2.py
python scripts/multivariate/ETTm1.py
python scripts/multivariate/ETTm2.py
```

Run any dataset configuration through the shared entry point. The command uses the default data path in the YAML, and `--data-path` can point to another location.

```sh
python -m src.experiment weather --data-path data/weather.csv --device cuda --mamba-backend official
```

The configs define the horizons, model settings and training schedule per dataset. By default, each horizon uses seeds 2024, 2025 and 2026. All runs use AdamW and select the checkpoint with the lowest validation loss before evaluating it on the test split. Use `--horizons` and `--seeds` to select a horizon or a particular seed. Set `--workers 0` to load data in the training process.

```sh
python scripts/multivariate/ETTh1.py --horizons 96 --seeds 2024 --device cuda --mamba-backend official
```

Each invocation writes to a fresh directory under `checkpoints/<dataset>/`. Use `--output-dir` to select another output root. Each run saves a validation-selected checkpoint and a JSON record with its resolved settings, data checksum, seed, backend, package versions, device, validation and test metrics, and elapsed time. GPU runs also record peak allocated memory. `summary.json` reports the MSE and MAE mean and population standard deviation across seeds. The `average` entry first averages each seed's full-precision scores across the selected horizons.

## ETT results

Each cell shows test MSE / MAE averaged over three archived runs with a 96-step input window. The final column averages the four horizons before rounding. The archived runs predate resolved-configuration checksums.

| Dataset | H = 96 | H = 192 | H = 336 | H = 720 | Average |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | 0.380 / 0.396 | 0.431 / 0.424 | 0.474 / 0.447 | 0.470 / 0.468 | 0.439 / 0.434 |
| ETTh2 | 0.293 / 0.344 | 0.368 / 0.391 | 0.414 / 0.426 | 0.421 / 0.441 | 0.374 / 0.401 |
| ETTm1 | 0.320 / 0.359 | 0.366 / 0.384 | 0.398 / 0.406 | 0.462 / 0.443 | 0.386 / 0.398 |
| ETTm2 | 0.177 / 0.260 | 0.242 / 0.303 | 0.302 / 0.340 | 0.401 / 0.398 | 0.280 / 0.325 |
