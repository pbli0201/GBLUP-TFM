# GBLUP-TFM

Genomic prediction with GBLUP and frozen tabular foundation models. The study compares eight predictors across 22 traits in five datasets under random and genomic relationship matrix (GRM) grouped five-fold cross-validation.

| Model family | Predictors |
| --- | --- |
| Genomic linear mixed model | GBLUP |
| Classical machine learning | RBF-SVR, GBoost, LightGBM |
| Frozen tabular foundation models | TabPFN-3.5, TabICLv2 |
| Coupled predictors | GBLUP-TabPFN-3.5, GBLUP-TabICLv2 |

The implementation uses three inner folds within each outer training set. For inner out-of-fold predictions $g$ from GBLUP and $t$ from a foundation model, the coupled predictor minimizes squared error over $0 \leq w \leq 1$. It applies the resulting weight to the corresponding outer predictions as $g + w(t-g)$. Each classical learner selects one of eight candidates by pooled inner validation loss.

## Check the published tables and redraw the figures

Run commands from the repository root. Supply the 15 supplementary CSVs in a separate directory. Change the paths below to match their location. The CPU analysis environment uses Python 3.12.7 and the package versions in [requirements.txt](requirements.txt).

```sh
python -m pip install -r requirements.txt
python -m pip install -e .
python -B -m unittest discover -s tests -v
python -B scripts/verify_results.py --tables ../supplementary_tables
python -B figures/render.py --tables ../supplementary_tables --output ../rendered
```

The verifier checks the CSV schemas, 1,760 outer evaluations, 280 paired comparisons, adjusted probabilities, weighted summaries, principal component (PC) series, calibration and timing. Run Python with assertions enabled. Use a fresh output directory for each rendering.

The renderer writes editable PDF and SVG figures, 600 dpi PNG files, main-figure TIFF files, a four-page PDF and `render_validation.csv`. Use Arial for the published layout. DejaVu Sans is the fallback. The renderer checks page dimensions, text intersections, clipping, error bars and heatmap labels before completing.

| Artwork | Data sources | Drawing code |
| --- | --- | --- |
| Figure 1 · Prediction framework | Algorithm schematic | [draw_figure1.py](figures/draw_figure1.py) |
| Figure 2 · Prediction accuracy by dataset and protocol | S2, S5 | [draw_figure2.py](figures/draw_figure2.py) |
| Figure 3 · Paired accuracy contrasts | S1–S4, S6, S15 | [draw_figure3.py](figures/draw_figure3.py) |
| Figure 4 · Coupling, PC sensitivity and calibration | S1–S3, S5, S9, S15 | [draw_figure4.py](figures/draw_figure4.py) |
| Figure S1 · Top-quantile selection overlap | S1–S5, S15 | [draw_figs1.py](figures/draw_figs1.py) |

## Reconstruct the 15 supplementary tables

With access to the [study archive](INPUTS.md#study-archive), rebuild all 15 tables from saved predictions, distribution outputs, genetic parameters and measured resource records. The optional `--reference` argument compares each table against the published CSV by its natural key. Numeric differences must be below $10^{-12}$. Text and structural dashes must match.

```sh
python -B scripts/recompute_tables.py --inputs ../study_inputs --output ../recomputed --reference ../supplementary_tables
python -B scripts/verify_results.py --tables ../recomputed
```

| Tables | Contents | Implementation |
| --- | --- | --- |
| S1, S3, S7, S8 | Cohort and trait inventory, heritability, relatedness and weights | [score.py](scripts/score.py), [summaries.py](scripts/summaries.py) |
| S2, S4, S5, S15 | Overall, trait, dataset and outer-fold results | [score.py](scripts/score.py), [summaries.py](scripts/summaries.py) |
| S6 and interval columns | Paired differences, exact signed ranks, multiplicity adjustment and cluster bootstrap | [statistics_core.py](scripts/statistics_core.py) |
| S9, S14 | PC sensitivity with the 128-PC reference in S15 | [score.py](scripts/score.py), [summaries.py](scripts/summaries.py) |
| S10–S13 | Deployment, search and split-level resource measurements | [runtime.py](scripts/runtime.py) |

[contract.py](scripts/contract.py) defines the study design, names, keys, row counts and column order. S2 reports both dataset-weighted and trait-weighted summaries. S6 covers 28 model pairs under each protocol for PCC, nRMSE, R², top 10% and top 20% selection. The two-sided exact Wilcoxon signed-rank analysis pairs 22 dataset–trait units. Benjamini–Hochberg adjustment covers 56 comparisons per metric across both protocols. The bootstrap samples GRM clusters within each dataset using 2,000 draws and seed 20261214.

## Generate predictions for one trait

The [prediction input](INPUTS.md#prediction-input) is a local NPZ file. Use the same individuals, ordering, outcome and fold plan across methods. Run each optional dependency group in its own Python environment. Install the local repository in each environment with the corresponding command below.

| Environment | Installation in that environment | Purpose |
| --- | --- | --- |
| CPU analysis | `python -m pip install -e .` with `requirements.txt` | GBLUP, merging, validation and rendering |
| Classical models | `python -m pip install -e ".[ml]"` | RBF-SVR, GBoost and LightGBM |
| Marker screen | `python -m pip install -e ".[screen]"` | Training-only marker selection for tree inputs |
| TabPFN | `python -m pip install -e ".[pfn]"` | TabPFN-3.5 and its coupled predictor |
| TabICL | `python -m pip install -e ".[icl]"` | TabICLv2 and its coupled predictor |

Use Python 3.10.15 for the four optional environments. The screening interpreter uses scikit-learn 1.6.1. The classical learners use scikit-learn 1.5.1. Point `--screen-python` to the screening interpreter, for example `../screen-env/Scripts/python.exe` on Windows.

For foundation inference, install a CUDA build of PyTorch 2.5.1 first and use a GPU with BF16 support. On systems with a read-only home directory, set `SKB_DATA_DIRECTORY` to a writable absolute path outside the repository. Supply trusted local regression checkpoints for the specified model versions. The following commands illustrate Soybean HT under random CV. Run each line in its corresponding environment. Replace the screen interpreter and checkpoint paths with local paths.

```sh
python -B scripts/run_benchmark.py --input ../cohort.npz --cohort soy --trait HT --protocol random --model classical --screen-python ../screen-env/bin/python --output ../classical.csv
python -B scripts/run_benchmark.py --input ../cohort.npz --cohort soy --trait HT --protocol random --model TabPFN-3.5 --checkpoint ../checkpoints/tabpfn-v3.5-20260909.safetensors --output ../pfn.csv
python -B scripts/run_benchmark.py --input ../cohort.npz --cohort soy --trait HT --protocol random --model TabICLv2 --checkpoint ../checkpoints/tabicl-regressor-v2-20260212.ckpt --output ../icl.csv
python -B scripts/combine_predictions.py --classical ../classical.csv --pfn ../pfn.csv --icl ../icl.csv --output ../predictions.csv
```

Each run includes GBLUP. Use `--model GBLUP` for a standalone run. The merger aligns rows by individual and fold, verifies targets, heritability, genomic predictions and bounded weights, then exports eight point predictions and the two coupling weights. Use `--protocol grouped` with the matching fold plan and fresh output names for GRM-grouped CV.

Under random CV, `--pcs` accepts 16, 32, 64, 128 or 256 for foundation models. At 128 PCs, `--distributions` adds predictive uncertainty for GBLUP and the foundation model runs. Retain the individual run files for the distribution outputs. The merged file covers one trait and protocol. Full manuscript reconstruction uses the separate study archive described in [INPUTS.md](INPUTS.md).

## Repository contents

The repository contains source code, fold-specific random states and offline tests. Keep cohort records, prediction archives, supplementary CSVs, model checkpoints and generated artwork outside the repository. The [MIT license](LICENSE) covers the project code. Obtain model assets and study data under their respective terms.
