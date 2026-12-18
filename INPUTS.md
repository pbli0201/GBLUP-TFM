# Data and file conventions

## Prediction input

Supply one NPZ file per cohort, trait and fold plan to [run_benchmark.py](scripts/run_benchmark.py). Keep the row order stable across all arrays and methods. Use numeric or fixed-width string arrays that load with `allow_pickle=False`.

| Array | Shape | Interpretation |
| --- | --- | --- |
| `dosage` | n × p | Complete marker dosages coded 0, 1 or 2, with one individual per row |
| `y` | n | Native trait measurements. Missing observations may be NaN. Fold assignment covers the full cohort. |
| `batch` | n | Integer or string labels. Required for Huaxi cattle. Every test batch must occur in the corresponding training split. |
| `outer` | n | Optional integer assignments 0 to 4 |
| `inner` | n × 5 | Supply together with `outer`. Column k uses −1 for outer test fold k and 0 to 2 for its inner validation groups. |
| `clusters` | n | Optional GRM cluster labels for grouped CV only |
| `seeds` | 5 × 4 | Optional integer random states for one learner environment. Each row lists three inner states followed by the outer state. |

| Dataset | `--cohort` | `--trait` | GRM clusters |
| --- | --- | --- | ---: |
| Soybean | soy | HT, R8, YLD | 25 |
| Pig | pig | t1, t2, t3, t4, t5 | 25 |
| Spruce | spruce | DBH, DE, HT | 25 |
| Huaxi cattle | huaxi | AFDG, CL, CW, LW | 100 |
| Chicken | chicken | EW28, EW36, EW56, EW66, EW72, EW80, EWAFE | 25 |

For exact study membership supply the frozen outer and inner assignments and, for grouped CV, the recorded cluster labels. For a new partition the splitter uses seed 20261207 by default. Random CV keeps identical genotypes together. GRM-grouped CV keeps clusters intact in both loops and constructs Ward clusters if labels are absent.

The [seed registry](gblup_tfm/study_seeds.json) provides the 5 × 4 random states for each listed cohort, trait and learner environment. A `seeds` array overrides the lookup. For new cohort or trait names the program draws states from the generator initialized by `--seed`.

Within each training split the model estimates the relationship matrix, variance components and fixed effects. It projects query individuals onto the training PC axes. Huaxi cattle outcomes use fold-specific batch adjustment. Predictions use zero-based `Row` and `OuterFold`, with `Target`, `GBLUP` and `h2` shared by all runs. The optional distribution columns are `GBLUP_SD`, `Coupled_SD` and native quantiles `Q0.001` through `Q0.999` where applicable.

## Study archive

[recompute_tables.py](scripts/recompute_tables.py) reads the following 13 Parquet files from `--inputs`. Each count covers the records used by this analysis. Keep sample codes stable within a dataset and preserve record order, including the ordering of tied outcomes. Use consistent data types for keys across files.

- `F` denotes the four columns `CV, Species, Trait, Fold`. `CV` takes `Random 5-fold CV` or `GRM-grouped 5-fold CV`. `Fold` uses 0 through 4.
- `I` denotes `F` followed by `Sample_ID`, a coded individual identifier. `Cluster` is shared across traits and protocols within a dataset.
- `A` denotes eight numeric prediction columns named `GBLUP`, `GBoost`, `LightGBM`, `RBF-SVR`, `TabPFN-3.5`, `TabICLv2`, `GBLUP-TabPFN-3.5` and `GBLUP-TabICLv2`.
- `Split` takes `i0`, `i1`, `i2` or `outer`. `Model` uses the names above. The symbols F, I and A below expand to columns.

| File | Rows | Required columns |
| --- | ---: | --- |
| `markers.parquet` | 5 | Species, Markers |
| `predictions.parquet` | 96,364 | I, Target_Scale, Target, Train_SD, A, Cluster, Top5 |
| `inner.parquet` | 385,456 | I, Inner_Fold, Target, GBLUP, TabPFN-3.5, TabICLv2 |
| `genetics.parquet` | 220 | F, N_Train, N_Test, Genetic_Variance, Residual_Variance, REML_h2, GRM_Offdiag_Mean, GRM_Offdiag_SD, Fixed_Rank |
| `pc_predictions.parquet` | 963,640 | I, Model, PCs, Prediction |
| `gaussian.parquet` | 144,546 | I, Model, Scale, Location |
| `quantiles.parquet` | 96,364 | I, Model, Quantiles |
| `runtime_deployment.parquet` | 149 | CV, Species, Representative_Trait, Fold, Model, Repetition, Test_N, Rebuild_s, Cached_s, Preprocessing_s, Cache_Read_s, Inner_s, Outer_s, Calibration_s, Peak_Rebuild_RSS_MiB, Peak_Cached_RSS_MiB, Peak_GPU_Allocated_MiB, Peak_GPU_Reserved_MiB, Replay_RMS_per_Training_SD |
| `runtime_grid.parquet` | 660 | F, Model, Selected_Input, Inner_Fits, Inner_Fit_s, Inner_Predict_s, Outer_Refit_s, Outer_Predict_s, Inner_Kernel_s, Outer_Kernel_s |
| `runtime_grm.parquet` | 880 | F, Split, Train_N, Query_N, GRM_Reference_s, PC_Reference_s, REML_and_BLUP_s, Process_Peak_RSS_MiB |
| `runtime_jobs.parquet` | 880 | F, Split, Model_Fits, Import_s, Load_and_Audit_s, Job_Span_s, Peak_Working_Set_MiB |
| `runtime_models.parquet` | 1,760 | F, Split, Train_N, Query_N, Model, Worker_Span_s, Fit_s, Predict_s, Peak_GPU_Allocated_MiB, Peak_GPU_Reserved_MiB |
| `runtime_density.parquet` | 220 | F, Model, Fit_Predict_Decode_s, Peak_GPU_Allocated_MiB, Peak_GPU_Reserved_MiB |

### Scales and subsets

- The study has 12,880 individuals and 48,182 observed individual–trait pairs per protocol. Each pair appears in one outer test fold and four outer training sets per protocol. `Inner_Fold` identifies the held-out inner split for a member of the outer training set.
- `Target_Scale` is `y_adj` for Huaxi cattle and `observed` for the other datasets. `Train_SD` is the training target sample standard deviation. `Top5` summarizes relatedness to the five closest training individuals.
- The PC series uses random CV and four foundation-based predictors at 16, 32, 64, 128 and 256 PCs. The 128-PC results match the point predictions in `predictions.parquet`.
- Under random CV the Gaussian records use GBLUP and both coupled models. `Scale` is a positive standard deviation. Each standalone model supplies 999 ordered values in `Quantiles` for probabilities 0.001 through 0.999. The scorer reports coverage in percent and divides interval width and CRPS by `Train_SD`.
- Deployment records cover the five models with distribution outputs. Grid records cover the three classical learners. The two foundation learners provide worker and decoding measurements. Time is in seconds and memory in MiB. Preserve the em dash (`—`) in inapplicable kernel timing cells.

## Published tables

The independent CSV verifier and renderer take a single directory of UTF-8 supplementary tables. [contract.py](scripts/contract.py) lists every filename, column, key and expected row count. S15 contains 22 traits × 5 folds × 2 protocols × 8 predictors. S14 covers the four additional PC settings. S8 describes the 220 outer splits. The archive reconstruction command checks these sources against one another and can compare every output field with a reference directory.
