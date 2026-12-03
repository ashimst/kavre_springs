# Kavre springs: label leakage, calibrated tests of survey structure and verification design

A statistical audit of the open citizen-science spring inventory of Kavrepalanchok, Nepal: 5,689 springs and ponds
mapped ward by ward in 75 wards of seven municipalities (26.7 % recorded as dried).

A data-science audit of the open inventory, treated as a labelled dataset. It is not designed as a causal hydrogeological attribution
and asks three questions:

> 1. Does the questionnaire leak the label, and what predictive skill remains without the leaking fields?
> 2. Does recorded drying vary by ward beyond smooth spatial structure, under a test whose error rate has been
>    checked by simulation, and do ward labels agree with mapped boundaries?
> 3. How should a verification sample be drawn, given the answers?

**One command rebuilds every number, table and figure from the raw inventory, on a CPU, bit for bit.**

The work is a methodological follow-up to the inventory's data paper (Thapa et al., 2025, *Data in Brief*) and its
descriptive analysis (Pandit et al., 2026, *Environmental Challenges*). It does not repeat their descriptive results.
Terrain and remote-sensing variables are treated as empirical covariates: the analyses report associations, not
physical mechanisms.

---

## Contents

- [Key findings](#key-findings)
- [Quick start](#quick-start)
- [Pipeline](#pipeline)
- [Data](#data)
- [Methods at a glance](#methods-at-a-glance)
- [Notebooks](#notebooks)
- [Repository layout](#repository-layout)
- [Reproducibility](#reproducibility)
- [Experiments that were tried and removed](#experiments-that-were-tried-and-removed)
- [Limitations](#limitations)
- [Citation and license](#citation-and-license)

---

## Key findings

| Question | Result |
|:---|:---|
| Does questionnaire skip logic leak the outcome? | Yes. 41 of 56 non-outcome raw fields differ in missingness by more than 5 percentage points between active and dried sources; raw non-missingness of the earthquake question predicts the label with ROC-AUC 0.967 (cleaned indicator 0.958) |
| What skill remains without such fields? | Spatially blocked ROC-AUC 0.63–0.64 (base tier), 0.67–0.68 (+ hydrology, water balance, roads), 0.66–0.69 (+ 28 Earth Engine layers; no detectable gain). 0.652 with 2 km buffers, 0.635 for an unseen municipality; within wards 0.64 (0.62 springs only), against 0.51 for label interpolation |
| Does recorded drying cluster by ward beyond smooth spatial structure? | Yes, on the one statistic that held its nominal level in all nine simulated scenarios (isotropic, covariate-signal and 3:1 anisotropic fields): variation explained by ward indicators beyond 250 Moran eigenvector maps, 2–5 % false rejections (3–7 % with the 62 linearly independent covariates), 97–100 % power. Recorded wards: 0.030, above all 1,000 rotated grids (max 0.024, p = 0.001); with covariates 0.019 vs max 0.017 (p = 0.001). The ward ICC compared directly with reference partitions rejects true nulls in up to 40 % (grids) and 100 % (contiguous regions) of simulations and is reported descriptively |
| Wards or catchments? | Both cluster drying (ICC 0.132 in wards; 0.161, 0.122 and 0.088 in 0.5, 2 and 10 km² catchments). Count-matched contrasts do not rank them: +0.035 (0.002–0.069) on the observed scale, −0.002 (−0.075 to 0.071) on the latent scale |
| Recalled causes and years | Ward ICC 0.23–0.28 against 0.13 for drying (latent scale 0.34–0.46 against 0.20); same-year dried pairs within 250 m: Knox ratio 1.61 within wards; across-ward pairs are too few (196) to say whether matching stops at ward boundaries |
| Do recorded locations match ward boundaries? | 93.3 % of sources lie inside their official palika; 74.7 % inside their HRRP official ward polygon (74.9 % in OpenStreetMap), and six wards appear renumbered (Dhulikhel 1/2, Panchkhal 10–12, Namobuddha 3). On the same 5,606 located sources the calibrated test is clear for recorded wards (p = 0.001) but weak for polygon wards (p = 0.044; p = 0.24 with covariates): the signal follows the survey labels |
| How should a verification sample be drawn? | One allocation rule for every design: max(2, round(b N_w)) visits per ward, same total for district-wide ranking (574 at 10 %). District-wide top scores select 52 % recorded-dried sources but leave on average 28 of 75 wards unvisited; within-ward ranking 42 %; the mixed design (3/4 top, >= 2 random per ward) 38 % and every ward; random within wards 27 %. In simulations with synthetic true labels the mixed design gives Horvitz–Thompson prevalence with bias <= 0.11 pp, RMSE 2.9–3.4 pp and 94–97 % interval coverage at 10 % |

The data show ward-level structure in recorded condition. They suggest, but do not prove, that collection practice
contributes to it: each ward was mapped by its own pair of resource persons, and the published data contain no
enumerator identifier or visit date. All shares refer to recorded, unverified labels.

**Predictive benchmark** (ROC-AUC, mean ± SD over 5 seeds × 5 spatial folds; `env_hydro` = 39 covariates,
`env_rich` = 67):

| Model | terrain tier, no buffer | terrain tier, 2 km buffer | terrain tier, unseen municipality | enriched, no buffer |
|:---|:---:|:---:|:---:|:---:|
| Logistic regression | 0.669 ± 0.052 | 0.650 ± 0.056 | 0.630 ± 0.035 | 0.664 ± 0.065 |
| Random forest | 0.683 ± 0.061 | 0.652 ± 0.058 | 0.635 ± 0.045 | 0.693 ± 0.060 |
| CatBoost | 0.678 ± 0.058 | 0.644 ± 0.049 | 0.638 ± 0.038 | 0.684 ± 0.051 |
| kNN interpolation of labels | 0.598 ± 0.043 | – | 0.513 ± 0.071 | – |

After Holm adjustment no covariate model differs significantly from the best one in any design.

---

## Quick start

```bash
git clone https://github.com/ashimst/kavre_springs && cd kavre_springs
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # Python 3.12, CPU only

python reproduce_all.py --skip-benchmark                # all analyses, tables and figures (several hours; the
                                                        # ward-statistic calibration X29 alone takes about 3 h)
python reproduce_all.py                                 # also re-run the predictive benchmark (about 1 h more)
python reproduce_all.py --skip-benchmark --notebooks    # also rebuild and execute the notebooks
pytest -q                                               # 46 unit tests
```

Individual stages can be run on their own, for example `python -m src.figures --only fig5_wards_watersheds` or
`python -m src.assemble_master --check`.

---

## Pipeline

`reproduce_all.py` runs, in order:

| Stage | What happens | Code |
|:---|:---|:---|
| 0 | Raw inventory → cleaned table → master table, checked against the versioned file | `src/data_cleaning.py`, `src/assemble_master.py` |
| 1 | USGS ShakeMap and Copernicus DEM downloaded once into `data/external/`; seismic exposure and DEM routing | `src/seismic.py`, `src/hydro_gis.py` |
| 2 | Official palika and district boundaries, OpenStreetMap ward polygons; location audits | `src/boundaries.py`, `src/ward_polygons.py` |
| 3 | Leakage guard on every feature set (aborts if a predictor leaks) | `src/features.py` |
| 4 | Predictive benchmark (checkpointed per fold; skipped with `--skip-benchmark`) | `src/benchmark.py` |
| 5 | Leakage audit tables, unsupervised typology, association rules, spatial and unit-level tests, drivers, robustness | `src/descriptive.py`, `src/unsupervised.py`, `src/pattern_mining.py`, `src/spatial_*.py`, `src/catchment_analysis.py`, `src/drivers_analysis.py`, `src/robustness.py` |
| 6 | The paper, supplement and report figures, drawn from the result tables | `src/figures.py`, `src/plotstyle.py` |
| 7 | Benchmark summaries, paired tests, supplementary and report tables | `src/report.py` |
| 8 | Manuscript build (only if a local `paper/` folder exists) | `src/build_paper.py` |
| 9 | Notebooks (only with `--notebooks`) | `notebooks/build_notebooks.py` |
| 10 | Unit tests | `tests/` |

All outputs land in `results/`: `metrics/` (120 result tables), `figures/` (11 figures), `predictions/` (out-of-fold
predictions) and `tables/` (`si_tables.md`, `technical_report_tables.md`, the table renumbering and per-municipality
scores). Slow resampling steps are cached in `results/cache/` (git-ignored).

---

## Data

| File | Content | Source |
|:---|:---|:---|
| `data/raw/spring_data.csv` | ICIMOD inventory, 5,689 sources | ICIMOD (2025), [doi:10.26066/RDS.1974131](https://doi.org/10.26066/RDS.1974131), CC BY 4.0 |
| `data/processed/clean_springs.csv` | cleaned, encoded inventory | `src/data_cleaning.py` |
| `data/processed/gee_features.csv` | SRTM terrain, CHIRPS precipitation, Sentinel-2 NDVI/NDWI | `src/gee_extraction.py` (Earth Engine) |
| `data/processed/gee_hydro_catchment_features.csv` | MERIT Hydro upstream area and HAND, TerraClimate water balance | `src/extract_hydro_catchment_gee.py` (Earth Engine) |
| `data/processed/osm_road_features.csv` | road distance, density, upslope road | `src/extract_osm_roads.py` (OpenStreetMap) |
| `data/processed/gee_enrichment_features.csv` | 28 layers: WorldCover, Hansen, SoilGrids, MODIS, CHIRPS trends, GHSL, WorldPop, VIIRS, ALOS (slope position, CHILI, multi-scale TPI) | `src/extract_enrichment_gee.py` (Earth Engine) |
| `data/processed/seismic_features.csv` | 2015 PGA and aftershock exposure | `src/seismic.py` (USGS ShakeMap, ComCat) |
| `data/processed/hydro_gis_features.csv` | Copernicus GLO-30 D8 link catchments, flow length, Strahler order | `src/hydro_gis.py` |
| `data/processed/hydro_gis_matched_catchments.csv` | link catchments at the area threshold (6.25 km²) that gives 75 occupied catchments, as many as wards | `src/hydro_gis.py` |
| `data/processed/boundaries/` | official palika and district boundaries; OpenStreetMap ward polygons (analyses); HRRP ward polygons, 135 wards (web map) | `src/boundaries.py` (MoFAGA via geoBoundaries, CC BY-SA 4.0); `src/ward_polygons.py` (OpenStreetMap, ODbL); `src/official_wards.py` (HRRP Nepal via HDX; the source shapefile goes in `data/external/hrrp_wards/`, the converted GeoJSON is versioned) |
| `data/processed/master_dataset.parquet` | the analysis table | `src/assemble_master.py` |
| `data/processed/landscape_types.csv` | label-free terrain types | `src/unsupervised.py` |

The Earth Engine and OpenStreetMap extractions are versioned, so reproducing the results needs no credentials.

**Covariate tiers.** `env` (base: terrain, precipitation, Sentinel-2, structural survey fields) → `env_hydro`
(39 covariates: + MERIT Hydro, TWI, TPI, TerraClimate, roads) → `env_rich` (67 covariates: + 28 Earth Engine
layers). The unsupervised analyses use a separate *landscape set* of 46 continuous, static covariates that excludes
survey fields and change variables.

**What "dried" means.** The label is the source condition (active or dried) recorded by the resource person at an
undated visit between October 2023 and June 2024. There is no field criterion and no discharge measurement for dried
sources. Ponds and seasonal sources are analysed as sensitivity cases.

**Leakage guard.** No predictor may come from a field whose missingness differs by more than 5 percentage points
between dried and active sources, and no predictor may be computed from labels (`src/features.check_feature_set`,
unit-tested).

**Boundaries and locations.** 93.3 % of sources lie inside the geoBoundaries official polygon of their recorded palika (95.1 % under ward unions). Recorded wards are audited against both the official 135-ward Nepal shapefile compiled by HRRP Nepal via HDX (74.7 % inside recorded ward) and OpenStreetMap ward relations (74.9 %); all statistical analyses keep the recorded ward because fieldwork was organised by it.

---

## Methods at a glance

| Analysis | Method | Main outputs |
|:---|:---|:---|
| Leakage audit | missingness indicators by outcome, ROC-AUC | `leakage_audit.csv`, `single_feature_auc.csv` |
| Prediction | logistic regression, random forest, CatBoost, kNN label interpolation; imputation and scaling fitted within folds; spatial block CV, 0.5–2 km buffers, leave-one-municipality-out; corrected resampled t-test with Holm adjustment; fold spread, per-municipality and springs-only scores | `benchmark_*`, `paired_tests_vs_best_tabular.csv`, `x1_*`, `x2_*`, `x11_*` |
| Terrain typology | PCA + Gaussian mixtures; BIC/bootstrap-stability selection rule fixed before drying was examined | `un_typology_*`, `un_pca_*` |
| Association rules | apriori; Fisher tests with Benjamini–Hochberg FDR; productivity pruning; WRAcc; ward-stratified Mantel–Haenszel OR; held-out block replication | `pm_*` |
| Unit homogeneity | ICC of wards, catchments and landscape regions vs 200 size-matched grids; wards also vs 1,000 rotated grids, 1,000 contiguous size-matched regions and 1,000 regions nested in municipalities (every region verified connected; `src/regions.py`) | `ca_unit_icc.csv`, `un_regionalisation.csv`, `x10_*.csv`, `rb_null_distributions.csv` |
| Pairs and direction | pair-concordance logit (same ward, same catchment, distance); upslope/downslope permutation test; flow paths | `ca_pair_*`, `sa_directional_test.csv`, `ca_flowpath_logit.csv` |
| Variation partitioning | environment, 250 Moran eigenvector maps, ward (adjusted McFadden pseudo-R²) | `dr_three_way_*` |
| Ward funnel | observed vs landscape-expected drying per ward; overdispersion φ | `un_ward_funnel*` |
| Recalled attributes | ICC of causes and 2072 BS dating; Knox test within and across wards | `un_dried_icc.csv`, `sa_knox_test.csv`, `drying_*` |
| Within-ward covariates | pooled vs ward fixed-effects logistic regression; spatial-block bootstrap | `dr_pooled_vs_within_ward.csv` |
| Earthquake exposure | PGA under environmental, MEM and ward adjustment; within-ward variance share | `rb_seismic_*`, `sa_seismic_*` |
| Sensitivity | springs only, perennial only, perennial springs, sources inside their recorded palika | `rb_sensitivity_subsets.csv` |

---

## Notebooks

The notebooks are the analysis itself: each one runs its part of the pipeline (writing the same files
as `reproduce_all.py`) and then shows the resulting tables and figures. Run them in order on a fresh
checkout; the executed copies are committed, and `python notebooks/build_notebooks.py` rebuilds and
re-executes all of them. The predictive benchmark and the placebo-partition draws are checkpointed, so
only the first run is slow.

| Notebook | Runs | Shows |
|:---|:---|:---|
| `01_inventory_and_labels` | boundary audit, raw-field skip-logic audit | the inventory, the label, wards |
| `02_covariate_extraction` | verification of the versioned extractions (re-extraction needs Earth Engine credentials) | coverage, tiers |
| `03_gee_enrichment` | leakage check, univariate associations | enrichment-layer behaviour |
| `04_leakage_and_prediction` | the full benchmark, tier tests, within-ward AUC, fold spread | Fig. 2, leakage tables |
| `05_landscape_typology` | PCA, Gaussian-mixture typology, regions, funnel, recalled ICC | Fig. 3 |
| `06_wards_vs_catchments` | unit ICCs, pair and flow-path models, partitioning, placebo nulls (X3-X5, X10), direct ward-catchment contrasts and pair-model robustness (X12-X14) | Fig. 5, Fig. S1 |
| `07_apriori_pattern_mining` | rule mining, ward-stratified tests, reversal FDR | Fig. 4 |
| `08_recalled_causes` | causes, years, cause-specific AUC, Knox test | Fig. 6 |
| `09_drivers_and_earthquake` | within-ward covariates, grid fixed effects, collinearity of the joint model (X15), seismic adjustment | Fig. 7 |
| `10_robustness` | all sensitivity populations, validation distances | Fig. 8 |
| `11_figures_and_tables` | the paper figures, the 21 supplementary tables and the 54 technical-report tables | the full set |

---

## Repository layout

```
data/
  raw/                     ICIMOD inventory (CSV, XLSX)
  processed/               cleaned table, covariate extractions, master table, boundaries
  external/                downloaded DEM and ShakeMap grids, OSM cache, HRRP shapefile (git-ignored)
src/
  data_cleaning.py, assemble_master.py        raw inventory -> analysis table
  gee_extraction.py, extract_hydro_catchment_gee.py, extract_enrichment_gee.py, extract_osm_roads.py
                                              covariate extraction (credentials / network; outputs versioned)
  seismic.py, hydro_gis.py, boundaries.py     ShakeMap exposure; DEM routing; official boundaries
  ward_polygons.py, official_wards.py         HRRP official and OpenStreetMap ward-boundary audits
  latent_icc.py                               latent-scale ICC of a random-intercept logit
  export_frontend_data.py                     data for the web map in frontend/
  features.py, dataset.py, spatial_splits.py  feature sets and leakage guard; design matrices; spatial CV and LOMO
  models.py, benchmark.py                     the four models; checkpointed benchmark
  unsupervised.py, pattern_mining.py          terrain typology, regions, funnel, recalled ICC; association rules
  spatial_mining.py, spatial_analysis.py      Moran's I; directional test, Knox, ward concordance, MEMs, shaking
  catchment_analysis.py, drivers_analysis.py  catchments vs wards vs grids; within-ward covariates, partitioning
  robustness.py, descriptive.py               nulls, sensitivity subsets, validation distances; causes and timing
  regions.py, revision_experiments.py         contiguous size-matched placebo partitions; experiments X0-X34
  figures.py, plotstyle.py                    paper and report figures and their shared visual style
  report.py, build_paper.py                   summaries, paired tests, generated tables; manuscript build helper
notebooks/                 executed notebooks and build_notebooks.py
results/                   metrics/, figures/, predictions/, tables/ (cache/ is git-ignored)
frontend/                  React web map of the inventory and results
tests/                     leakage guards, splits, models, statistical building blocks
reproduce_all.py           one command for everything
requirements.txt, LICENSE, CITATION.cff, pytest.ini
```

The manuscript sources (`paper/`) are kept locally and are not part of the repository.

---

## Reproducibility

- **Bit-for-bit on a CPU.** Every model is seeded independently, so results do not depend on which other models are
  run. Eigenvector computations use a fixed starting vector. A clean clone reproduces all result tables exactly
  (largest difference 0).
- **Offline from versioned inputs.** The raw inventory and every covariate extraction are versioned. The DEM,
  ShakeMap grids and official boundaries are public downloads, fetched once and cached.
- **Pinned environment.** Exact package versions are in `requirements.txt` (Python 3.12.8). No GPU or deep-learning
  stack is needed.
- **Checks.** `python -m src.assemble_master --check` verifies that the master table rebuilds identically from the
  raw inventory, and `pytest` runs 50 unit tests covering leakage guards, spatial splits, model determinism, official boundaries, and the
  statistical building blocks.

---

## Experiments that were tried and removed

Only experiments that change a conclusion, add a significant result or test the research question are kept. Among
those removed:

- **Graph neural networks** (GCN, GraphSAGE, GATv2 on five spring graphs): none beat a graph-free network.
- **Multilayer perceptron**: equal to logistic regression.
- **Kolmogorov–Arnold networks**: 0.668–0.676, never better than the random forest.
- **XGBoost**: duplicated CatBoost.
- **HDBSCAN, t-SNE, isolation forest, Louvain communities, LISA and scan-statistic maps, Mantel tests**: redundant,
  descriptive or underpowered.

---

## Limitations

- One district and one inventory; the diagnostics transfer, but effect sizes may not.
- A single cross-section; dates and causes of drying are recalled.
- "Dried" is recorded at an undated visit without an operational criterion or discharge measurement.
- Ward and survey team are fully confounded by design; ward effects cannot be attributed to enumerators without
  enumerator metadata.
- Earthquake exposure is an interpolated model product and varies mostly between wards.
- Calibration simulations used 60 outcomes per scenario from Gaussian random-Fourier fields (isotropic, covariate-signal and 3:1 anisotropic) rather than arbitrary hydrological network dependence; verification error recovery is evaluated under synthetic mislabelling regimes.

---

## Citation and license

If you use this code or the enriched dataset, please cite this work (`CITATION.cff`) and the original inventory:

- ICIMOD (2025). *Status of Springs in Seven Municipalities of Kavre, Nepal* [Data set].
  [doi:10.26066/RDS.1974131](https://doi.org/10.26066/RDS.1974131)
- Thapa, S., Pandit, A., Bhuchar, S., Dhakal, M. (2025). Citizen science approach for springshed management.
  *Data in Brief* 60, 111466. [doi:10.1016/j.dib.2025.111466](https://doi.org/10.1016/j.dib.2025.111466)
- Pandit, A., Thapa, S., Bhuchar, S., Dhakal, M., Kafle, S. (2026). Community-driven assessment of springs and
  ponds. *Environmental Challenges* 22, 101394. [doi:10.1016/j.envc.2025.101394](https://doi.org/10.1016/j.envc.2025.101394)

Code is MIT licensed (`LICENSE`). Data derivatives are CC BY 4.0, inherited from the ICIMOD dataset; official
boundaries are CC BY-SA 4.0 (geoBoundaries); official ward polygons are from HRRP Nepal via HDX (135 wards in Kavrepalanchok); OpenStreetMap ward relations are (c) OpenStreetMap contributors, ODbL 1.0.
