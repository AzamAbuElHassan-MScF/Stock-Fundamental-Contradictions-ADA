# Stock Fundamental Contradictions

**Do contradictions between firms' fundamental signals predict six-month stock outperformance?**

Semester project, Advanced Data Analytics, HEC Lausanne (UNIL), Autumn 2026.
Author: Azam Abu El Hassan

- **Paper:** [`paper/paper.pdf`](paper/paper.pdf)
- **Video presentation (~15 min):**Video: [video/presentation.mov](video/presentation.mov) (download to watch)

---

## Research question

Firms often send mixed signals. Sales can grow while margins shrink, profits can rise while cash flow does not, and profitability can look strong while leverage is high. This project asks three questions.

1. Do **contradictions** between four families of fundamental signals carry **out-of-sample** information about whether a stock will beat the **median stock** over the next six months, **beyond** market-based predictors and the fundamentals themselves? The four families are growth, profitability, cash conversion and financial risk.
2. Is this information **concentrated where arbitrage is costly**, that is, in small and illiquid firms?
3. Does a flexible model (gradient boosting) capture anything a linear model (logit) misses? If so, what?

## Main findings

All results are out of sample. The test period covers formation months from February 2021 to June 2025, which gives 53 monthly cross-sections.

The main metric is the **mean within-month AUC**: the AUC is computed in each formation month, then averaged across months. Models are therefore judged on how well they rank firms against each other, not on market timing. Confidence intervals come from a block bootstrap over months (6-month blocks, 2,000 replications).

| Comparison | Δ mean monthly AUC | 95% CI | Significant |
|---|---|---|---|
| M2 vs M1 (fundamentals), logit | +0.0046 | [+0.0014, +0.0078] | yes |
| M2 vs M1 (fundamentals), boosting | +0.0063 | [+0.0024, +0.0102] | yes |
| M3 vs M2 (contradictions), boosting | +0.0005 | [−0.0005, +0.0013] | no |
| M3 vs M2 (contradictions), logit on ranks | +0.0001 | [−0.0001, +0.0003] | no |
| Boosting vs logit, raw features (M3) | +0.0036 | [+0.0017, +0.0064] | yes |
| Boosting vs logit, rank features (M3) | −0.0005 | [−0.0031, +0.0023] | no |

1. **Fundamentals add significant predictive power** beyond market variables.
2. **Contradictions add none.** This holds for every model and every test year. It also holds after excluding microcaps and utilities, where the only gain is a statistically significant but economically negligible +0.0006 for the rank logit.
3. **There is no concentration where arbitrage is costly.** The incremental AUC of contradictions is zero among small and low-turnover firms.
4. **The flexible model has no real advantage.** Gradient boosting beats a logit on raw features, but the gap closes once the fundamentals are rank-transformed. Partial dependence plots show what boosting captures: a hump-shaped effect of sales growth, and loss thresholds in profitability and cash generation.
5. **Economically, contradictions add nothing either.** Equal-weighted top-decile portfolios earn about 6.8% a year, against −1.1% for the equal-weighted universe (August 2021 to July 2025). These portfolios are built from overlapping six-month cohorts and returns are net of size-dependent trading costs. The market-only model already delivers this spread, and contradictions add nothing. The spread plausibly reflects a tilt towards large, low-volatility firms and is not risk-adjusted.

## Data and licence

All data come from **WRDS** (Wharton Research Data Services), accessed through the HEC Lausanne subscription.

> **Licence.** CRSP (Center for Research in Security Prices) and S&P Compustat data are licensed for academic use by subscribing institutions and **may not be redistributed**. They are therefore **not included** in this repository. Requirement 4.15 is met by the extraction code and the instructions below. Running them requires a WRDS account with access to CRSP and Compustat North America.

### How to obtain the data

The raw files used for this project were downloaded from the **WRDS web interface** (query forms, CSV export), using the tables, variables, periods and filters listed below. Save them in `data/raw/` under the file names shown.

Compustat can be saved as `compustat_quarterly.csv`. The first cells of `01_data_quality` then convert it once to `compustat_quarterly.parquet`, the format read by the notebooks (with `gvkey` kept as text). The CRSP and CCM files are used as CSV directly.

The same extraction is also available as code. `notebooks/00_get_data.ipynb` connects to WRDS with the `wrds` Python package and writes the four files to `data/raw/`.

| File (`data/raw/`) | Source | Content |
|---|---|---|
| `crsp_monthly.csv` | CRSP monthly stock file (CIZ format) | `PERMNO, HdrCUSIP, PrimaryExch, ShareClass, SecurityType, SecuritySubType, ShareType, Ticker, PERMCO, SICCD, MthCalDt, MthPrc, MthRet, MthRetx, MthRetFlg, MthVol, ShrOut`, 1990–2025 |
| `crsp_delisting.csv` | CRSP delisting events (CIZ) | `permno, delistingdt, delactiontype, siccd, deldtprc, delret, delretmisstype, delamtdt` |
| `ccm_links.csv` | CRSP/Compustat Merged link history | `gvkey, tic, LINKPRIM, LIID, LINKTYPE, LPERMNO, LPERMCO, LINKDT, LINKENDDT` |
| `compustat_quarterly.parquet` | Compustat North America Fundamentals Quarterly | `gvkey, conm, tic, sic, datadate, fyearq, fqtr, fyr, rdq, curcdq, atq, ltq, ceqq, cheq, dlcq, dlttq, saleq, oibdpq, oiadpq, niq, xintq, oancfy`; filters `datafmt = STD`, `indfmt = INDL`, `consol = C`, 1989–2026 |

### Sample construction

- **Universe:** US common stocks (`SecurityType = EQTY`, `ShareType = NS`) on NYSE, AMEX and NASDAQ. Financials (SIC 6000–6999) are excluded.
- **Point-in-time accounting:** fundamentals are used only after their public release date (`rdq`). This is checked in the notebooks. `oancfy` is reported year-to-date, so it is de-cumulated within each fiscal year.
- **Linking:** CRSP and Compustat are matched through the historical CCM links (`LC`/`LU`, primary `P`/`C`), using only links valid in each month.
- **Target:** `outperform_6m = 1` if the six-month forward return beats the cross-sectional median of the same formation month.
- **Delisted firms are kept.** The return of the delisting month includes the CRSP delisting return. After delisting, the position is held in cash (0%).
- **Final modelling sample:** 1,395,098 firm-months, 14,184 securities, April 1991 to June 2025.

## Method

| Model | Predictors |
|---|---|
| **M1: market** | log market cap, momentum (12-2), 12-month volatility, log 3-month turnover |
| **M2: + fundamentals** | M1 + sales growth (YoY), profitability, cash generation, financial risk |
| **M3: + contradictions** | M2 + signed rank gaps (growth − profitability, profitability − cash) + dispersion of the four fundamental ranks |

- **Algorithms:**
  - logistic regression, in three variants: raw features, cross-sectional ranks, and ranks plus non-linear terms
  - histogram gradient boosting
- **Temporal split:** train on 1991-04 to 2015-06, validate on 2016-02 to 2020-06, test on 2021-02 to 2025-06.
  - An embargo of at least six months separates each period, because the six-month targets overlap.
  - Final models are refit on training + validation, and the test set is used once.
- **Evaluation:**
  - mean within-month AUC, with block-bootstrap confidence intervals
  - year-by-year results
  - size and turnover terciles
  - a robustness check excluding microcaps (below the NYSE 20th percentile) and utilities (SIC 4900–4999)
  - top-decile portfolios net of size-dependent trading costs

## Repository structure

Each stage of the work has its own notebook, and each notebook runs from top to bottom in a fresh kernel. Shared code lives in `src/` and is imported by the notebooks.

```
Stock-Fundamental-Contradictions/
├── README.md
├── requirements.txt                 # packages required to run the code
├── paper/
│   └── paper.pdf                    # research paper (SIAM article style)
├── video/                           # placeholder; the recording is linked at the top of this file
├── src/
│   └── sfc/                         # shared module, imported by the notebooks
│       ├── config.py                # paths, sample dates, feature sets, model and cost settings
│       ├── models.py                # logit and gradient boosting constructors
│       ├── evaluation.py            # temporal split, within-month AUC, block bootstrap, feature helpers
│       └── plotting.py              # figure style and saving
├── notebooks/
│   ├── 00_get_data.ipynb            # Stage 1: download data from WRDS
│   ├── 01_data_quality.ipynb        # Stage 2: CRSP checks, universe definition
│   ├── 02_data_preparation.ipynb    # Stage 2: market features, delistings, target
│   ├── 03_feature_engineering.ipynb # Stage 2: Compustat, point-in-time merge, contradictions
│   ├── 04_modeling.ipynb            # Stage 3: nested models, split, validation, final fit
│   ├── 05_evaluation.ipynb          # Stage 3: out-of-sample tests, robustness, portfolios (CSV results)
│   └── 06_figures_tables.ipynb      # Stage 4: every figure (PDF/PNG) and table (LaTeX) in the paper
├── data/
│   ├── raw/                         # WRDS extracts (not included, see "Data and licence")
│   └── processed/                   # generated by notebooks 01–03 (not included)
└── results/
    ├── models/                      # fitted final models
    ├── figures/                     # figures of the paper and supplementary figures (PDF and PNG)
    └── tables/                      # results (CSV) and tables of the paper (LaTeX)
```

## How to reproduce

1. **Create the environment** (Python 3.11 or later; developed with Python 3.12):
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Obtain the data** with `notebooks/00_get_data.ipynb`. This step needs a WRDS account.
3. **Run the notebooks in order**, from the `notebooks/` folder: `01` → `02` → `03` → `04` → `05` → `06`. Each notebook reads the outputs of the previous one from `data/processed/` or `results/`.
4. Figures are written to `results/figures/`. Result tables (CSV) and the LaTeX tables of the paper are written to `results/tables/`.

Random seeds are fixed (`random_state = 42`). All settings are defined once, in `src/sfc/config.py`: sample dates, feature sets, hyperparameters and trading costs.

### Requirements and running time


Running times measured with each notebook executed from top to bottom in a fresh kernel
(`jupyter nbconvert --to notebook --execute`):

| Stage | Notebook | Approx. running time |
|---|---|---|
| Obtain data | `00_get_data` | depends on the WRDS connection |
| Prepare data | `01`, `02`, `03` | ~3 min (28 s, 1 min 32 s, 41 s) |
| Fit models | `04` | ~1 min |
| Evaluate | `05` | ~25 s |
| Figures and tables | `06` | ~16 s |
| **Total (01–06)** | | **~4.5 min** |

- **Where the results were produced:** a MacBook Air (Apple M2, 8 GB RAM, macOS 15.3), Python 3.12. The notebooks do not depend on the operating system.
- **Memory:** 8 GB of RAM is enough for the whole pipeline. The largest object is the monthly panel (about 1.9 million rows).
- **Resources beyond the provided workspace:** a **WRDS account** with access to CRSP and Compustat North America, needed only to obtain the data. No other licence, GPU or external service is required.

## Figures and tables in the paper

Every result in the paper is produced by code in this repository. `05_evaluation` computes the results and saves them as CSV. `06_figures_tables` turns them into the figures (PDF/PNG) and the LaTeX tables (`tab_*.tex`).

| In the paper | Produced by | File | Content |
|---|---|---|---|
| Table 1 | `04_modeling` | notebook output | Temporal split of the modelling sample |
| Table 2 | – | – | Definitions of the fundamental indicators (no computed result) |
| Table 3 | `01`, `02`, `03` | notebook outputs | Sample construction |
| Table 4 | `06_figures_tables` | `results/tables/tab_auc.tex` | Mean within-month AUC on the test sample |
| Table 5 | `06_figures_tables` | `results/tables/tab_incremental.tex` | Incremental AUC, block bootstrap |
| Table 6 | `06_figures_tables` | `results/tables/tab_top_decile.tex` | Top-decile portfolios, six-month returns |
| Table 7 | `06_figures_tables` | `results/tables/tab_annualized.tex` | Annualised portfolio performance |
| Figure 1 | `06_figures_tables` | `results/figures/fig2_incremental_auc` | Incremental AUC of all comparisons, 95% CIs (main result) |
| Figure 2 | `06_figures_tables` | `results/figures/fig4_pdp` | Partial dependence plots, gradient boosting vs logit |
| Figure 3 | `06_figures_tables` | `results/figures/fig5_by_size_turnover` | Incremental AUC of contradictions by size and turnover |
| Figure 4 | `06_figures_tables` | `results/figures/fig7_cumulative_performance` | Cumulative net-of-cost performance of top-decile portfolios |

**Supplementary outputs, not shown in the paper:**

- `results/figures/fig1_sample_split`: modelling sample over time and temporal split
- `results/figures/fig3_monthly_auc`: within-month AUC over the test period, monthly M3 − M2 difference
- `results/figures/fig6_correlations`: correlations between fundamental ranks and contradictions
- `results/tables/tab_robust_auc.tex`: AUC in the robustness sample (no microcaps, no utilities)
- `results/tables/*.csv`: all results written by `05_evaluation`

## Limitations

- **Short test period.** There are 53 monthly cross-sections (2021–2025), in an unusual market environment, and 2025 has only six formation months.
- **Overlapping targets.** Six-month targets overlap. This is handled with embargoes and a block bootstrap, but the effective number of independent observations is small.
- **Partial dependence assumes independent features.** The contradiction measures are built from the fundamentals' ranks, so they are not independent of the fundamentals.
- **Portfolio results are not risk-adjusted,** and trading costs are stylised assumptions by size.
- **Hyperparameters were not tuned.** Gradient boosting hyperparameters were fixed a priori.

## Declaration of tools and code not written by the author

The full declaration is provided in Appendix A of the research paper,
in accordance with Sections 5 and 6 of the course requirements.

### Tools used

- **Python and Jupyter:** data processing, statistical analysis,
  machine learning and visualization.
- **Libraries:** pandas, NumPy, pyarrow, scikit-learn, matplotlib,
  joblib and wrds, used as intended.
- **WRDS:** access to CRSP and Compustat data through the
  University of Lausanne subscription.
- **GitHub:** version control, code organization and documentation.
- **Overleaf and LaTeX:** report preparation using the SIAM template.

### Generative AI and coding assistance

- **ChatGPT (OpenAI):** assistance with methodological discussions,
  code debugging, literature identification, interpretation of results,
  report structuring and academic writing.

- **GitHub Copilot:** code completion, assistance with Python syntax,
  debugging and minor code refactoring.

- **Claude (Anthropic):** programming assistance, including code
  development, generation, debugging, refactoring and documentation,
  particularly for the following components:
  - The shared Python module `src/sfc/`, including evaluation
    functions, block bootstrap, temporal splitting and model
    constructors.
  - The WRDS extraction notebook `00_get_data` and the Compustat
    conversion cell in `01_data_quality`.
  - The reorganization of `04_modeling` and the evaluation
    procedures in `05_evaluation`.
  - Figure and table generation in `06_figures_tables`.

  Claude was also used to review the pipeline for potential
  look-ahead and survivorship bias, and to assist with documentation
  and report revision.

### Code attribution and authorship

No code from the course material, other repositories, articles,
forums or other persons was reused.

The research question, methodological decisions and empirical
analysis were conducted by the author, with support from the
aforementioned tools.

The author remains fully responsible for the code, the accuracy
of the reported results, their financial interpretation and
the final content of this submission.

## Licence

The code is shared for academic evaluation. The data are subject to the WRDS, CRSP and S&P Compustat licence terms and are not distributed.
