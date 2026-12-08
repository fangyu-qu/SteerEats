# SteerEats

SteerEats recommends New York City restaurants. It learns from Google Local reviews. The diner can steer the
list (for example: closer places, more cuisine types, less popular places) and see what changed. There are
two explanations. SHAP values explain the model score of a place. An exact Shapley split explains how many
places each steering control moved a restaurant up or down the list. The diner app works for one person or
for two people together. The Lab also compares group rules on simulated groups of three.

- **Eat Buddy** (the diner app): https://fangyu-qu.github.io/SteerEats/
- **Eat Buddy Lab** (results and explorer): https://fangyu-qu.github.io/SteerEats/lab.html

NYU DS-GA 3001 Visualization for Machine Learning, Fall 2026. Team 4: Fangyu Qu and Yila Cao.

## What is in this repository

| Folder or file | What it holds |
|---|---|
| `web/` | The website: Eat Buddy (`web/index.html`, code in `web/src/app/`) and the Lab (`web/lab.html`, code in `web/src/` and `web/src/views/`). Built with Vite, D3 and Leaflet. |
| `web/public/data/` | All JSON files the website reads. They are committed, so the site runs without the raw data. |
| `src/` | The Python pipeline. Scripts are numbered `01` to `41` (there is no `08` or `09`). Helper modules: `common.py`, `ranker_core.py`, `models.py`, `steering.py`, `group.py`, `app_engine.py`, `taxonomy.py`. |
| `scripts/` | `download_data.py` (raw data), `rank_change_forms.py` (a comparison in the paper), and two scripts for the October 31 project update. |
| `outputs/` | Reports (`.md`), result tables (`.csv`, `.json`) and the trained models. Per-user files are not committed. |
| `tests/` | Checks that the browser code gives the same answers as the Python code, plus their expected values. |
| `server/` | An optional FastAPI server for one-sentence steering and live profiles. The site works without it. |
| `config/` | `duplicate_listings.csv`, used by the cleaning step. |
| `notebooks/` | Only a short README. Code that makes a reported number is in `src/`. |
| `docs/img/` | Screenshots of an early version of the interface. |
| `.github/workflows/deploy-pages.yml` | Runs the checks, builds the site and publishes it to GitHub Pages. |
| `netlify.toml` | A fallback host setting. It is not used by the live site. |
| `requirements.txt` | Python packages for the pipeline (minimum versions). |
| `requirements-model-lock.txt` | Exact package versions for the October 31 logistic ranker only. |

The folder `data/` is not in git. You create it when you download the raw data (see [Data](#data)).

## Quick start

### Option 1: use the live site

Open the two links at the top. Nothing needs to be installed.

### Option 2: run the website on your computer

This needs only Node (we use Node 22; Vite 5 needs Node 18 or 20+). It uses the committed JSON files, so you
do not need the raw data or Python.

```bash
git clone https://github.com/fangyu-qu/SteerEats.git
cd SteerEats/web
npm install
npm run dev
```

Then open:

- http://localhost:5173/ for Eat Buddy
- http://localhost:5173/lab.html for the Lab

To build the static site into `web/dist`:

```bash
cd web
npm run build
npm run preview   # optional: serve the built site
```

## Setup for the full pipeline

You need this only if you want to rebuild the data, the models or the JSON files.

1. Python 3.13 (this is the version we tested). Create a virtual environment in the repository root:

   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Step 26 (similarity map) also imports matplotlib, which is not in `requirements.txt`:

   ```bash
   pip install matplotlib
   ```

3. Node 22, for the website and for the checks (some Python checks also call `node`).

4. An Anthropic API key, only for the optional language-model steps (see [API key](#api-key)).

All commands below are run from the repository root with the virtual environment active, unless a step says
`cd web`.

## Data

### Raw files

All raw files go in `data/raw/`. They are not in git.

| File | Source | Size | How to get it |
|---|---|---|---|
| `meta-New_York.json.gz` | Google Local 2021 (New York State), McAuley Lab (UCSD) | 61 MB, 272,189 businesses | `scripts/download_data.py` |
| `review-New_York.json.gz` | Google Local 2021 (New York State), McAuley Lab (UCSD) | 2.65 GB, 33,459,761 reviews | `scripts/download_data.py` |
| `nyc_nta_2020.geojson` | NYC Open Data, 2020 Neighborhood Tabulation Areas (`9nt8-h7nd`) | 262 areas | `scripts/download_data.py` |
| `nyc_inspections_by_restaurant.csv` | NYC Open Data, DOHMH Restaurant Inspection Results (`43nn-pn8j`), one row per restaurant (CAMIS) | 31,422 restaurants | **By hand** (see below) |

The Google files come from https://mcauleylab.ucsd.edu/public_datasets/gdrive/googlelocal/

### Step 1: download three files with the script

```bash
python scripts/download_data.py
```

The script needs no login. It writes to `data/raw/` and checks each file after download. If you already
downloaded the files, copy them from a folder instead:

```bash
python scripts/download_data.py --from-directory ~/Downloads
```

### Step 2: get the inspection file by hand

The script does not fetch the inspection file. Steps 03 and 10 read it. Step 12 uses the matches that step 03
writes. We fetched the file from the NYC Open Data dataset `43nn-pn8j` on October 31, 2026. We used this
`$select` and grouped by all the other selected fields:

```
$select=camis,dba,boro,building,street,zipcode,phone,cuisine_description,latitude,longitude,max(inspection_date) as last_inspection
```

Save it as `data/raw/nyc_inspections_by_restaurant.csv`. The header must be:

```
"camis","dba","boro","building","street","zipcode","phone","cuisine_description","latitude","longitude","last_inspection"
```

This dataset changes over time, so a new copy will not be the same as ours (see [Notes and limits](#notes-and-limits)).

### Folders the pipeline creates

| Folder | Written by | Main files |
|---|---|---|
| `data/processed/` | steps 01 to 04 | `restaurants_nyc.parquet` (24,857 restaurants), `reviews_nyc.parquet` (6,907,631 reviews), `inspection_matches.parquet`, `sample_interactions.parquet` |
| `data/clean/` | steps 11, 12 and later | `restaurants_clean.parquet` (24,724), `reviews_clean.parquet` (6,767,323), `interactions_clean.parquet` (418,914), `restaurant_attributes.parquet`, plus `shap/`, `cases/`, `rq1/` and others |

The sample is 20,000 random users (seed 42). Each had reviewed at least 10 different NYC restaurants since
2017-01-01. The time split is: training until 2019-11-30, validation from 2019-12-01, test from 2020-08-01 to
2021-04-30, and an unused tail from 2021-05-01.

### API key

Only these steps call a language model. They need `ANTHROPIC_API_KEY` in your shell environment and they
cost money:

| Step | Modes that call the model | Modes with no call |
|---|---|---|
| `src/30_theme_summaries.py` | `--check` (needs the key, spends nothing), `--pilot`, `--submit`, `--collect` | `--plan`, `--export`, `--compare` |
| `src/35_llm_aspects.py` | `--count` (needs the key, free token count), `--pilot`, `--submit`, `--collect` | `--plan`, `--features` |
| `src/40_nl_eval.py` | `--run` (about $0.02) | `--plan`, `--report` |
| `server/` | `POST /api/parse` | everything else |

Keep the key in your environment only. Never put it in a file in this repository, in `web/`, or in a URL.

```bash
export ANTHROPIC_API_KEY=...
```

## Run the pipeline

Legend:

- **slow**: several minutes or more (times are from our runs)
- **API**: needs the API key and costs money
- **optional**: not needed for the website or the main results

The trained final models are committed in `outputs/rankers_two_stage/` and `outputs/rankers/`. But several
later steps also read files in `data/clean/` that only steps 15 and 17 write (for example
`data/clean/shap/background.npz`). So to rebuild anything after step 17, run the steps in order from the start.

### A. Build the dataset

```bash
python src/01_build_nyc_restaurants.py     # restaurants inside NYC neighborhoods
python src/02_extract_nyc_reviews.py       # NYC restaurant reviews (~1 min)
python src/03_match_inspections.py         # match to DOHMH inspection records
python src/04_sample_and_split.py          # 20,000-user sample and time split
python src/10_data_audit.py --raw          # audit; --raw rescans the review file (~3 min)
python src/11_clean.py                     # clean data -> data/clean/
python src/12_restaurant_attributes.py     # cuisine group, chain, price, attributes
```

### B. Train and evaluate the rankers

```bash
python src/13_train_rankers.py                     # full-catalog protocol (slow, ~16 min)
python src/14_evaluate.py                           # intervals and tests for it (slow, ~12 min)
python src/15_train_two_stage.py                    # main two-stage protocol (slow, ~7 min)
python src/15_train_two_stage.py --seed 1           # extra seed, metrics only
python src/15_train_two_stage.py --seed 2           # extra seed, metrics only
python src/14_evaluate.py --protocol two_stage
python src/16_compare_protocols.py                  # outputs/MODEL_COMPARISON.md
python src/23_calibration.py                        # (slow, ~3 min)
```

The website and the Lab use the two-stage protocol (step 15): stage 1 finds about 200 candidates, and stage 2
re-ranks them with logistic regression, LightGBM or LambdaRank.

### C. Explanations and demo cases

```bash
python src/17_shap.py              # SHAP on 300 test users (slow, ~7 min)
python src/18_shap_explore.py      # (~1.5 min)
python src/39_lambdarank_shap.py   # must run before step 22
python src/19_export_cases.py      # 24 demo cases -> web/public/data/cases/
```

### D. Steering trade-offs (RQ1) and Lab data

```bash
python src/20_rq1_sweep.py          # (slow, ~5 min)
python src/21_rq1_frontier.py
python src/22_model_lens.py         # (~1 min)
python src/24_export_evaluation.py
python src/25_export_tradeoff.py
python src/26_similarity_map.py     # needs matplotlib (~2 min)
python src/27_case_studies.py
python src/28_user_study.py --tasks # optional: tasks for a planned study that was not run (~6 min)
python src/29_export_restaurant_detail.py
```

### E. Review themes (optional, API)

The theme files are committed. To rebuild them, the step calls the model in a batch. Start with `--check`
and `--plan`, then run the other modes in this order:

```bash
python src/30_theme_summaries.py --check
python src/30_theme_summaries.py --plan
python src/30_theme_summaries.py --pilot 20
python src/30_theme_summaries.py --submit
python src/30_theme_summaries.py --collect --wait
python src/30_theme_summaries.py --export
python src/30_theme_summaries.py --compare
```

### F. Groups, cold start, retrievers and text features

```bash
python src/33_rq2_groups.py          # RQ2 groups (slow, ~10 min)
python src/32_cold_start.py          # (slow, ~10 min)
python src/37_retriever_ablation.py  # (~2 min)
python src/34_text_sample.py         # review text sample and bag-of-words features
```

Optional, API: language-model aspect features. Run the modes in this order:

```bash
python src/35_llm_aspects.py --plan
python src/35_llm_aspects.py --count
python src/35_llm_aspects.py --pilot
python src/35_llm_aspects.py --submit
python src/35_llm_aspects.py --collect
python src/35_llm_aspects.py --features
```

Text-feature comparison (slow, ~10 min per seed; the LLM feature set needs the output of
`35_llm_aspects.py --features`):

```bash
python src/36_llm_ablation.py --seed 42
python src/36_llm_ablation.py --seed 1
python src/36_llm_ablation.py --seed 2
python src/36_llm_ablation.py --report
```

### G. Export the diner app

```bash
python src/38_export_overview.py
python src/40_nl_eval.py --plan       # --run is API; --report needs the saved answers
python src/41_export_app.py           # (slow, about 15 min)
python src/31_export_serving_bundle.py  # optional, only for the local server (run after step 41)
```

### Steps that run on a fresh clone

These steps read only committed files, so they work without `data/`. Most of them overwrite committed
files (for example `outputs/MODEL_COMPARISON.md`, `outputs/rq1/RQ1.md` and files in `web/public/data/`).
`git status` shows what changed, and `git restore .` puts the committed versions back.

```bash
python src/16_compare_protocols.py
python src/21_rq1_frontier.py
python src/22_model_lens.py --cases-only
python src/24_export_evaluation.py
python src/25_export_tradeoff.py --cases-only
python src/27_case_studies.py
python src/28_user_study.py --tasks
python src/40_nl_eval.py --plan
python3 -B scripts/rank_change_forms.py
```

### Old steps (October 31 project update)

Steps 05, 06 and 07 are from the October 31 project update. Steps 13 and 15 replaced them, and their
numbers are not comparable with the final ones (different catalog and uncleaned data). Steps 01 to 04 are
still needed by the final pipeline. To rerun the October logistic ranker with the exact package versions
(Python 3.11), when `data/processed/sample_interactions.parquet` from step 04 already exists:

```bash
python3.11 -m venv ../steereats-oct-venv
../steereats-oct-venv/bin/python -m pip install -r requirements-model-lock.txt
STEEREATS_PYTHON="$PWD/../steereats-oct-venv/bin/python" bash scripts/run_first_ranker.sh
```

The runner uses `.venv/bin/python`, or the interpreter given in `STEEREATS_PYTHON`. With a separate
environment, the Python 3.13 `.venv` of the main pipeline stays unchanged. The runner writes to `outputs/logistic_ranker/`.

## Reproduce the paper's figures and tables

Every screenshot in the paper was taken from the live site in a browser. You can see the same views on the
live site or on a local copy (`cd web && npm run dev`). The data files are already committed. The table
also names the script that writes each data file, if you want to rebuild it. For Fig. 6 and Fig. 8 we made
the chart text larger for print. The numbers and marks are the same as on the site.

Lab links below start with `https://fangyu-qu.github.io/SteerEats/lab.html`. The Lab reads its state from the
part of the address after `#`. A short file name in the "Data file" column is in `web/public/data/`.

| Paper item | Where on the site and what to set | Data file | Script |
|---|---|---|---|
| Fig. 1 (teaser) | Lab, `#tab=explorer&case=demo_02&model=lmr&km=2&cui=6&sel=58` (`sel=58` selects Schnipper's). Three cards: the control panel, "How your top 10 changed" and "Where the list went". | `cases/demo_02.json`, `nyc_nta.geojson`, `nyc_boroughs.geojson`, `nta_index.json` | `src/19_export_cases.py` (the three map files have no script) |
| Table 1 (data funnel and time split) | Not on the site. | `outputs/data_audit/AUDIT.md`, `outputs/cleaning/CLEANING_LOG.md` | `src/10_data_audit.py`, `src/11_clean.py` |
| Fig. 2 (pipeline) | A diagram, no data. | none | none |
| Fig. 3 (two explanations) | Lab, same address as Fig. 1. Open row 1 in "Your top 10" and look at "Why the model recommends this place". | `cases/demo_02.json` | `src/19_export_cases.py`; the Shapley split is computed in the browser (`web/src/steer.js`) |
| Fig. 4 (Eat Buddy) | Eat Buddy, `https://fangyu-qu.github.io/SteerEats/#a=profile_06&b=profile_22&by=fair`. Left: the list. Right: "See why" for Dosa Delight, with "Its stars over time" and "What reviewers wrote" open. | `app/index.json`, `app/places.json`, `app/profile_06.json`, `app/profile_22.json`, `detail/demo_22.json`, `themes/demo_22.json` | `src/41_export_app.py`, `src/29_export_restaurant_detail.py`, `src/30_theme_summaries.py` |
| Fig. 5 (rankers) | Lab, `#tab=overview`, first card "Which ranker finds the places people go next?" | `evaluation.json` | `src/24_export_evaluation.py` (reads `outputs/rankers_two_stage/test_intervals.csv` from `src/14_evaluate.py --protocol two_stage`) |
| Fig. 6 (SHAP shares) | Lab, `#tab=analysis`, first card ("All three models rely most on popularity and recency"). Leave "Compare with selected user" off. | `model_lens.json` | `src/22_model_lens.py` (reads the output of `src/17_shap.py` and `src/39_lambdarank_shap.py`) |
| Fig. 7 (trade-off) | Lab, `#tab=overview`, second card "How much relevance do closer recommendations cost?". This card always shows LambdaRank. | `tradeoff.json` | `src/25_export_tradeoff.py` (reads `outputs/rq1/joint_grid.csv` from `src/20_rq1_sweep.py`) |
| Fig. 8 (groups) | Lab, `#tab=overview`, third card "Does protecting the least satisfied member reduce recommendation quality?", LambdaRank (the default). | `rq2.json` | `src/33_rq2_groups.py` |
| Table 2 (matched outcomes) | Not on the site. Column "Kept" in `outputs/rq1/RQ1.md`. | `outputs/rq1/matched_targets.csv` | `src/20_rq1_sweep.py`, then `src/21_rq1_frontier.py` |
| Sec. 6.7 (stage log vs Shapley split) | Not on the site. | `cases/demo_*.json` | `python3 -B scripts/rank_change_forms.py` (prints to the terminal) |

Notes:

- In the Lab, `model` can be `lr` (logistic regression), `lgbm` (LightGBM) or `lmr` (LambdaRank).
- A few counts in Table 1 are not saved in any output file: the raw business count (one line per business in
  `meta-New_York.json.gz`), the users after cleaning, and the users and shares per split.
- The map tiles come from OpenStreetMap, so the maps need an internet connection.

## Checks

The checks test that the browser code (`web/src/`) gives the same answers as the Python code (`src/`). They
use committed files only, unless a line says otherwise. Run them from the repository root. The Node checks
import only Node built-ins and files in `web/src/`, so they need no `npm install`.

These seven Node checks run before every deployment. The GitHub Actions workflow runs them, and if one fails,
nothing is published:

```bash
node tests/replay.mjs
node tests/check_ledger.mjs
node tests/check_lens.mjs
node tests/check_tradeoff.mjs
node tests/check_preview.mjs
node tests/check_detail.mjs
node tests/check_themes.mjs
```

We also run these by hand:

```bash
node tests/check_group.mjs
python tests/check_group.py
python tests/check_steering.py
python tests/check_nl.py           # no model call, no cost
python tests/check_app.py
python tests/check_time_safety.py  # needs data/
python tests/check_serving.py      # needs server/bundle from src/31_export_serving_bundle.py
cd web && npm run build
```

| Check | What it tests |
|---|---|
| `replay.mjs` | Steering in `web/src/steer.js` equals `src/steering.py` on all 24 demo cases; both rank-change splits add up exactly. |
| `check_ledger.mjs` | The score ledger starts at the SHAP base, and model score plus penalties equals the steered score. |
| `check_lens.mjs` | Top-10 overlap, Kendall tau and SHAP group shares equal `src/22_model_lens.py`. |
| `check_tradeoff.mjs` | Trade-off values and frontiers equal `src/25_export_tradeoff.py` and `outputs/rq1/frontiers.csv`. |
| `check_preview.mjs` | Control previews equal the Python target solver. |
| `check_detail.mjs` | Ratings over time equal step 29, and the counts at the snapshot equal the demo cases. |
| `check_themes.mjs` | Theme files cite only reviews from before the snapshot, with short quotes and no contact details. |
| `check_group.py` | `tests/group_expected.json` still matches `src/group.py`. |
| `check_group.mjs` | `web/src/group.js` gives the same answers as `tests/group_expected.json`. |
| `check_steering.py` | Each control moves the top 10 in the right direction. |
| `check_nl.py` | One-sentence steering gives the same lists in the browser and in Python. |
| `check_app.py` | `web/src/app/engine.js` equals `src/app_engine.py`; app files hold no user id or visit list. |
| `check_time_safety.py` | Features are time-safe: truncation test, eligibility, no snapshot-only metadata, and review text older than the text cutoff. |
| `check_serving.py` | The local server gives the same answers as the exported app files. |

### Deployment

The workflow `.github/workflows/deploy-pages.yml` runs on every push to `main` that changes `web/`, `tests/`,
`outputs/rq1/frontiers.csv` or the workflow file. It can also be started by hand. It uses Node 22, runs
`npm ci` in `web/`, runs the seven Node checks, runs `npm run build` and publishes `web/dist` to GitHub Pages.

## Optional local server

The site works without a server. Without it, the sentence box uses keyword rules, and group members borrow
one of the 24 sample tastes. The server adds:

| Endpoint | What it does | Needs |
|---|---|---|
| `GET /api/health` | Status, and calls and cost since start | nothing |
| `POST /api/parse` | Reads one sentence with a language model (Claude Haiku 5.5) | `ANTHROPIC_API_KEY` |
| `POST /api/search` | Restaurant search by name | `server/bundle/` |
| `POST /api/party` | Scores one or two members live | `server/bundle/` |

Start it from the repository root:

```bash
.venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8787
```

With `cd web && npm run dev` running at the same time, the dev site sends `/api` to the server.

To run the whole app as one process, build the site first. The server then also serves it:

```bash
cd web && npm run build && cd ..
.venv/bin/python src/31_export_serving_bundle.py   # needs data/; run after step 41
.venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8787
```

Then open http://127.0.0.1:8787/.

`server/bundle/` is git-ignored and must stay private, because it holds real reviewers' visit lists. To allow
another website to call the server, set `STEEREATS_ORIGINS` to a comma-separated list of origins.

## Results

Test period 2020-08-01 to 2021-04-30, 8,025 test users, two-stage protocol (200 candidates). Some rows use a
subset; the row says so. Brackets are 95% bootstrap intervals (over users, or over groups for the group row).

| Result | Value | File |
|---|---|---|
| NDCG@10, LambdaRank | 0.0508 [0.0480, 0.0537] | `outputs/rankers_two_stage/EVALUATION.md` |
| NDCG@10, LightGBM | 0.0482 [0.0456, 0.0510] | same |
| NDCG@10, logistic regression | 0.0481 [0.0453, 0.0509] | same |
| NDCG@10, Item-CF | 0.0453 [0.0428, 0.0480] | same |
| NDCG@10, popularity | 0.0021 [0.0016, 0.0025] | same |
| NDCG@10 difference, LambdaRank minus logistic regression | +0.0027 [+0.0011, +0.0043], Wilcoxon p = 0.0034 | same |
| NDCG@10 difference, LightGBM minus logistic regression | +0.0002 [-0.0015, +0.0020], Wilcoxon p = 0.97 (no clear difference) | same |
| Stage-1 recall: share of a user's later-liked places that reach the 200 candidates | 0.3107 [0.3031, 0.3184] | same, and `outputs/retrievers/RETRIEVERS.md` |
| NDCG@10 kept when mean distance is at most 2 km (2,000 users) | 86% / 87% / 87% (LR / LightGBM / LambdaRank) | `outputs/rq1/RQ1.md` |
| Other-borough neighborhoods reachable by steering (2,000 users) | 32.9% / 40.7% / 40.3% (LR / LightGBM / LambdaRank) | `outputs/rq1/RQ1.md` |
| Groups, least misery vs average (1,000 random groups of three, LambdaRank) | worst-off satisfaction +0.0484 [+0.0470, +0.0499]; member NDCG@10 -0.0095 [-0.0120, -0.0071] | `outputs/rq2/RQ2.md` |
| Groups, mix of average and least misery, weight w on the lowest member (same random groups, LambdaRank) | worst-off satisfaction 0.539 / 0.566 / 0.587 and member NDCG@10 0.0175 / 0.0143 / 0.0080 at w = 0 / 0.4 / 1 | `outputs/rq2/RQ2.md` (section "Blend") |
| Cold start, 3 / 5 / 10 liked places (LambdaRank, 5,071 users with at least 10 liked places) | keeps 62% / 72% / 87% of full-history NDCG@10 | `outputs/cold_start/COLD_START.md` |
| One-sentence steering, 64 test sentences read fully right | language model 56 (88%), keyword rules 45 (70%) | `outputs/nl_steering/NL_EVAL.md` |

More results are in `outputs/MODEL_COMPARISON.md` (seeds and the full-catalog protocol), `outputs/shap/`,
`outputs/calibration/` and `outputs/llm_features/ABLATION.md`.

## Notes and limits

### Why a rebuild can give different numbers

- **Saved language-model answers are not in git.** The theme summaries, the aspect features and the
  one-sentence evaluation were built from saved model answers. To rebuild them, you must call the model
  again, and new answers will not be exactly the same.
- **The inspection data changes.** Our copy was fetched on October 31, 2026, and lists only restaurants
  active in recent years. A newer copy changes the inspection matches, and these can change a restaurant's
  cuisine group.
- **Seeds.** Seeds 42, 1 and 2 move the two-stage numbers a little (see `outputs/MODEL_COMPARISON.md`).
- **Package versions.** `requirements.txt` gives minimum versions. The versions used by the final rankers are
  recorded in `outputs/rankers_two_stage/run_metadata.json`.
- **October results.** The October 31 numbers used a different catalog and uncleaned data, so they are not
  comparable with the final numbers.

### Privacy of the published data

- The website holds only the 24 demo cases, the 24 sample tastes built from them, and aggregate files. A demo
  case has no user id and no list of past visits. Its home location is rounded to two decimals (about 1 km).
  It does mark which of its 200 candidates the user liked later, for the evaluation views.
- Per-user result files (`*_per_user.csv`) and `server/bundle/` are not in git.

### Use of AI

- The food stickers, the Tomato and Tofu avatars and the brand pictures in `web/public/illustrations/` are
  AI-generated images (Magic Patterns). They are not photos of the restaurants.
- The review themes in the place drawer were written by a language model (Claude Sonnet 5.5,
  `src/30_theme_summaries.py`). The script checks that each quote appears in the review it cites.
- The aspect features in the text-feature comparison were labeled by another language model (Claude Haiku 5.5,
  `src/35_llm_aspects.py`). The optional server uses the same model to read one sentence.
- In `outputs/03_match_audit_sample.csv`, the `claude_check` column is a first pass by an AI assistant, not a
  manual check.

## Data citation

The Google Local data comes from the McAuley Lab (UCSD). The data page asks users to cite:

- Li, Shang and McAuley (ACL 2022)
- Yan et al. (SIGIR 2023)

The inspection records and neighborhood boundaries come from NYC Open Data (datasets `43nn-pn8j` and
`9nt8-h7nd`).
