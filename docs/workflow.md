# Workflow

This document explains how to prepare inputs, run the analysis, review quality
assurance outputs, and regenerate final results.

## 1. Environment setup

Python 3.11 or newer is recommended. Create and activate a virtual environment,
then install the provisional dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The foundation has been tested locally with Python 3.14.4. VS Code may discover
an installed interpreter even when its folder is not included in the terminal's
`PATH`; select the interpreter before opening a new integrated terminal.

Exact dependency versions will be locked after the migrated scripts pass the
first clean installation test.

For local development, copy `config/local.example.yaml` to
`config/local.yaml` and set `local.data_root` to the existing data directory.
The local file is ignored by Git.

## 2. Required inputs

Expected paths and field names are defined in `config/settings.yaml`.

- 2021 Census DA and DB boundaries
- 2021 Census geographic attribute and population file
- 2021 Census Profile variables used in the equity analysis
- Can-ALE data
- Cleaned Metro Vancouver park polygons
- Validated park entrances
- Google rating and review-count data

Optional:

- Vancouver park-level sentiment scores

## 3. Run sequence

1. `01_network.py` — prepare the shared pedestrian network.
2. `02_parks.py` — clean parks and derive or validate entrances.
3. `03_population.py` — prepare DB population points and DA boundaries.
4. `04_reachability.py` — calculate DB-to-park network reachability.
5. `05_supply.py` — aggregate reachability and accessible park area to DAs.
6. `06_experience.py` — aggregate eligible ratings to DAs.
7. `07_divergence.py` — classify supply-experience divergence.
8. `08_equity.py` — join equity variables and produce equity summaries.
9. `09_statistics.py` — correlations, tests, and regression.
10. `10_figures.py` — publication-ready maps and figures.

`run_pipeline.py` will execute the applicable stages for one city, all six
cities, or the combined study area.

Current foundation checks:

```powershell
python scripts/run_pipeline.py --list-areas
python scripts/run_pipeline.py --area vancouver --check-only
python scripts/run_pipeline.py --area all --check-only
python scripts/run_pipeline.py --area metro --check-only
```

Use `--dry-run` to display the stage commands without executing them.

### Stage 01: shared pedestrian network

The network is shared by all six municipalities and the combined analysis. A
normal Stage 01 run validates and reuses the existing artifacts:

```powershell
python scripts/run_pipeline.py --area metro --stages 01
```

Rebuilding downloads OpenStreetMap data and atomically replaces the shared
network only after the new files pass validation. It must be requested
explicitly:

```powershell
python scripts/run_pipeline.py --area metro --stages 01 --force
```

### Stage 02: shared parks and entrances

The prepared parks and entrances are also shared. A normal Stage 02 run checks
the CSV and GeoPackage pairs, park-to-entrance coverage, eligibility decisions,
small-park exceptions, and isolated-park removals without regenerating anything:

```powershell
python scripts/run_pipeline.py --area metro --stages 02
```

Use `--force` to rebuild the inventory from the 2022 municipal source, apply all
tracked eligibility decisions, regenerate entrances, validate the temporary
artifacts, and replace the prior files only after every check passes:

```powershell
python scripts/run_pipeline.py --area metro --stages 02 --force
```

The current validated rebuild contains 1,650 connected parks and 11,244
park-to-network entrances. It preserves every previously validated park and
park-node pair while adding reviewed corrections. Sixteen sub-0.1 ha parks are
retained under the proposal's documented Google-presence or recreational-
infrastructure exception. Four otherwise eligible island or isolated records
are excluded because no pedestrian-network edge exists within the 100 m
fallback limit; they remain in the Stage 02 QA layer. Each forced rebuild also
writes `outputs/metro/tables/metro_02_rebuild_comparison.csv`, which preserves
the old-versus-new audit counts independently of the routine validation summary.

### Stage 03: Census population and neighbourhoods

Stage 03 selects the configured CSDs, prepares DA and DB boundaries, joins 2021
DB population, and uses Statistics Canada's official DB representative-point
coordinates (`DBRPLAMX` and `DBRPLAMY`). These points are designed to be near
the geographic centre while remaining on land and inside the DB where possible.
New files are generated under this repository's ignored
`data/interim/census/<area>/` folder; the original project outputs are not
modified.

Build the six city datasets and the combined six-city dataset once:

```powershell
python scripts/run_pipeline.py --area all --stages 03 --force
python scripts/run_pipeline.py --area metro --stages 03 --force
```

Later runs validate and reuse those files:

```powershell
python scripts/run_pipeline.py --area all --stages 03
python scripts/run_pipeline.py --area metro --stages 03
```

### Stage 04: 400 m pedestrian-network reachability

Stage 04 snaps each prepared DB point to the shared OSM pedestrian graph and
retains one closest entrance for every unique park reachable within 400 m. It
also produces DB- and DA-level access summaries. Point-to-network snap distance
is retained for QA but is not added to the 400 m network threshold, matching the
proposal's access definition.

Build once, then omit `--force` to validate and reuse:

```powershell
python scripts/run_pipeline.py --area all --stages 04 --force
python scripts/run_pipeline.py --area metro --stages 04 --force
python scripts/run_pipeline.py --area all --stages 04
python scripts/run_pipeline.py --area metro --stages 04
```

The first rebuild creates an ignored undirected-graph cache in the new repo.
The cache is automatically invalidated when the configured source graph
changes.

### Stage 05: accessible park supply

Stage 05 maps documented municipal components to physical park entities,
unions their geometries, collapses the Stage 04 DB-component relationships to
DB-entity relationships, and creates one unique reachable-entity union per DA.
The primary result applies the 20 ha cap once to each unioned park entity; 10 ha
and uncapped results are retained for sensitivity analysis. A shared Google
Place ID does not create a physical entity merge.

Build once, then omit `--force` to validate and reuse:

```powershell
python scripts/run_pipeline.py --area all --stages 05 --force
python scripts/run_pipeline.py --area metro --stages 05 --force
python scripts/run_pipeline.py --area all --stages 05
python scripts/run_pipeline.py --area metro --stages 05
```

Area-specific data are written under the ignored
`data/interim/supply/<area>/` folder. Each folder contains the park-entity
crosswalk, enriched DB-entity pairs, deduplicated DA-entity union, DB and DA
supply tables, a mapped DA GeoPackage, and a DA-level comparison against the
ungrouped municipal-record calculation. A compact validation summary is
written to `outputs/<area>/tables/`.

The six-city Metro DA-park-entity union must equal the union of the six city results.
Its median threshold is nevertheless calculated across all DAs in the combined
study area; each city run uses that city's own median.

### Google rating preparation

Google entity matching is a shared manual-data preparation step, not an
automatic part of the analytical pipeline. First rescore the cached candidates
without making API requests:

```powershell
python scripts/prepare_google_ratings.py --area metro
```

The script compares normalized names, Google place types, and distance from the
Google marker to the actual park polygon. Ratings and review counts do not
contribute to the match score. This prevents popular or highly rated places
from being preferentially selected merely because the desired outcome exists.
Tracked manual accept, reject, and forced-PlaceID decisions take precedence.

API use is always explicit. Planning either command below makes no request:

```powershell
python scripts/prepare_google_ratings.py --area metro --api-scope new
python scripts/prepare_google_ratings.py --area metro --api-scope unresolved
```

For the independent final rebuild, retrieve all parks and select matches only
from candidates produced by this workflow:

```powershell
python scripts/prepare_google_ratings.py --area metro --candidate-source fresh --api-scope all --execute-api --max-api-requests 1650
```

Reviewed Place IDs that do not appear in their park's Text Search candidates are
refreshed directly and reproducibly with Place Details:

```powershell
python scripts/prepare_google_ratings.py --area metro --candidate-source fresh --refresh-missing-overrides --execute-api --max-api-requests 10
```

The summary reports both completed and incomplete fresh API searches. The final
rating dataset is ready only when `fresh_api_incomplete_parks` is zero. An
interrupted run can be resumed with the same command without repeating completed
parks. The legacy files remain available only for the generated before/after
comparison.

To execute a refresh, set `GOOGLE_MAPS_API_KEY` only in the local terminal, add
`--execute-api`, and supply a positive `--max-api-requests` safety cap. Results
are cached atomically after each park, so an interrupted run can resume without
repeating completed calls. Never place an API key in a tracked configuration or
command history.

### Stage 06: park experience

Stage 06 joins the validated shared Google table to Stage 04 reachability. It
counts each Google Place ID once per DB and once per DA, even when multiple park
records legitimately share it. Only populated DBs can add an entity to the DA
union. The primary score is the unweighted mean of eligible ratings; review-
weighted and DB-population-weighted values are retained as sensitivities.

Build once, then omit `--force` to validate and reuse:

```powershell
python scripts/run_pipeline.py --area all --stages 06 --force
python scripts/run_pipeline.py --area metro --stages 06 --force
python scripts/run_pipeline.py --area all --stages 06
python scripts/run_pipeline.py --area metro --stages 06
```

Area-specific files are written under the ignored
`data/interim/experience/<area>/` folder. Each folder contains auditable DB- and
DA-to-Place-ID tables, DB and DA experience tables, and a mapped DA GeoPackage.
The DA table also records physical-park rating coverage, population coverage,
digital salience, and optional sentiment placeholder fields. A compact
validation summary is written to `outputs/<area>/tables/`.

The six city DA results must reproduce the corresponding rows of the combined
six-city result exactly. No rating threshold is applied in Stage 06; the city-
specific or combined-study-area experience median is calculated later in Stage
07.

Vancouver sentiment remains disabled by default. To enable Keun's branch:

1. Save the sentiment CSV as
   `data/raw/sentiment/vancouver_park_sentiment.csv`.
2. Confirm it contains `PlaceID` and `AvgSentiment`, with sentiment values from
   -1 to 1. The file should already be restricted to parks meeting the chosen
   sentiment-review eligibility rule. If it contains a Boolean eligibility
   column instead, name that column in `eligibility_field`.
3. Change `experience.sentiment.enabled` to `true` in
   `config/cities/vancouver.yaml`.
4. Rebuild Vancouver with:

```powershell
python scripts/run_pipeline.py --area vancouver --stages 06 07 08 10 --force
```

`PlaceID` is the bridge between Keun's sentiment results and the current park
inventory; the two workflows do not need matching internal park IDs. A Place ID
is counted once per DB and DA, including when multiple park polygons refer to
the same Google entity. Sentiment is calculated as a separate analysis and is
never fused with Google ratings.

### Stage 07: supply-experience divergence

Stage 07 combines the validated Stage 05 supply class with the Stage 06 rating
score. High supply requires both at least 80% population coverage and capped
park area at or above the applicable analysis-area median. High experience is
a usable DA rating at or above the applicable analysis-area median. Equality is
classified as high, matching Keun's final Vancouver rule.

Build once, then omit `--force` to validate and reuse:

```powershell
python scripts/run_pipeline.py --area all --stages 07 --force
python scripts/run_pipeline.py --area metro --stages 07 --force
python scripts/run_pipeline.py --area all --stages 07
python scripts/run_pipeline.py --area metro --stages 07
```

Each city run uses that city's supply and experience medians. The combined run
uses one supply median and one experience median across all six cities. The
underlying DA measures remain identical, but some quadrants can legitimately
differ because the comparison group has changed. City maps therefore describe
within-city relative performance; the combined map and regional models describe
performance relative to the full six-city distribution.

Primary classes are HH, HL, LH, and LL. A populated DA without a usable rating
is `insufficient_experience`, never LL. A DA with no residents is retained as
`insufficient_population`. The output also includes review-weighted,
DB-population-weighted, 10 ha cap, uncapped-area, 50% coverage, and optional
sentiment sensitivity classifications.

Generated CSV and GeoPackage files are written under
`data/interim/divergence/<area>/`. Threshold and class-distribution summaries
are written to `outputs/<area>/tables/`. The data include `csd_id` and
`municipality` so the combined result can support municipality-adjusted plots
and models later.

### Stage 08: equity data

Stage 08 makes one cached extract from the 2021 Census Profile and Can-ALE for
the exact 2,546 DAs in the combined Stage 03 geography. Five Census fields use
Statistics Canada's published percentage column, median total household income
uses characteristic 243, and Can-ALE remains a continuous index. Subsequent city
runs reuse this compact extract rather than rescanning the 3.4 GB Profile file.

Build all six city datasets and the combined dataset with:

```powershell
python scripts/run_pipeline.py --area all --stages 08 --force
python scripts/run_pipeline.py --area metro --stages 08 --force
```

Later runs can omit `--force` to validate and reuse them. DA-level CSV and
GeoPackage files are saved under `data/interim/equity/<area>/`. Coverage and
class-profile tables are saved under `outputs/<area>/tables/`. The class-profile
table standardizes each indicator across classified DAs in that analysis area;
Can-ALE tertiles and median-income bands are defined using all DAs with the
applicable value before restricting association tests to classified DAs. Tests
and regression remain the responsibility of Stage 09. When Vancouver
sentiment is enabled, Stage 08 retains the normal rating profile and also writes
`vancouver_08_equity_profiles_sentiment.csv`, standardized over the DAs
classified by the sentiment divergence result.

### Stage 10: divergence and equity figures

Stage 10 creates four titleless figures per enabled experience measure: the
divergence map, standardized equity profile, two-panel supply-experience
relationship figure, and a 2x3 equity-strata stacked-bar appendix figure. The map reproduces
Keun's Python GeoPandas/Matplotlib design: a 13 by 10 inch canvas, white DA
borders, green park outlines, the configured teal-brown palette, a 2x2 count
matrix, missing-data note, and class legend. The equity profile uses the same
class palette and a fixed -0.8 to +0.8 z-score axis for comparability. Its
variable-label stars use Keun's chi-square equity-strata test, with Cramer's V
stored alongside the profile results. Sparse tables use a reproducible
4,999-permutation p-value instead of the asymptotic chi-square p-value. Both
figures are titleless; the Stage 10 summary supplies ready-to-use captions.
The relationship panels show DA-level population coverage and capped accessible
area against experience, with an unadjusted visual fit and Spearman annotation.
The stacked bars use exactly the same equity strata and significance tests as
the standardized profile.

Generate the six city maps and the combined-study-area map with:

```powershell
python scripts/run_pipeline.py --area all --stages 10 --force
python scripts/run_pipeline.py --area metro --stages 10 --force
```

### Stage 09: statistical analysis

Stage 09 produces a descriptive-statistics table, five Spearman relationships,
Global Moran's I tests, seven Keun-style equity-strata chi-square tests with
Cramer's V, VIF diagnostics, and both analysis-ready and formatted multinomial
logistic regression tables (LL reference, following the proposal). The regression uses visible
minority share, age 65+, LIM-AT, bachelor's-plus education, and Can-ALE, all
standardized within the analysis area. It is not fit for an area with fewer than
100 complete DAs or fewer than 20 complete DAs in any quadrant; that safeguard
is recorded in the model-fit table rather than silently forcing an unstable
model.

```powershell
python scripts/run_pipeline.py --area all --stages 09 --force
python scripts/run_pipeline.py --area metro --stages 09 --force
```

Later runs can omit `--force` to verify that both PNGs still match the current
Stage 07 and Stage 08 sources, park inventory, palette, and configured DPI:

```powershell
python scripts/run_pipeline.py --area all --stages 10
python scripts/run_pipeline.py --area metro --stages 10
```

Maps are saved as high-resolution PNG files at
`outputs/<area>/maps/<area>_da_divergence.png`; equity profiles are saved at
`outputs/<area>/figures/<area>_equity_profiles.png`. The relationship and
stacked-bar figures are saved in the same folder as
`<area>_supply_experience_relationships.png` and
`<area>_equity_strata_stacked.png`. The accompanying Stage 10
table stores source fingerprints, pixel dimensions, thresholds, palette, class
counts, and suggested manuscript captions. These figures are produced entirely
in Python; ArcGIS is not required. With Vancouver sentiment enabled, the same
script preserves those rating figures and additionally writes
`vancouver_da_divergence_sentiment.png` and
`vancouver_equity_profiles_sentiment.png`. The Stage 10 summary then contains
one row for each experience variant.

## 4. Manual quality assurance

Manual park eligibility and Google matching decisions are reproducible research
inputs tracked under `config/overrides/`.

Make permanent corrections in the applicable override CSV, not directly in a
generated GeoPackage:

- `park_eligibility.csv` - reviewed include/exclude decisions;
- `park_small_exceptions.csv` - proposal-aligned sub-0.1 ha exceptions;
- `park_entrances.csv` - future entrance additions, replacements, or removals;
- `park_entities.csv` - documented municipal components of one physical park;
- `google_matches.csv` - accepted or rejected automated matches;
- `google_place_ids.csv` - explicitly selected Google Place IDs; and
- `google_shared_entities.csv` - reviewed Google entities legitimately shared
  by multiple park-inventory polygons.

Stage 02 validates all 260 tracked park eligibility decisions and all 16
small-park exceptions. No decisions remain in the unresolved `review` state.
There are no existing manual entrance rows to recreate; the 142 fallback
entrances are generated by a documented rule rather than hand editing.

Entrance QA and Google-match QA will remain explicit review steps rather than
being silently folded into automated processing.

## 5. Outputs

The pipeline will create one folder per analysis area:

```text
outputs/<area>/
├── data/
├── figures/
├── maps/
├── tables/
└── logs/
```

Generated outputs are ignored by Git. Final manuscript figures can later be
copied to a separately tracked manuscript folder if needed.

## 6. Rerunning

Stages 02-10 use explicit `--force`
rebuilds and otherwise validate and reuse their existing artifacts. A rebuild
is written to temporary files and replaces the prior stage outputs only after
validation succeeds.
