# Methodology

This document records the definitions and analytical decisions used by the
pipeline. It will be expanded alongside the validated implementation.

## Reconciliation of the two workflows

Keun's Vancouver workflow is the conceptual reference for comparability. The
multi-city workflow supplies the rating-based extension and later technical
improvements. When implementations differ, the selected method must preserve
the proposal's definition, support all six cities, and pass a result comparison
where an earlier output exists.

Current reconciled decisions include:

- Statistics Canada's official DB representative coordinates replace raw
  geometric centroids; they retain central locations for regular DBs while
  applying land, containment, and multipart-geometry checks;
- the primary access rule remains Keun's 400 m pedestrian-network distance;
- all unique reachable parks are retained, as required for accessible park area
  and neighbourhood rating aggregation, while the nearest park is also
  summarized for coverage; and
- the pedestrian graph is treated as undirected for walking analysis, and snap
  distances are retained as QA rather than included in the access threshold.

The proposal's sensitivity analyses apply to park-area caps and coverage
thresholds. An 800 m model is therefore not part of the primary pipeline.

## Analysis unit

The primary neighbourhood unit is the 2021 Canadian Census dissemination area
(DA). Dissemination blocks (DBs) and their populations represent within-DA
population distribution during network-access calculations.

## Park inventory and entrances

The shared context inventory starts with the 2022 municipal park polygons for
the six study cities and six neighbouring municipalities used to reduce edge
effects. Records are repaired where necessary and dissolved by municipality and
park name. The default minimum area is 0.1 ha, matching the proposal. Smaller
parks are retained only when a tracked exception documents either a verified
Google presence with sufficient reviews or distinct recreational
infrastructure.

The dissolved municipal records remain the provenance and entrance units. For
supply, records confirmed to be components of one physical park are mapped to a
stable `park_entity_id` through `config/overrides/park_entities.csv`. Evidence
must establish a physical or administrative relationship, such as an embedded
amenity polygon, named reserve component, officially described section, or
cross-jurisdiction duplicate. Proximity or a shared Google Place ID alone is
not sufficient. The component geometries are unioned, so overlaps contribute
area once while the original records remain available for auditing.

Name-based rules provide the first eligibility classification, after which the
tracked override table resolves ambiguous facilities, natural areas, pathways,
greenways, and false keyword matches. Generated spatial files are never the
authoritative place for a manual decision. The current inventory has no
unresolved `review` records.

Entrance candidates are intersections between a park's 10 m boundary zone and
the pedestrian network, supplemented by network-edge endpoints that touch the
park. Candidates within 25 m are clustered and snapped to the nearest network
node. A park without a strict candidate receives its nearest edge as a fallback
only when that edge is within 100 m. Parks still lacking an entrance are kept
in a QA layer and excluded from reachability rather than being assigned a
geographically implausible connection.

## Park reachability

Each 2021 Census dissemination block (DB) is represented using Statistics
Canada's supplied Lambert representative-point coordinates (`DBRPLAMX` and
`DBRPLAMY`) and carries that DB's population. These official locations are
preferred to a raw geometric centroid or a generic point-on-surface because
they are constructed near the geographic centre with land, containment, and
multipart-polygon checks. Stage 04 snaps them to the shared pedestrian network
and records the snap distance for quality assurance.

Definitions and coordinate fields follow Statistics Canada's
[2021 representative-point definition](https://www12.statcan.gc.ca/census-recensement/2021/ref/dict/az/definition-eng.cfm?ID=geo040)
and [2021 boundary-file record layout](https://www150.statcan.gc.ca/n1/pub/92-160-g/2021002/tbl/tbl_4.13-eng.htm).

A DB has park access when its network distance to a validated park entrance is
400 m or less. DA coverage is the share of its population living in reachable
DBs. High coverage is defined as at least 80%.

The closest entrance is retained for every unique municipal park component
reachable from a DB. Stage 05 then collapses these component relationships to
physical park entities, retaining the closest reachable component and counting
the entity once.
Parks in the wider shared park/network context may serve DBs near municipal
boundaries; later analysis is restricted by the DBs belonging to the selected
city or combined six-city study area.

## Accessible park supply

For each DA, all unique physical park entities reachable from its populated DBs
are identified. An entity is reachable when at least one of its documented
components is reachable. Its area is the geometric union of all components,
and that union area is capped once at 20 ha before summation. Supply quantity is
reported as capped reachable hectares per 1,000 DA residents.

A park entity is counted once per DA even when several DBs or several component
records can reach it. Zero-population DBs remain in the DB-level QA table but
cannot add a park to the resident-based DA union. The denominator is the DA's
total resident population; a populated DA with no reachable park has zero
supply, while a zero-population DA is marked as having insufficient population.

Stage 05 also reproduces the ungrouped municipal-record calculation and stores
a DA-level comparison. This makes changes caused by entity union and one-cap-
per-entity treatment directly auditable.

A DA has high overall supply only when it has both:

- population coverage of at least 80%; and
- accessible park area at or above the applicable analysis-area median.

The resulting supply typology is stored separately from the later
supply-experience divergence: HH means broad coverage/high area, HL broad
coverage/low area, LH limited coverage/high area, and LL limited coverage/low
area. `high_supply` is true only for the supply HH group.

Each city uses its own citywide median. The combined six-city result uses a
single median calculated across all populated DAs in the combined study area.

The primary 20 ha cap is accompanied by the proposal's 10 ha and uncapped
sensitivity results. A 50% coverage threshold is stored as a separate
sensitivity result rather than changing the primary 80% definition.

## Park experience

Google star ratings are the primary experience measure. A park is eligible when
it has a validated match, a non-missing rating, and at least 10 Google reviews.

Google matching uses a transparent hybrid entity-resolution procedure. The
reproducible rebuild searches every final park and scores the newly retrieved
Text Search candidates using normalized park-name agreement, Google's full and
primary place types, and distance from the Google marker to the full park
polygon. The legacy candidate file is retained only for before/after comparison
and is not needed to select the final fresh matches. Ratings and review counts
are excluded from the matching score to keep entity selection independent of
the outcome. Clear cases are accepted by documented rules; ambiguous cases and
duplicate Place IDs are retained for manual QA through tracked override tables.
Machine learning is not used because the candidate set is modest, labelled
training matches are limited, and the rule-based evidence remains directly
auditable.

When several municipal polygons legitimately represent one Google entity, the
shared Place ID must be approved in `google_shared_entities.csv`. Unreviewed
shared entities are ineligible until resolved. An approved Place ID is still
counted only once within each DA, preventing duplicated review evidence.
Google sharing and physical supply grouping are independent decisions: one
never causes the other automatically.

Google context types are not accepted automatically. An outdoor recreational
facility can be retained manually when it is the named municipal inventory
entity and its marker lies on the park polygon. Ratings for an indoor arena,
community centre, or stadium are not substituted for outdoor park experience.

DA experience is the unweighted mean rating of its unique reachable eligible
Google entities. A Place ID is counted once per DB and once per DA even when
multiple municipal park polygons or DBs refer to it. As in the supply union,
only DBs with residents can add an entity to the DA score. A missing score is
retained when no eligible entity is reachable; it is never converted to zero.

Review-count weighting is a sensitivity analysis at the DA entity level. The
population-weighted sensitivity first calculates the unweighted mean for each
DB and then weights those DB means by resident population. The primary result
is not weighted by either review volume or population.

Rating coverage is reported against reachable physical park entities, but it
does not change the rating aggregation: physical park identity and Google
visitor-experience identity remain separate. Digital salience is calculated
from the review totals of all validated reachable Google entities, including
those below the 10-review satisfaction threshold, per 1,000 DA residents. It is
reported separately and is not used to classify experience.

For Vancouver, an optional sentiment file keyed by Google `PlaceID` can
generate a parallel analysis. `PlaceID` is preferred to either workflow's
internal park ID because it provides a stable bridge and ensures that shared
Google review evidence is counted once when multiple inventory polygons refer
to one entity. Duplicate source rows for a Place ID must agree on the sentiment
score. Source Place IDs absent from the current validated matching table are
not used. Rating and sentiment scores are not combined into one index. Until a
sentiment file is enabled, its fields remain explicit empty placeholders and
the rating workflow is fully runnable.

## Supply-experience divergence

Experience is high when DA experience is at or above the applicable
analysis-area median. The two binary dimensions produce:

- HH: high supply, high experience
- HL: high supply, low experience
- LH: low supply, high experience
- LL: low supply, low experience
- Insufficient experience: no usable rating score
- Insufficient population: no DA residents to represent

Missing experience is never classified as low experience.

Each city uses its own citywide supply and experience medians for its city
classification. The combined six-city analysis uses one pair of medians across
all six municipalities. Consequently, the same DA can have a different class
in a city map and the combined map without any change to its underlying supply
or rating. The city class answers a within-city question; the combined class is
used for regional comparisons, equity analysis, and regression.

Sensitivity classifications replace one primary choice at a time: review-
weighted experience, DB-population-weighted experience, a 10 ha park-area cap,
uncapped park area, or a 50% coverage threshold. Each alternative experience
measure uses its own analysis-area median. Optional Vancouver sentiment is also
classified separately when enabled.

For every median-based experience classification, a value equal to the median
within an absolute tolerance of `1e-12` is treated as a tie and assigned to the
high (at-or-above-median) group. This prevents equivalent decimal ratings such
as `4.3` and `4.300000000000001` from receiving different classes solely because
of floating-point representation.

## Equity analysis

The equity dataset uses median household income and five published DA
percentages from the 2021 Census Profile rather than recalculating percentages
with potentially different denominators:

- characteristic 243: median total household income in 2020 dollars;
- characteristic 2008: bachelor's degree or higher;
- characteristic 24: age 65 and over;
- characteristic 345: prevalence of LIM-AT;
- characteristic 1529: immigrants; and
- characteristic 1684: visible-minority population.

The seventh indicator is the continuous `ALE_index` from the 2021 Can-ALE
dataset. Stage 08 extracts the six-city DAs once, joins the variables to the
validated Stage 07 classes, and preserves missing values. A DA is not discarded
from every indicator merely because one equity value is missing.

For descriptive equity profiles, only DAs with a primary HH, LH, HL, or LL
class are included. Each indicator is standardized across those classified DAs
within the applicable analysis area using the sample standard deviation. The
plot reports the mean z-score in each divergence class. City plots therefore
describe within-city equity differences, while the combined six-city plot uses
one regional standardization and the combined Stage 07 classes. Variables are
ordered by the mean difference between higher-experience (HH/LH) and
lower-experience (HL/LL) DAs. The asterisks beside profile labels come from
Keun's chi-square association test between each equity stratum and the four
divergence quadrants; Cramer's V is retained in the profile table. Keun's fixed
cut points are retained for the five Census percentages. Can-ALE tertiles are
calculated from all DAs with Can-ALE data in the applicable analysis area before
the data are restricted to classified DAs, matching the order of operations in
Keun's workflow. Median-income strata similarly use 60% and 140% of the median
calculated across all DAs with household-income data in the analysis area.

Pearson chi-square p-values are used when every expected cell count is at least
one and at least 80% are five or greater. When that rule is not met, the same
Pearson statistic and Cramer's V are retained but the p-value is estimated with
4,999 deterministic label permutations. This prevents sparse city-level tables
from receiving misleading asymptotic p-values while keeping runs reproducible.

When Vancouver sentiment is enabled, Stage 08 repeats this standardization for
the sentiment-based HH, LH, HL, and LL classes and stores it as a separate
profile. It does not reuse rating-based z-scores because the set of DAs with
usable sentiment can differ from the set with usable ratings.

## Statistical analysis

The statistical analysis includes:

- DA-level descriptive statistics for supply, experience, digital salience,
  household income, and the six plotted equity indicators;
- Spearman relationships between both supply measures and experience, both
  supply measures and digital salience, and experience and digital salience;
- Global Moran's I for park-access coverage, ratings, and membership in each
  divergence quadrant;
- chi-square tests and Cramer's V for all seven equity indicators and divergence
  class; and
- multinomial logistic regression of divergence class.

Global Moran's I uses first-order Queen contiguity between DA polygons and
row-standardized weights. DAs without a neighbour in the usable subset are
reported as islands and receive no spatial lag. Significance uses 999
deterministically seeded random permutations and a two-sided comparison around
the randomization expectation. Quadrants are tested as four separate binary
membership indicators, avoiding an arbitrary numeric ordering of HH, LH, HL,
and LL.

The combined six-city regression will be the primary regional model. City-level
models will run only when sample and class counts meet documented stability
rules: at least 100 complete DAs and at least 20 complete DAs in every
divergence quadrant. Predictors are visible-minority share, age 65+, LIM-AT,
bachelor's-plus education, and Can-ALE, standardized within the analysis area;
immigrant share is retained for descriptive/chi-square results but excluded from
the model to follow Keun's specified predictor set. Median household income is
also retained for descriptive/chi-square analysis but excluded from the model,
matching the five-predictor specification reported in the proposal. LL (low
supply, low experience) is the regression reference category, as specified in
the proposal.

## Plot style

The project uses Keun's teal-brown divergence palette, defined once in
`config/settings.yaml`. Insufficient experience is displayed in grey and the
single zero-population DA in light grey. Divergence maps reproduce Keun's
GeoPandas/Matplotlib format with white DA boundaries, green park outlines, a
quadrant-count inset, and a class legend. Publication maps are titleless; the
applicable supply and rating thresholds are recorded in a generated manuscript
caption. Figures are rendered at the configured 300 DPI.
The equity profile uses the same class palette and one fixed z-score axis across
all cities and the combined area. It is also titleless; its generated caption
records the standardization scope, sources, classified-DA count, and
chi-square star convention.
The two-panel relationship figure and 2x3 equity-strata stacked-bar figure are
also generated in Stage 10. Relationship panels retain individual DAs, annotate
Spearman correlations, and use an ordinary fitted line only as a visual aid.
Stacked bars show the within-stratum percentage of classified DAs in each
quadrant and reuse the profile figure's palette, strata, and chi-square stars.
