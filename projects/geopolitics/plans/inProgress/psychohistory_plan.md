# Psychohistory plan: learning how the world normally moves, and what surprises it

A new project, `projects/geopolitics/`. It's inspired by Asimov's *Foundation*. Hari Seldon couldn't predict any
one person, but he could predict the statistics of very large populations. Here the units are countries, not
people, and the aim is modest. The plan is to learn the ordinary year-to-year dynamics of the world's economic,
political and military state, then look at where reality departs from them. Do some departures come before coups,
wars or changes of regime?

The owner, 2026-11-03: this is for fun and for generalised patterns that might mean something, not for a
leaderboard score. So the headline outputs are:
- a world model we can run forward and look at;
- a map of countries;
- any lead-lag pattern that survives honest checks.

Forecast skill is still measured honestly, against strong baselines (section 1). Otherwise "patterns" are just
noise.

Read the "q gotchas" in [improvemet_plan.md](../../../../plans/completed/improvemet_plan.md) first. Also read the
markets project's [fx_trends_plan.md](../../../markets/plans/completed/fx_trends_plan.md). It is the closest past
work: a panel of slow-moving series, where the persistence baseline won.

**How to use this file:** the same as the other plans.
- Tick an item only when its check passes and `q tests/run.q` passes.
- Add a dated line to the Progress log.
- Commit each finished stage to main.
- Don't push without asking.
- Tests stay offline: anything that needs downloaded data skips itself when the data is missing.

**Current status (2026-12-13):** in progress. **P0 to P3 are done**: sources fetched and hashed, the country
crosswalk built, and the country-year panel built with its state vector, neighbour and partner features, events and
hindsight check. **P2 is done**: the baselines and a PITF replica, in the README. **P3 is done**: the world model, with what it uses. P4, surprises, is next. Since 2026-12-13 only sources a program can reach are core;
the GSDB and Laeven & Valencia are optional (P-D9). The owner answered P-Q1 to P-Q5 (section 4): every listed event
type, BACI and IMF trade combined, SIPRI used (the repository stays non-commercial), and P0–P7 in scope.

---

## 1. What has been done before, and what's left that's fun

Forecasting political instability is an established field:
- **Political Instability Task Force (Goldstone et al. 2010).** Four variables predicted instability onsets two
  years ahead with about 80% accuracy:
  - regime type;
  - infant mortality;
  - conflict in neighbouring countries;
  - state-led discrimination.

  The main lesson is that a handful of slow variables carries most of what's predictable.
- **ViEWS (Uppsala, PRIO).** Monthly conflict forecasts for every country, and for grid cells in Africa and the
  Middle East. It's the state of the art for conflict-fatality prediction and publishes its scores.
- **ICEWS (DARPA, later the US government).** Event-data forecasting of crises.
- **Coups.** A literature of its own, built on the Powell & Thyne data.
- **Cliodynamics (Turchin).** Long secular cycles of state strength and instability. The Seshat databank supports
  it.
- **World models.** World3 (*The Limits to Growth*, 1972) is the classic. It simulates the whole world as a
  handful of aggregate stocks, not as countries that interact.

So "predict coups" on its own is not new, and we will not beat ViEWS. What's less explored, and more in Seldon's
spirit, is the combination in this plan:
- **A learned world model.** One network steps every country's state forward a year together, with each country
  affected by its neighbours and trading partners.
- **Run it forward** for decades, and compare the distribution of simulated worlds with what actually happened.
- **Surprises as signals.** Study the residuals, meaning what the world model didn't expect, as possible
  precursors of events. Check the method by planting known patterns and recovering them, as with GW injections.
- **A political map** from UN votes, joined to all of the above.

**Things to be careful about.** They decide whether anything found means anything.
1. **Persistence.** Most of these variables are almost the same as last year. Every model must beat "no change"
   and a linear model on the same inputs. Otherwise the network has only learned persistence, as in FX.
2. **Rare events.** There have been nearly 500 coup attempts since 1950, and a few hundred conflict onsets since
   1946.
   - Most country-years have neither.
   - So test only on held-out later decades, never on a random split.
   - Report calibrated probabilities, not just accuracy. "Never" is about 97% accurate.
3. **Hindsight in the data.** Some sources are written or revised after the fact.
   - V-Dem's experts code past years knowing what came next.
   - GDP is revised for years.
   - A year's data is mostly published in the middle of the next year.
   - Decision P-D3 handles this, and P1.4 has a test for it.
4. **The world changes.** The Cold War, its end, and the post-2008 period may behave differently. Errors are
   reported per decade, and a pattern that holds in only one era is reported as such.
5. **Many tries.** Many variables, lags and event types mean that something will look significant by chance.
   Every scan counts its trials and uses permutation tests (P4).
6. **Reflexivity.** Governments react to the same signals we measure, so a pattern can vanish because it was
   noticed. That's the *Foundation* problem, and there's nothing to do about it except note it.

This is a toy, and descriptive. It uses only country-level aggregates and no data on individuals. Nothing from
it should inform real decisions.

**What a good outcome looks like** (any one is enough):
- a world model that clearly beats persistence on some variables, and a forward simulation whose spread of
  outcomes contains what happened;
- a surprise pattern before an event type that survives the permutation test and the planted-pattern check, and
  holds in more than one decade;
- a UN-vote map whose axes match published ideal points, with movement on it that comes before alignment
  changes.

A clear, well-measured null result is a valid outcome, as in FX.

## 2. Data

| Source | What | Years | Notes |
|---|---|---|---|
| World Bank WDI (API) | GDP and its growth, inflation, trade share, debt, population, urbanisation, infant mortality, military spending share | 1960– | CC BY 4.0; CSV through the API. Past releases are kept in the "WDI Database Archives", which lets us use the numbers as first published (P-D3). |
| SIPRI Military Expenditure | military spending, real and as a share of GDP | 1949– | xlsx, free for non-commercial use |
| SIPRI Arms Transfers | trend-indicator values between pairs of countries | 1950– | for the trade and influence links |
| V-Dem | democracy indices; Regimes of the World category | 1789– | CC BY-SA; about 4,000 columns, of which we keep a few dozen. Coded with hindsight (point 3 in section 1). |
| UCDP/PRIO Armed Conflict | conflict-years, intensity, onsets | 1946– | CC BY 4.0 |
| Powell & Thyne | coup attempts, successful and failed | 1950– | plain-text file |
| Correlates of War | direct contiguity (neighbours); national material capabilities | 1816–2016 | the neighbour links in P3 |
| CEPII BACI or IMF trade | trade between pairs of countries | 1995– (BACI); 1948– (IMF) | the trading-partner links in P3; P-Q3 chooses |
| Voeten et al., UNGA votes | each country's vote on each recorded resolution, with published ideal points | 1946– | Harvard Dataverse. Several thousand roll calls; P6. |
| Global Sanctions Data Base | sanctions cases and their type | 1950– | free on request; an event type for P2 and P6 |
| Laeven & Valencia | banking, currency and sovereign-debt crises | 1970– | an economic event type |
| *Later:* GDELT, ICEWS/POLECAT | coded news events: who did what to whom, and when | 1979– (GDELT) | P8 only |

**Access tiers (P-D9, the owner, 2026-12-13).** The aim is a system that runs and reports on its own, so every
source is tagged by how a program can get it:

| Tier | Meaning | Sources (2026-12-13) |
|---|---|---|
| **A, API** | a documented web API, queried by a script | World Bank WDI and its archives, IMF IMTS, Our World in Data (V-Dem series), SIPRI arms (the site's backend), Voeten ideal points (Dataverse API) |
| **B, scripted file** | a file at a public address, no login or form, re-checked by its hash | UCDP/PRIO, Correlates of War, Gleditsch & Ward, ATOP, BACI, UN Digital Library votes, SIPRI milex, Powell & Thyne |
| **C, manual** | needs a person: a form, an email, a PDF typed in, or a source that has stopped updating | Global Sanctions Data Base (request form); Laeven & Valencia (the file stops at 2017, and the 2026 update is a PDF); the full V-Dem file (email form) |

Tiers A and B are the **core**: everything the project needs must come from them. Tier C sources are **optional
objects**: used when they're on disk, never required. Tier B counts as core because no person is involved, but many
of its addresses name a version (`ucdp-prio-acd-261`, `pt_20260829`, `V202601`), so running unattended needs a step
that finds the latest version (P9.1). If a source moves to a better tier (a tier-B source gains an API, or the GSDB
publishes openly), the table is updated.

**The country list is the hard part.** Countries split, merge and are renamed, for example the USSR, Yugoslavia,
Czechoslovakia, the two Germanys, Sudan and South Sudan, and Yemen. The sources use different code systems:
Correlates of War, Gleditsch & Ward, and ISO3.

The master list is Gleditsch & Ward's state list, which says when each state exists. Every other source joins to
it through one hand-checked crosswalk file committed to the repo. Successor states start their own series. We
never splice a predecessor's history onto a successor's.

## 3. Decisions

| # | Decision | Why |
|---|---|---|
| P-D1 | **Countries by year** as the main table: one row per country per year, about 190 countries and 1960–2024, so roughly 11,000 rows. | Most sources are annual. It's small, fast in q, and enough for an MLP with a few dozen inputs. |
| P-D2 | **Two models, not one.** A *state model* predicts next year's continuous state vector (mse, linear outputs). An *event model* predicts next year's event probabilities, one sigmoid output per event type (bce). | The library trains one loss per model. The state model drives the forward simulation, and the event model turns states into risks. |
| P-D3 | **Only what was known at the time.** The target is year t+1. The features use data through year t, and the strict variant uses data through t−1. Where first releases exist (WDI archives), the test decades are also scored with first-release numbers. | Hindsight leakage is this field's look-ahead bias. The strict variant measures how much the publication lag costs. |
| P-D4 | **Splits by time, with rolling origins:** train to 1989 and test 1990–99; train to 1999 and test 2000–09; train to 2009 and test 2010–latest. Validation is the last 5 years of each training period. | Rare events and a changing world (section 1, points 2 and 4). |
| P-D5 | **Baselines come first and are always reported:** no change; each country's own mean; a pooled AR(1); a linear or logistic model on the same inputs; for events, "had one in the last 10 years", and a PITF-style four-variable logistic model. | The network has to beat all of them before anything is called a pattern. |
| P-D6 | **Missing values:** each input with gaps gets a 0/1 "present" flag next to it, and the value itself is filled with the country's last known value, or the year's world median if there is none. Missing *targets* are left out of that variable's score. If the state model needs masked targets in training, that's a library change, filed in the root `plans/`. | Gaps aren't random: weak states report less. The flag lets the model use that. |
| P-D7 | **Event scores:** Brier score, log loss, calibration curves, and "top-k": of the 10 highest-risk countries each year, how many had the event. | Accuracy is meaningless at a 3% base rate. Top-k is the readable one. |
| P-D8 | **Layout** as the other projects: `projects/geopolitics/src/geo.q` (namespace `.qs.geo`, home `.qs.geo.home`), `experiments/`, `scripts/fetch_geo.sh`, `tests/`, and git-ignored `data/`, `results/`, `models/`. | Same conventions as GW and markets; `tests/run.q` picks it up unchanged. |
| P-D9 | **Core and optional sources** (owner, 2026-12-13). Only tier A and B sources (section 2) are core. Tier C sources are optional objects: each has a "present" check, and every stage runs, trains and is scored without them. When one is present it adds its event type or features, and results are reported both with and without it. Two of the six event types are optional: sanctions (GSDB) and economic crises (Laeven & Valencia). | The project should be able to run and report unattended, refreshed from services a program can reach. A source that needs a person can't be part of that loop. |

## 4. Questions for the owner (answered 2026-11-08)

1. **P-Q1, which events. Answered: everything listed, from the first build.** The events are:
   - coup attempts (Powell & Thyne);
   - conflict onset (UCDP, 25 or more battle deaths);
   - changes of regime type (V-Dem Regimes of the World);
   - sanctions imposed (GSDB);
   - economic crises (Laeven & Valencia);
   - sharp rises in military spending.

   With six event types the P4 scans run more trials, so the trials count and permutation tests matter more.
2. **P-Q2, helper Python for file conversion. Taken as recommended:** SIPRI's xlsx files are converted with
   `openpyxl` in the existing `.venv`, as `h5py` is for GW. The project itself stays pure q.
3. **P-Q3, trade data. Answered: a combination of CEPII BACI and IMF.**
   - BACI is used from 1995, where it exists, because it is cleaner (its flows are reconciled between reporter
     and partner).
   - IMF (Direction of Trade, now IMTS) covers 1948–1994, and any pair or year BACI lacks.
   - The two overlap from 1995, so P1.3 measures how well their partner weights agree there. The join year is
     checked for a jump with a test.
4. **P-Q4, licences. Answered: the repository stays non-commercial, so SIPRI is used.** The data stays git-ignored
   and is fetched by a script, as now.
5. **P-Q5, how far to go. Answered: P0–P7, including the dashboard's World tab.** P8, event data, is still
   optional and would get its own plan.
6. **P-Q6, sources and automation. Answered by the owner (2026-12-13):** the project should become a feature that
   runs by itself and reports somewhere, so it is trained on services a program can reach. Any dataset that can't
   be reached that way is kept as an optional object (P-D9). Statista was considered and not used: its API and MCP
   server are a paid, credit-billed product, and its country series mostly republish the World Bank, IMF and SIPRI
   data already fetched here from the source. MCP servers (World Bank Data360, UN System Data Commons, Google Data
   Commons) belong in the reporting layer (P9.3), where an agent reads the results. The q pipeline calls the plain
   web APIs underneath them.

## 5. Stages

### P0 — Sources and the country list

- [x] **P0.1 Check every source:** URL, licence, update date, file format, and whether it can be downloaded by
  script or needs a form. Record it in the project README's data section.
  *Accept:* the table in section 2 confirmed or corrected, with a download method for each source.
  *Done 2026-11-08:* the README's data table has every source, with its version, method and licence. Corrections
  are listed there: UN votes now come from the UN Digital Library, V-Dem through Our World in Data, Powell & Thyne from
  Powell's site, IMF trade from the IMTS API, and Laeven & Valencia stop at 2017. The GSDB and the full V-Dem file
  need a form.
- [x] **P0.2 Crosswalk.** Build `projects/geopolitics/src/countries.csv`, committed to the repo, mapping Gleditsch
  & Ward codes and their dates to Correlates of War, ISO3 and each source's own names.
  *Accept:* every country-year in every source either joins or is listed in an "unmatched" report that someone
  has read. Tests cover the USSR→Russia, Yugoslavia→Serbia and Sudan/South Sudan cases.
  *Done 2026-11-08:* the crosswalk is two committed files.
  - `src/states.csv` holds the 204 G&W states alive since 1946.
  - `src/codes.csv` holds 1,187 rows across four code kinds: cow, gw, iso3 and name.

  `scripts/build_crosswalk.q` builds both. Every decision made by hand is in it, or in `crosswalk_ignored.q` and
  `crosswalk_names.q`, with its reason. `experiments/geo_crosswalk.q` runs all 17 sources through the crosswalk
  (`results/crosswalk_report.txt`):
  - No source has an unknown code.
  - The "notstate" rows were read. They are colonies before independence (WDI, OWID and IMF from 1946 or 1960, and
    UCDP's colonial wars), rows for dissolved states after they ended (SIPRI, IMF partners), 2026 rows past the
    panel, and a few first or last years that CoW and ATOP date differently from G&W.
  - A state owns a year if it exists on 31 December. So 2005 is Yugoslavia's last year and 2006 Serbia's first, and
    1989 is the GDR's last year.
  - Following G&W, the USSR continues as Russia (365), Yugoslavia as Serbia and Montenegro until 2006, the Federal
    Republic as Germany, and the Yemen Arab Republic as Yemen. Successor states start their own series.
  - `tests/test_geo.q` covers USSR→Russia, Yugoslavia→Serbia, Sudan/South Sudan, Germany and Yemen, and the
    microstates that CoW numbers differently. It also checks that no code names two states in one year, and has
    reader tests on fixtures.
- [x] **P0.3 `scripts/fetch_geo.sh`.** It downloads what it can into `data/raw/`, prints instructions for anything
  behind a form, and checks file hashes. It supports `--dry-run`, like `fetch_gw.sh`.
  *Done 2026-11-08:* 15 sources, about 3 GB, mostly BACI. Downloads resume, and xlsx files are converted with
  `scripts/xlsx_csv.py`. The GSDB prints how to request it. File hashes are compared with the committed
  `scripts/geo_sources.sha256` (`--record` rewrites it).

### P1 — The panel

- [x] **P1.1 Loaders in `src/geo.q`**, one per source, each returning a table keyed by country and year with the
  country code from the crosswalk. Tests use small fixture files in `tests/fixtures/`.
  Each tier-C loader (P-D9) returns an empty table when its files are missing, and `.qs.geo.optional[]` lists which
  optional sources are present. *Accept also:* the whole panel builds with every tier-C file absent.
  *Done 2026-12-13:* `.qs.geo.load.<source>` for WDI, OWID (V-Dem), SIPRI milex, CoW capabilities, UCDP, coups,
  crises and sanctions (tier C), land contiguity, and trade; `.qs.geo.sources[]` loads them all and
  `.qs.geo.build[src]` makes the panel from them without reading disk. Tier-C loaders return empty tables, an empty
  source adds no columns, and `.qs.geo.optional[]` reports what's present; the test `geo_panel_build` builds with
  both optional sources absent.
- [x] **P1.2 State vector.** Choose about 20 continuous variables, each with a transform (log, growth rate or
  share) and a robust scaling fitted on the training years only. Proposed:
  - real GDP per head and its growth;
  - inflation (signed log);
  - trade share;
  - debt;
  - military spending share, and its growth;
  - population growth;
  - urban share;
  - infant mortality;
  - V-Dem electoral and liberal democracy indices;
  - years since the last regime change;
  - battle deaths (log);
  - material capability share.

  Record the list and the reason for each choice in the README.
  *Done 2026-12-13:* 22 variables in `.qs.geo.stateSpec`, each with its transform and reason (the README has the
  table). Added beyond the proposal: external debt, life expectancy, population, military personnel and coup attempts
  in the last 5 years. Battle deaths became conflict intensity (0, 1, 2), since UCDP's battle-deaths file starts in
  1989 and its site was down. Missing values follow P-D6 with `pv_` flags. `.qs.geo.scaler` fits median and IQR on
  training years only (test `geo_scaler`).
- [x] **P1.3 Neighbour and partner features.** For each state variable, add the average over land neighbours and
  the trade-weighted average over trading partners, plus counts of neighbours in conflict and of recent coups in
  the region.
  - This is where contagion can enter.
  - Partner weights come from year t trade, never t+1.
  *Done 2026-12-13:* `nb_` (land neighbours; CoW's 2016 borders for later years), `tp_` (trade-weighted, year t),
  `nbN`, `nbConflict`, `regionCoups` (last 3 years, excluding the state), `tpN`, `tpIMF`. BACI was reduced to pairs by
  `scripts/baci_dyads.q` (3 minutes); BACI and IMF partner weights agree (median correlation 0.98).
- [x] **P1.4 The hindsight test.** Build the panel, then plant a large spike in one country's year t+1 data and
  rebuild. Every feature at year t or earlier must be unchanged, for every country.
  *Accept:* the test passes, and also fails when a deliberate one-year leak is added to a copy of a loader.
  *Done 2026-12-13:* `.qs.geo.hindsight` passes on real data for six states and years (each spike changed 60–67
  columns at t+1) and catches a WDI loader shifted one year early; the offline test also catches a leak inside the
  build.
- [x] **P1.5 Event table.** For each event type from P-Q1, a 0/1 flag per country-year, with the onset rules
  written down (for example, a conflict "onset" after two or more inactive years).
  *Accept:* counts per decade printed and checked against the counts the sources publish.
  The core event types are coups, conflict onset, changes of regime type and sharp rises in military spending.
  Sanctions and economic crises are optional (P-D9): their columns exist only when their sources are present.
  Economic crises stop at 2017 until someone enters the 2018–2025 crises from the 2026 PDF.

  *Done 2026-12-13:* coups 429, onsets 528, regime changes 665, military-spending jumps (+30% real) 576, crises 430
  (1970–2017), country-years 1946–2025. Coups match Powell & Thyne. Onsets are close to UCDP's episode starts per
  decade, and fewer in the 1990s and 2010s because UCDP starts an episode after one quiet year and our rule needs two
  (checked against episodes in the ACD itself; UCDP's separate onset dataset wasn't reachable, its site was down).

### P2 — Baselines and the evaluation harness

- [x] **P2.1 `experiments/geo_baselines.q`.** All P-D5 baselines on all three rolling splits. State variables are
  scored per variable as MSE relative to "no change". Events are scored as in P-D7.
  *Accept:* one table per split in the README. This is the bar for everything after.
  *Done 2026-12-13:* tables in the README, calibration in `results/baselines_calibration.csv`. The linear model
  beats no change on 16, 19 and 19 of 22 variables, strongly only on trends (population, urbanisation) and on
  mean-reverting changes (growth, military spending). For events, a country's own shrunk rate is as good as the
  all-inputs logistic model: coups AUC 0.76–0.79, onsets 0.70–0.83. Crises in 2000–09 are no better than chance.
- [x] **P2.2 A PITF replica.** The four-variable logistic model on our own definitions, as a sanity check that our
  data behaves as the literature says.
  *Accept:* top-k and Brier scores in the same range as published, with the differences explained.
  *Done 2026-12-13:* onset AUC 0.74–0.80, regime change 0.53–0.69, one year ahead over the full panel. Published
  figures are case-control accuracy (about 80%), so the comparison is through AUC. The README explains the gaps:
  no factionalism or discrimination measure, a wider regime-change event, and a lower onset threshold.

### P3 — The world model

- [x] **P3.1 State model.** An MLP taking the last 3 years of own state, the neighbour and partner features, and
  the "present" flags. It outputs the next year's change in the state vector, so persistence is the zero output.
  Train with the library's grid search over width, depth, dropout and L2, using the validation years.
  *Accept:* per-variable skill against "no change" and against the linear model, on each test decade. We report
  which variables the network beats the linear model on, and which it doesn't.
  *Done 2026-12-13:* two versions, a network alone and a hybrid (the linear model plus a network on its errors),
  each refit on all training years. They beat the linear model on 11/10/14 (network) and 12/11/15 (hybrid) of 22
  variables by decade, by small margins. Infant mortality is the clearest gain. AR(1) still wins on inflation,
  trade and changes in military spending.
- [x] **P3.2 Event model.** Inputs are the state, the neighbour features, and the state model's predicted change.
  Outputs are one sigmoid per event type.
  *Accept:* P-D7 scores against the P2 baselines, with calibration plots in `results/`.
  *Done 2026-12-13:* in 2000–09 and 2010–25 it beats every baseline's AUC on coups, onsets, regime change and
  military-spending jumps (by 0.01–0.04). It is better calibrated than own rates on coups, and too cautious at the
  top on onsets. Crises are better predicted by a country's own rate after the 1990s. Plots:
  `results/world_calibration_<split>.svg`.
- [x] **P3.3 What it uses.** For each input group, shuffle it on the test years and see how much the score drops,
  for both models. Check whether neighbours and partners matter beyond a country's own history.
  *Accept:* a ranked table. This is the first readable "pattern" result.
  *Done 2026-12-13:* own state and recent changes carry almost everything. Neighbours add a little in every
  decade (0.016 AUC), trade partners nothing measurable (0.001), and the state model's predictions 0.011 AUC.
  Geography beats trade.

### P4 — Surprises

- [ ] **P4.1 Residuals.** For each country-year in the test decades, take the state model's error per variable,
  scaled by its typical size, giving a z-score per variable.
  *Accept:* the residual table in `results/`. Its distributions are checked for heavy tails, and the extremes are
  listed by name. They should read like a list of known crises, which is itself a sanity check.
- [ ] **P4.2 Event studies.** For each event type, average each variable's surprise over the 5 years before the
  event, compared with matched country-years without one (same region, decade and regime type).
  - Significance comes from a permutation test that circularly shifts each country's event years 1,000 times.
  - Count the trials: variables × lags × event types.

  *Accept:* a table of the surprises that survive the trials count, with their sizes, in each decade separately.
- [ ] **P4.3 Planted patterns (the injection test).** In a copy of the real panel:
  - Plant a synthetic precursor, for example raise the coup probability after a 2-year inflation surprise, at a
    few strengths.
  - Run P4.2 unchanged on each copy.

  *Accept:* a recovery curve: the planted strength the method detects half the time. With nothing planted, it
  "finds" things at the rate the trials count predicts. This shows what size of real pattern P4.2 could have
  seen.
- [ ] **P4.4 Do surprises help?** Add the last 1–3 years of residuals to the event model's inputs, retrain on the
  same splits, and compare with P3.2.
  *Accept:* the change in out-of-sample Brier score and top-k, with uncertainty from training over several seeds.
  This is the honest test of whether surprises carry information.

### P5 — Running the world forward

- [ ] **P5.1 The simulator.** Start every country at its real 1990 state.
  - Step all countries together each year, so neighbour and partner features come from simulated states.
  - Add noise by resampling the model's own training residuals.
  - Run 100 worlds to the latest year.
  - Use the state model trained to 1989 only.
- [ ] **P5.2 Compare with history.**
  - For each world-level series, check where the real path falls within the simulated spread: share of democracies,
    countries in conflict, median growth, military spending share.
  - Also take the rank correlation between simulated and real final states, by country.
  - Feed the simulated states to the event model to get simulated coup and conflict rates by decade.

  *Accept:* a figure per series, real against simulated spread, and a short honest reading of each. Did 1990's
  model see the 2000s growth of China and India, the democratic recession of the 2010s, the coup wave in the
  Sahel in the 2020s? Most likely not, and that's an answer too.
- [ ] **P5.3 Behaviour of the model.** Run from today to 2100, labelled clearly as a toy, to see what the dynamics
  do:
  - Does it explode, settle into a fixed point, or cycle?
  - If it cycles, at what period? Compare with Turchin's secular cycles.

  This is the closest thing in the plan to a "Seldon plan", and purely for curiosity.

### P6 — A map from UN votes

- [ ] **P6.1 Load the Voeten et al. votes.** Each vote becomes yes = 1, abstain = 0.5, no = 0, with absence
  flagged separately.
- [ ] **P6.2 Learn the map.** Train an autoencoder: dense layers with a bottleneck of 2–3 linear units, on each
  country's votes in one session. The bottleneck gives every country-year a position.
  *Accept:* the first axis correlates strongly with the published ideal points, which is the known-answer check.
  We report what the second and third axes seem to mean.
- [ ] **P6.3 Movement and decisions.** Check whether a country's movement on the map comes before:
  - joining or leaving alliances (ATOP or Correlates of War);
  - being sanctioned (GSDB);
  - changes in arms suppliers (SIPRI transfers).

  Use the event-study method from P4.2, including its planted-pattern check. Then add map position and movement
  to the P3 state and see whether the scores change.

### P7 — Optional: a World tab in the dashboard

- [ ] **P7.1** Pick a country to see its state over time, the model's predictions, its surprises and its path on
  the vote map. Pick a year to see the whole map, and the simulated spread from P5. Same conventions as the Waves
  tab, with a UI check in `tests/ui/check.js`.

### P8 — Later: who does what to whom

- [ ] **P8.1 Event data (GDELT, or ICEWS/POLECAT)**, by pair of countries and by month.
  - Predict the next month's cooperation–conflict balance (Goldstein scale) between a pair from the recent event
    history of the whole graph.
  - Look for an "escalation grammar": common sequences of event types before violent ones.

  This is a large data-engineering job, hundreds of millions of rows, so it only starts if P0–P5 have been fun.
  It gets its own plan when it does. GDELT updates every 15 minutes, and UCDP publishes monthly candidate events,
  so this is also the faster feed the unattended system (P9) would want.

### P9 — Later: running unattended (owner, 2026-12-13)

Out of scope until the owner starts it, like P8. Almost every core source updates once a year, so the core loop is
yearly. Anything faster needs P8's event feeds.

- [ ] **P9.1 Find the latest versions.** For each tier-B source whose address names a version, a check that finds
  the newest one (from the source's download page or API) and fetches it. `fetch_geo.sh --unattended` fetches tiers
  A and B only, never fails on a missing tier-C source, and reports which sources changed since the last run.
- [ ] **P9.2 Scheduled refresh.** When a core source changes: rebuild the panel, rerun the crosswalk report, and
  retrain and rescore the models. A new unknown code in the crosswalk report stops the run and asks for review,
  rather than being dropped silently.
- [ ] **P9.3 The report.** Each run writes a short report: what changed, this year's highest-risk countries per
  event type with calibrated probabilities, the largest new surprises, and the scores against the baselines.
  Where it is sent is decided later. An agent can also check the report against live data through MCP servers
  (World Bank Data360, UN System Data Commons).

## Progress log

- 2026-11-03: Plan written from a discussion with the owner. They wanted a less scientific, more left-field
  project, inspired by *Foundation*. Not started.
- 2026-11-08: The owner answered P-Q1 to P-Q5 and asked for the plan to start: every listed event type, BACI and IMF
  trade combined, SIPRI used, P0–P7 in scope. P-Q2 was taken as recommended. The file moved to `inProgress/`.
- 2026-11-08: **P0.1 done.** Every source checked; the project README has the data table. Findings:
  - Voeten's Dataverse entry has only ideal points now, so the votes come from the UN Digital Library.
  - V-Dem's own download needs an email, so the series come from Our World in Data.
  - The University of Kentucky coup files no longer answer; Powell's site has a 2026-08-29 file with G&W codes.
  - IMF annual trade starts in 1948 on the new API, with no key needed.
  - SIPRI's arms register comes base64-encoded from the site's backend and has no per-year values.
  - Laeven & Valencia's 2026 update is a PDF only, so the data stops at 2017 for now.
  - The GSDB has to be requested by the owner.
- 2026-11-08: **P0 done (P0.2, P0.3).** Everything except the GSDB is downloaded (about 3 GB) and hashed. The
  crosswalk joins every source with no unknown codes; the notstate rows were reviewed (see P0.2). Found on the way:
  - CoW and G&W swap four microstate numbers (CoW's 970 is Nauru, G&W's 970 is Kiribati).
  - OWID gives the two Germanys, the two Yemens and the two Vietnams their own `OWID_` codes.
  - BACI's "Other Asia, nes" (`S19`) is Taiwan.
  - The IMF reports partner codes for the USSR, Yugoslavia and Czechoslovakia years after they ended, so those
    codes stop at the state's last year.

  q gotchas: `value` and `cols` can't be names (a column called `value` gave `'assign`, a parameter called `cols`
  gave `'nyi`); `read0` takes no offset, so read a header with `read1 (file;0;n)`; `ungroup` also expands string
  columns, so make names symbols first; and piping a q script into `head` stops it before it writes its files.
  Tests: 199 pass. Next: P1, the panel.
- 2026-12-13: The owner set a new direction (P-Q6): the project should be able to run and report on its own, so
  only sources a program can reach (tiers A and B) are core, and the rest are optional objects. Added: the access
  tiers in section 2, decision P-D9, the optional-source rules in P1.1 and P1.5, and stage P9 (running unattended,
  later). Statista was considered and not used. The GSDB request stays open as an optional extra. Next is still P1.
- 2026-12-13: **P1 done.** The panel: 12,698 state-years, 1946–2025, 101 columns (22 state variables with `pv_` flags,
  neighbour and partner averages, counts, 5 events), built in under a second from sources that load in about 6 s.
  `experiments/geo_panel.q` writes it and `results/panel_report.txt`. Findings:
  - BACI and IMF partner weights agree closely (median correlation 0.98; same largest partner 78%), so the join at
    1995 doesn't move the weights, though total trade jumps.
  - The hindsight check passes on real data and catches deliberate leaks.
  - `regimeAge` was first off by one in the change year (found from Niger's 2023 coup) and fixed.
  - Military-spending jumps of 30% are common (576), mostly in small states; P2's baselines will show whether that
    event is worth keeping or needs a size threshold.

  q gotchas: a comment line holding only `/` opens a block comment that silently swallows the rest of the file; `sv`
  and `cov` are keywords (`'sv`, `'cov`); `x|0n` is `x`, so a floor like `log 1e-6|v` hides missing values; a column
  named `i` (BACI's exporter) is shadowed by the row index in a select; q's `system` does no shell redirection;
  `exec a, b from t` gives a dictionary, not a list; `"f"$max a, b:...` inside one select failed with a misleading
  error, so cast after aggregating; `lj` with a keyed table that has no value columns fails with `'length`.
  Tests: 204 pass. Next: P2, the baselines.
- 2026-12-13: **P2 done.** The harness in `geo.q`: `design` (137 inputs; targets are next year's changes and
  events), `split`, `scaler`/`scale`, `ridge`, `fitLogistic`, `eventScores` (Brier, log loss, AUC, top-k) and
  `calibration`. `experiments/geo_baselines.q` writes `results/baselines.txt`, per-split CSVs and the calibration
  curves; `geo baselines` runs it. Findings:
  - Scaled inputs are now capped at ±10. A few extreme rows had pulled the ridge fits around (military spending
    −0.50 in the 1990s, now −0.41 and near 0 later).
  - The all-inputs logistic model is not reliably better than the simple baselines, and is too cautious on onsets
    at the top. P3's event model has to beat a country's own shrunk rate, which is a strong bar.
  - Coups grew rarer (2.8% to 1.2%), so models trained on the past overpredict them later. P4 should show this.
  - Military-spending jumps are predictable a little (AUC 0.64–0.69), so the event stays as it is for now.

  q gotchas: `bin` is a keyword too; a test lambda mustn't use x, y or z as locals (the runner reads them as
  arguments); `til` needs an integer.
  Tests: 207 pass. Next: P3, the world model.
- 2026-12-13: **P3 done.** `experiments/geo_world.q` (`geo world`, about 45 minutes; `GW_QUICK=1` for a quick check)
  writes `results/world.txt`, CSVs per split, `world_importance.csv`, calibration SVGs, and the models in `models/`.
  The library gained `nmse` and `nbce`, losses that skip null targets. They were first registered from `geo.q`,
  but the dashboard's test reloads the library and wiped them, so they live in `defineEquation.q`. Findings:
  - The first version lost to the linear model on most variables (9, 4 and 9 of 22). Its grid's best choice sat
    at the strongest regularisation, and it never trained on the 5 validation years, the most recent. Widening
    the grid and refitting on all training years fixed both. Then the network and the hybrid beat the linear
    model on 10–15 variables.
  - The models with 137 inputs overfit noisy series, and AR(1) wins on inflation, trade and military-spending
    changes. P5's simulator should choose per variable on validation.
  - The event network beats the baselines after 1999 on four of five events. Crises stay hard.
  - P3.3: neighbours matter a little and trade partners don't, beyond a country's own history.

  q gotchas: `group` and `bin` are keywords too, and `vs` again; a lambda takes at most 8 parameters, so pass a
  dictionary; `like` allows only one `*` in some patterns ('nyi); `.t.ok` needs its message, or it's a projection
  that checks nothing (one P2 test had this).
  Tests: 209 pass. Next: P4, surprises.
