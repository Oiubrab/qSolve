# Psychohistory: how the world normally moves, and what surprises it

A third real-world test of qSolve, inspired by Asimov's *Foundation*. Hari Seldon couldn't predict any one person,
but he could predict the statistics of very large populations. Here the units are countries.

The plan is to:
- learn the ordinary year-to-year dynamics of every country's economic, political and military state;
- run that world model forward and compare it with what happened;
- look at where reality departs from it, and ask whether some departures come before coups, wars, changes of
  regime, sanctions or economic crises;
- draw a political map of the world from UN General Assembly votes.

It's for fun and for general patterns, not a leaderboard. Every model is still scored honestly against strong
baselines ("no change", a linear model), because otherwise any "pattern" is just noise. A clear null result is a
valid outcome, as it was for exchange rates.

This is a toy, and descriptive. It uses only country-level aggregates and no data on individuals. Nothing from it
should inform real decisions.

**Status:** started 2026-11-08. The plan is
[plans/inProgress/psychohistory_plan.md](plans/inProgress/psychohistory_plan.md). The data and the country-year
panel are built (stages P0 and P1). There are no model results yet: the baselines (P2) come next.

---

## Data

Every source was checked on 2026-11-08 (plan item P0.1). The data is git-ignored and fetched into `data/raw/` by
`scripts/fetch_geo.sh`. Sources marked *manual* need a form, and the script prints what to do.

| Source | Used for | Years | Version checked | How it's fetched | Licence |
|---|---|---|---|---|---|
| World Bank WDI | GDP per head and growth, inflation, trade share, debt, population, urban share, infant mortality | 1960–2025 | updated 2026-10-08 | API, one call per indicator (`api.worldbank.org/v2`); the bulk zip refuses scripts | CC BY 4.0 |
| WDI Database Archives | the same series as first published, for the hindsight check | past releases | updated 2025-10-29 | API, source 57 | CC BY 4.0 |
| SIPRI Military Expenditure | military spending, real and as a share of GDP | 1949–2025 | v1.2, April 2026 | direct xlsx, converted with `openpyxl` | free for non-commercial use, with attribution |
| SIPRI Arms Transfers | arms deliveries between pairs of countries (TIV) | 1950–2025 | generated on request | the site's own backend (`atbackend.sipri.org`), one request for the whole trade register | free for non-commercial use, with attribution |
| V-Dem, via Our World in Data | Regimes of the World category, electoral and liberal democracy indices | 1789–2025 | V-Dem v16 | OWID grapher CSVs | CC BY 4.0 (OWID); V-Dem itself CC BY-SA 4.0 |
| V-Dem full dataset | anything else from V-Dem, if needed | 1789–2025 | v16 | *manual*: an email form at v-dem.net | CC BY-SA 4.0 |
| UCDP/PRIO Armed Conflict | conflict-years, intensity, onsets | 1946–2025 | 26.1 | direct CSV zip | CC BY 4.0 |
| Powell & Thyne coups | coup attempts, successful and failed (497 to date) | 1950–2026 | 2026-08-29 | direct CSV from Powell's site; carries Gleditsch & Ward codes | free with citation |
| Gleditsch & Ward state list | the master list of countries and when each exists | 1816– | 2018 file | direct `.dat` files | free with citation |
| Correlates of War | country codes; direct contiguity (neighbours, to 2016); national material capabilities (to 2022); formal alliances | 1816–2022 | contiguity 3.2, NMC 7, alliances 4.1, states 2024 | direct zips | free with citation |
| CEPII BACI | trade between pairs of countries | 1995–2024 | 202601 (HS92), 2.4 GB | direct zip | Etalab 2.0 |
| IMF IMTS (formerly Direction of Trade) | trade between pairs of countries | 1948– | live | SDMX 3.0 API (`api.imf.org`), no key | IMF terms, free with attribution |
| UN Digital Library, GA votes | every country's vote on every recorded resolution | 1946–2025 | 2026-10-15, 368 MB | direct CSV | non-commercial, with attribution |
| Voeten et al. ideal points | published ideal points, the known answer for the vote map | 1946–2025 | Dataverse v39 | Dataverse API | CC0 |
| ATOP | alliance memberships, for the vote-map checks | 1815–2018 | 5.1 | direct CSV zip | free with citation |
| Laeven & Valencia | banking, currency and sovereign-debt crises | 1970–2017 | 2020 (IMF Economic Review) | direct xlsx (Springer supplement) | free with citation |
| Global Sanctions Data Base | sanctions cases and their type | 1949–2025 | R5 | *manual*: request form | no commercial use, no redistribution |

**Core and optional sources.** The project is meant to run and report on its own one day, so only sources a
program can reach are core: an API, or a public file at a fixed address. Sources that need a person are optional and
used only when present: the GSDB (request form) and Laeven & Valencia (stops at 2017; its update is a PDF). Every
stage works without them. See decision P-D9 in the plan.

What changed from the plan's first table:
- **UN votes come from the UN Digital Library.** Voeten's Dataverse entry now holds only ideal points and agreement
  scores, not the roll calls. The UN's file covers adopted resolutions only, not amendments or failed drafts.
- **V-Dem comes through Our World in Data.** V-Dem's own download is behind an email form. OWID republishes the
  series this project needs as plain CSV.
- **Powell & Thyne moved.** The University of Kentucky copy no longer answers; Jonathan Powell's site has the current
  file.
- **IMF Direction of Trade is now IMTS**, on the IMF's new SDMX API. Annual bilateral flows start in 1948.
- **Laeven & Valencia stop at 2017.** Their 2026 update (IMF WP/26/094, to 2025) is published only as a PDF. Crises
  from 2018 onward could be added by hand from its tables, and would be checked against the 2020 file where they
  overlap.
- **SIPRI arms transfers have no per-year values.** The register gives each deal's delivered TIV and its delivery
  years. A deal delivered over several years is spread evenly across them.
- **The GSDB needs the owner.** It is only released through a request form tied to a person, and may not be passed
  on.

## Countries

Countries come and go: the USSR, Yugoslavia and Czechoslovakia break up, the two Germanys and the two Yemens merge,
and South Sudan splits from Sudan. The sources also use different codes: Correlates of War, Gleditsch & Ward, ISO3,
the World Bank's and IMF's own groups, and plain names.

- **The master list is Gleditsch & Ward's**, in [src/states.csv](src/states.csv): the 204 states alive at some time
  since 1946, with their dates.
- **A state owns a year if it exists on 31 December.** So 2005 is Yugoslavia's last year and 2006 Serbia's first.
- **Following G&W**, the USSR continues as Russia, Yugoslavia as Serbia and Montenegro until 2006, the Federal
  Republic as Germany, and the Yemen Arab Republic as Yemen. Successor states (Ukraine, Croatia, South Sudan) start
  their own series and never inherit a predecessor's history.
- **[src/codes.csv](src/codes.csv) maps every code to a state:** CoW numbers, ISO3 and similar codes, and names.
  One code can name different states at different times; the state alive that year wins. Codes that aren't states
  (aggregates, territories, armed groups, organisations) are listed too, so they're ignored on purpose rather than
  by accident.
- [scripts/build_crosswalk.q](scripts/build_crosswalk.q) builds both files. Every decision made by hand is there or
  in `crosswalk_ignored.q` and `crosswalk_names.q`, with its reason.
- [experiments/geo_crosswalk.q](experiments/geo_crosswalk.q) runs every source through the crosswalk and reports
  what doesn't join. On 2026-11-08 no source had an unknown code. What doesn't join is colonies before
  independence, rows for states after they ended, and 2026 rows past the panel.

```q
cw:.qs.geo.codes[]; sy:.qs.geo.stateYears[.qs.geo.states[];1946;2025]
.qs.geo.match[cw;sy;`iso3;`SUN`RUS`SRB`SRB`DEU;1985 1995 2000 2010 1980]   / 365 365 345 340 260
```

## The panel

One row per state and year, 1946–2025: 12,698 state-years for 204 states, in `data/derived/panel`.
[experiments/geo_panel.q](experiments/geo_panel.q) builds it in a few seconds and writes `results/panel_report.txt`.
Models use the rows from 1960, when the World Bank series start.

### The state vector

Twenty-two variables describe each state each year. Each comes from one or two sources, with a transform:

| Variable | Transform and source | Why |
|---|---|---|
| `lgdppc` | log GDP per head, constant US$ (WDI) | wealth: the strongest single correlate of stability |
| `growth` | GDP growth (WDI) | the business cycle; recessions come before unrest |
| `infl` | signed log of inflation: CPI, else the GDP deflator (WDI) | so hyperinflations don't dominate |
| `trade` | log(1 + trade share of GDP) (WDI) | openness to the world economy |
| `govDebt` | log(1 + central government debt share) (WDI; sparse) | fiscal stress |
| `extDebt` | log(1 + external debt share of GNI) (WDI; developing countries only) | the classic crisis variable |
| `milex` | log military spending share of GDP: SIPRI, else WDI | military burden |
| `dmilex` | signed log of real military spending growth (SIPRI, constant 2024 US$) | arming up |
| `popGrowth` | population growth (WDI) | demographic pressure |
| `lpop` | log population: WDI, else Correlates of War | size |
| `urban` | urban share (WDI) | where protests and coups happen |
| `infantMort` | log infant mortality (WDI) | PITF's best single predictor of instability; state capacity |
| `lifeExp` | life expectancy (WDI) | overall development |
| `electdem`, `libdem` | V-Dem electoral and liberal democracy indices, 0–1 (via OWID) | how democratic |
| `regime` | Regimes of the World, 0 closed autocracy to 3 liberal democracy (V-Dem via OWID) | the unstable middle |
| `regimeAge` | log(1 + years since the regime type last changed), counted from 1789 | new regimes are fragile |
| `conflict` | the highest conflict intensity on its territory: 0, 1 minor, 2 war (UCDP/PRIO) | war now |
| `conflictAge` | log(1 + years since the last conflict year), counted from 1946 | conflicts recur |
| `cinc` | log share of world material capabilities (Correlates of War, to 2022) | power |
| `milper` | log(1 + armed forces, thousands) (Correlates of War) | size of the military |
| `coups5` | coup attempts in the last 5 years (Powell & Thyne) | the coup trap |

Missing values (P-D6) are filled with the state's last reported value, else that year's world median. A `pv_`
column records whether each value was reported (1) or filled (0), since weak states report less. Most variables are
reported for more than 85% of state-years from the 1980s on. The sparse ones are government debt (about 25%) and
external debt (about 55%). Infant mortality and life expectancy for 2025 aren't published yet.

Scaling is fitted on each model's training years only: the median and interquartile range (`.qs.geo.scaler`).

### Neighbours and partners

Each state variable also has two averages over other states:
- `nb_`: over land neighbours (Correlates of War direct contiguity, which ends in 2016; later years use 2016's
  borders);
- `tp_`: over trading partners, weighted by that year's trade.

There are also counts:
- `nbN`: land neighbours;
- `nbConflict`: neighbours at war or in conflict this year;
- `regionCoups`: coup attempts elsewhere in the region over the last 3 years;
- `tpN`: trading partners.

States with no land neighbours get the year's world median.

Trade combines two sources (P-Q3):
- **CEPII BACI** from 1995, reduced from 8.8 GB of product rows to about 30,000 pairs a year by
  `scripts/baci_dyads.q`.
- **IMF Direction of Trade** for 1948–1994, and for pairs BACI lacks. `tpIMF` marks years whose weights come from
  the IMF alone.

Where both exist, a state's partner weights agree closely: the median correlation is 0.98, and the largest partner
is the same 78% of the time. Totals differ in level (the median gap between the two for one state and year is about 14%), so a state's total
trade jumps at the 1995 join. Only the weights are used, and they don't jump.

### Events

Each event is a 0/1 flag for the year it happens (P1.5). Models predict next year's.

| Event | Rule | Country-years, 1946–2025 |
|---|---|---|
| `e_coup` | a coup attempt, failed or successful (Powell & Thyne) | 429 |
| `e_onset` | an armed conflict on its territory that wasn't active in either of the two previous years (UCDP/PRIO) | 528 |
| `e_regimeChange` | the Regimes of the World category differs from last year's | 665 |
| `e_milexJump` | real military spending up 30% or more on last year (SIPRI) | 576 |
| `e_crisis` | *optional:* a banking, currency or sovereign-debt crisis starts (Laeven & Valencia, 1970–2017 only) | 430 |
| `e_sanctions` | *optional:* not yet available; needs the GSDB | — |

An event is left unknown where it can't be decided, such as a regime change in a state's first year, or a crisis
outside 1970–2017.

Checks against the sources:
- The coup count matches Powell & Thyne: 496 attempts to 2025, in 430 country-years. One of those is a state's
  first year, outside the panel.
- Onsets per decade are close to UCDP's own episode starts: 32 against 38 in the 1940s, 63 against 66 in the
  1960s, and so on. The panel counts fewer in the 1990s (89 against 126) and 2010s (81 against 113). UCDP starts a
  new episode after one quiet year, but the plan's onset rule needs two, and those decades had many conflicts that
  stopped for a year and came back.

### Nothing from the future

A feature for year t must use nothing from year t+1 (P1.4). `.qs.geo.hindsight` tests this:
1. It plants a large spike in one state's year t+1 rows in every source.
2. It rebuilds the panel.
3. It checks that no value at year t or earlier changed, for any state.

On the real data, six cases passed: the USA 1990, the USSR 1991, Sudan 2010, Zaire 1997, China 2000 and Germany 2016.
In each, the spike changed 60 to 67 columns at t+1, so the test isn't empty. It also catches a deliberate leak: a
copy of the WDI loader that reads each value one year early. The same checks run offline in the tests, on a small
synthetic world.

What this check can't see is hindsight written into the sources themselves: V-Dem coded with knowledge of later
years, and revised GDP. Decision P-D3 covers that, at model time.

## Baselines: the bar to beat

Before any network, `experiments/geo_baselines.q` scores the simple models every later result has to beat (P2,
decisions P-D4, P-D5 and P-D7). Every model predicts year t+1 from what was known at year t. There are three
splits by time. Each trains on target years from 1963 up to a cut-off, uses that period's last 5 years to choose
settings, and is tested on the decade after.

**State variables** are scored by skill against "no change": 1 − MSE/MSE(no change). Above 0 beats it, and 1 is
perfect. Only rows where both years were reported count.
- **Own mean** predicts the state's average level in training. It is far below 0 everywhere, because these series
  move slowly and persistence is very hard to beat on levels.
- **AR(1)** predicts next year's level from this year's, with one pooled fit per variable.
- **Linear** is ridge regression of next year's change on all 137 inputs: the state, its last two changes, the
  "reported" flags, and the neighbour and partner averages. The penalty is chosen on the validation years.

Inputs are scaled by their training median and spread, then capped at ±10. Without the cap, a few extreme
rows (hyperinflations, new states' first years) pulled the linear fits around: military spending scored −0.50
in the 1990s.

**Events** are scored for the next year. Each cell below gives AUC / Brier ×1000 / top-10 share:
- **AUC** is the chance a country-year with the event ranks above one without it (0.5 is chance).
- **Brier** is the mean squared error of the probability (lower is better).
- **Top-10 share** is, of the 10 highest-risk countries each year, the share that had the event. A constant
  prediction has no ranking, so its top-10 share is arbitrary.

The event models:
- **Base** is the training rate.
- **Recent 10 y** gives one rate to countries with the event in the last 10 years and another to the rest.
- **Own rate** is the country's training rate, shrunk toward the base rate with 5 pseudo-years.
- **PITF-style** is a four-variable logistic model (see below).
- **Logistic** is a logistic model on all inputs, early-stopped on validation.

Bold marks the best model in each row: highest skill for state variables, highest AUC for events.
Calibration curves (five bins by predicted risk: mean prediction against the observed rate) are in
`results/baselines_calibration.csv`.

### Train to 1989, test 1990–1999

| Variable | Test rows | Own mean | AR(1) | Linear |
|---|--:|--:|--:|--:|
| lgdppc | 1786 | -43.22 | 0.01 | **0.13** |
| growth | 1790 | 0.18 | **0.32** | 0.29 |
| infl | 1790 | -1.19 | **0.11** | -0.00 |
| trade | 1424 | -4.53 | **0.02** | -0.11 |
| govDebt | 424 |  |  |  |
| extDebt | 1046 | -10.36 | -0.06 | -0.01 |
| milex | 1329 | -7.72 | **0.01** | -0.41 |
| dmilex | 1245 | 0.27 | **0.38** | 0.37 |
| popGrowth | 1841 | -0.28 | **0.06** | 0.02 |
| lpop | 1856 | -468.04 | 0.34 | **0.61** |
| urban | 1843 | -307.63 | 0.07 | **0.61** |
| infantMort | 1833 | -141.94 | 0.29 | **0.34** |
| lifeExp | 1843 | -21.52 | **0.02** | 0.01 |
| electdem | 1648 | -18.51 | 0.02 | **0.12** |
| libdem | 1638 | -20.72 | 0.01 | **0.11** |
| regime | 1648 | -7.37 | 0.02 | **0.07** |
| regimeAge | 1648 | -2.28 | 0.07 | **0.08** |
| conflict | 1856 | -0.99 | 0.11 | **0.14** |
| conflictAge | 1856 | -6.09 | **0.05** | 0.04 |
| cinc | 1798 | -112.17 | -0.03 | **0.01** |
| milper | 1750 | -20.46 | -0.06 | -0.03 |
| coups5 | 1856 | -4.24 | **0.09** | 0.07 |

| Event | Events / rows | Base | Recent 10 y | Own rate | PITF-style | Logistic |
|---|--:|--:|--:|--:|--:|--:|
| coup | 52 / 1856 | 0.50 / 28.0 / 0.01 | 0.67 / 27.4 / 0.03 | 0.76 / 28.9 / 0.06 | 0.77 / 27.7 / 0.09 | **0.78 / 26.7 / 0.15** |
| onset | 85 / 1856 | 0.50 / 43.7 / 0.01 | 0.68 / 42.6 / 0.01 | 0.70 / 40.5 / 0.32 | 0.74 / 42.4 / 0.08 | **0.75 / 44.1 / 0.15** |
| regimeChange | 120 / 1648 | 0.50 / 67.9 / 0.06 | 0.57 / 67.5 / 0.08 | 0.62 / 68.6 / 0.10 | **0.69 / 65.5 / 0.12** | 0.63 / 71.5 / 0.09 |
| milexJump | 85 / 1292 | 0.50 / 61.9 / 0.04 | 0.62 / 60.8 / 0.09 | 0.65 / 61.9 / 0.16 | 0.66 / 61.4 / 0.13 | **0.69 / 63.8 / 0.20** |
| crisis | 153 / 1856 | 0.50 / 76.5 / 0.05 | 0.55 / 76.0 / 0.09 | 0.59 / 77.0 / 0.11 | 0.60 / 76.0 / 0.08 | **0.64 / 79.5 / 0.11** |

### Train to 1999, test 2000–2009

| Variable | Test rows | Own mean | AR(1) | Linear |
|---|--:|--:|--:|--:|
| lgdppc | 1879 | -113.14 | 0.16 | **0.28** |
| growth | 1887 | -0.25 | 0.30 | **0.33** |
| infl | 1896 | -19.81 | **0.15** | 0.07 |
| trade | 1586 | -10.17 | **0.02** | 0.01 |
| govDebt | 369 | -7.48 | **0.02** | 0.00 |
| extDebt | 1138 | -6.20 | -0.04 | -0.08 |
| milex | 1478 | -11.28 | 0.00 | -0.01 |
| dmilex | 1395 | 0.43 | **0.54** | 0.44 |
| popGrowth | 1910 | -2.83 | -0.15 | -0.06 |
| lpop | 1920 | -495.73 | 0.42 | **0.91** |
| urban | 1910 | -385.87 | 0.29 | **0.92** |
| infantMort | 1900 | -192.23 | 0.37 | **0.44** |
| lifeExp | 1910 | -56.54 | **0.09** | 0.05 |
| electdem | 1710 | -34.42 | 0.02 | **0.05** |
| libdem | 1707 | -41.18 | 0.01 | **0.03** |
| regime | 1710 | -10.75 | 0.02 | **0.06** |
| regimeAge | 1710 | -3.71 | **0.04** | 0.04 |
| conflict | 1922 | -0.91 | 0.12 | **0.17** |
| conflictAge | 1922 | -10.62 | 0.01 | **0.05** |
| cinc | 1919 | -82.95 | -0.03 | 0.00 |
| milper | 1839 | -18.56 | -0.03 | 0.00 |
| coups5 | 1922 | -7.01 | 0.08 | **0.12** |

| Event | Events / rows | Base | Recent 10 y | Own rate | PITF-style | Logistic |
|---|--:|--:|--:|--:|--:|--:|
| coup | 28 / 1922 | 0.50 / 15.4 / 0.00 | 0.72 / 14.6 / 0.09 | 0.77 / 16.9 / 0.01 | 0.72 / 16.0 / 0.04 | **0.79 / 14.1 / 0.04** |
| onset | 57 / 1922 | 0.50 / 29.0 / 0.03 | 0.74 / 27.8 / 0.09 | **0.78 / 27.4 / 0.17** | 0.75 / 28.3 / 0.13 | 0.77 / 28.1 / 0.13 |
| regimeChange | 89 / 1710 | 0.50 / 49.4 / 0.04 | 0.67 / 48.3 / 0.02 | 0.61 / 51.4 / 0.08 | **0.68 / 48.6 / 0.08** | 0.61 / 49.8 / 0.07 |
| milexJump | 83 / 1424 | 0.50 / 55.3 / 0.07 | 0.64 / 54.2 / 0.07 | 0.64 / 57.1 / 0.12 | **0.68 / 53.7 / 0.15** | 0.66 / 55.7 / 0.08 |
| crisis | 63 / 1922 | 0.50 / 32.7 / 0.04 | 0.51 / 33.8 / 0.06 | **0.56 / 34.6 / 0.05** | 0.42 / 35.5 / 0.00 | 0.50 / 32.6 / 0.05 |

### Train to 2009, test 2010–2025

| Variable | Test rows | Own mean | AR(1) | Linear |
|---|--:|--:|--:|--:|
| lgdppc | 3024 | -139.70 | **0.08** | 0.01 |
| growth | 3023 | 0.26 | **0.40** | 0.33 |
| infl | 3042 | -2.79 | **0.10** | 0.01 |
| trade | 2629 | -11.62 | **0.01** | -0.23 |
| govDebt | 697 | -17.35 | -0.02 | **0.01** |
| extDebt | 1769 | -22.15 | -0.01 | -0.23 |
| milex | 2451 | -19.36 | -0.01 | 0.00 |
| dmilex | 2350 | 0.45 | **0.52** | 0.46 |
| popGrowth | 3100 | -1.27 | 0.09 | **0.12** |
| lpop | 3115 | -949.94 | 0.28 | **0.79** |
| urban | 3102 | -683.14 | 0.28 | **0.82** |
| infantMort | 2893 | -244.35 | 0.11 | **0.17** |
| lifeExp | 2908 | -31.96 | **0.04** | 0.03 |
| electdem | 2782 | -25.46 | -0.02 | **0.07** |
| libdem | 2782 | -25.51 | -0.02 | **0.07** |
| regime | 2782 | -7.25 | 0.01 | **0.08** |
| regimeAge | 2782 | -3.01 | **0.04** | 0.04 |
| conflict | 3150 | -1.73 | 0.03 | **0.11** |
| conflictAge | 3150 | -11.76 | -0.02 | **0.02** |
| cinc | 2533 | -26.40 | 0.01 | **0.02** |
| milper | 2470 | -22.77 | -0.02 | -0.04 |
| coups5 | 3150 | -6.11 | **0.04** | 0.02 |

| Event | Events / rows | Base | Recent 10 y | Own rate | PITF-style | Logistic |
|---|--:|--:|--:|--:|--:|--:|
| coup | 39 / 3150 | 0.50 / 12.9 / 0.00 | 0.69 / 12.2 / 0.08 | **0.78 / 13.5 / 0.06** | 0.76 / 13.0 / 0.03 | 0.73 / 12.2 / 0.04 |
| onset | 121 / 3150 | 0.50 / 36.9 / 0.01 | 0.74 / 35.4 / 0.11 | **0.83 / 34.6 / 0.16** | 0.79 / 35.4 / 0.12 | 0.81 / 36.3 / 0.16 |
| regimeChange | 164 / 2782 | 0.50 / 55.5 / 0.07 | **0.66 / 54.2 / 0.11** | 0.61 / 56.6 / 0.07 | 0.53 / 56.0 / 0.09 | 0.59 / 56.0 / 0.09 |
| milexJump | 145 / 2373 | 0.50 / 57.5 / 0.05 | 0.62 / 56.6 / 0.07 | 0.59 / 60.0 / 0.12 | 0.62 / 57.1 / 0.15 | **0.64 / 56.9 / 0.16** |
| crisis | 39 / 1574 | 0.50 / 25.1 / 0.01 | 0.60 / 24.9 / 0.06 | **0.71 / 25.1 / 0.10** | 0.56 / 25.9 / 0.04 | 0.59 / 25.9 / 0.04 |

What the baselines say:
- **Trends are predictable; levels are not.** Population and urbanisation follow smooth trends. The linear model
  learns their momentum from the last changes and removes 60–90% of the no-change error. Growth and changes in
  military spending revert towards normal, so AR(1) already takes out 30–55%. Democracy scores, conflict, trade,
  debt and military size barely move from last year in a predictable way (skill 0.00–0.17). On trade, external
  debt, military spending and military personnel, the linear model is worse than no change in at least one decade. The network in P3
  has to beat these numbers variable by variable.
- **A country's own past is the strongest single signal for events.** Own rate is the best or close to the best
  for coups and conflict onsets in every decade (on AUC, Brier or top-10): AUC 0.76–0.79 for coups and 0.70–0.83 for onsets. The logistic
  model on everything is not reliably better, and its Brier score is often worse than the base rate's. On
  onsets it is too cautious: in 2010–2025 it gave the riskiest fifth of countries 4% where 10% had an onset.
- **Coups grew rarer, and models trained on the past don't know it.** The coup rate fell from 2.8% (1990s) to
  1.2% (2010s). The PITF-style model ranks coups well (AUC 0.72–0.77), but in the 2010s it predicts about three times
  the observed rate overall, and too much in every fifth.
- **Regime change and financial crises are hard.** Regime change reaches AUC 0.53–0.69. Crises are no better
  than chance in 2000–2009 (the best is 0.56): the 2008 crisis hit rich countries with no recent history of
  crises. For military-spending jumps the best model reaches AUC 0.64–0.69.

### The PITF replica

Goldstone et al. (2010) predicted political-instability onsets two years ahead from four variables: regime type
(partial democracies with factionalism were most at risk), infant mortality relative to the world median, armed
conflict in four or more neighbours, and state-led discrimination. In a case-control design, matching each onset
with three stable country-years, they classified about 80% of both onsets and controls correctly.

Our replica keeps the idea with the data we have:
- **Regime type** comes from three dummies for the Regimes of the World categories.
- **Infant mortality** is relative to the year's world median.
- **Neighbours:** a dummy for any neighbour at war.

It scores AUC 0.74–0.80 on conflict onsets and 0.53–0.69 on regime change, one year ahead, over every
country-year. The published result isn't comparable, for these reasons:
1. **Accuracy in a case-control sample is a different measure.** With three controls per case, 80% of both
   classified correctly puts the ROC curve through (0.2, 0.8), so the AUC is about 0.8 or more, and partly
   in-sample. On a full panel with a 3–5% event rate, the
   same model's accuracy would be dominated by the controls.
2. **We have no factionalism or discrimination measure.** Factionalism came from Polity IV, and discrimination
   from Minorities at Risk; neither is automatable for us (P-D9). Goldstone et al. found factionalism to be the
   strongest single factor. Without it, "partial democracy" is a weaker signal.
3. **Different events.** PITF's onset joins civil wars, adverse regime changes, ethnic wars and genocides into one
   event. Our regime change also counts democratic transitions, which PITF's variables aren't meant to predict.
   That is why regime change scores lowest.
4. **Our onset threshold is lower.** UCDP counts conflicts with 25 battle deaths a year, so many of our onsets are
   small. PITF's civil wars needed 1,000 deaths, and its other onsets were similarly large.

The replica behaves the way the literature says it should. Bad neighbourhoods, high infant mortality and
in-between regimes rank onsets well above chance, and the replica is close to the full logistic model on most
events. So the data is fit for the models that follow.

## The world model

`experiments/geo_world.q` trains the P3 networks on the same splits and inputs as the baselines.

**The state model** predicts next year's change in all 22 state variables at once, so an output of 0 means "no
change". Each target is divided by its typical size, so the loss weighs every variable the way the skill score
does. Missing targets are skipped, using the library's `nmse` loss. There are two versions:
- **network:** a network on its own.
- **hybrid:** the P2 linear model, plus a network trained on what the linear model gets wrong.

The steps for each:
1. A grid search on the validation years over width, depth, activation, dropout and L2, 90 settings in all.
2. The best setting trained from 5 seeds, with the predictions averaged.
3. Each seed refitted on all training years for the number of epochs early stopping chose, as the linear model
   was. The first version skipped this refit and left out the 5 most recent years. It lost to the linear model on
   most variables.

**The event model** predicts one probability per event type. Its inputs are the same plus the state model's
predicted changes, taken from whichever version scored better on validation (the hybrid, in all three decades).
It is chosen and trained the same way, with the `nbce` loss skipping unknown events. One caveat: the predicted
changes it trains on come from state models that saw those years. So it may trust them a little more than it
should, and the shuffle test below measures what they add.

Skill against "no change" for each variable. Bold marks the best of the four in each decade:

| Variable | 1990–99: network / hybrid / linear / AR(1) | 2000–09: network / hybrid / linear / AR(1) | 2010–25: network / hybrid / linear / AR(1) |
|---|--:|--:|--:|
| lgdppc | 0.11 / **0.13** / 0.13 / 0.01 | **0.31** / 0.29 / 0.28 / 0.16 | **0.08** / -0.01 / 0.01 / 0.08 |
| growth | 0.20 / 0.29 / 0.29 / **0.32** | 0.31 / **0.33** / 0.33 / 0.30 | 0.33 / 0.33 / 0.33 / **0.40** |
| infl | 0.01 / -0.01 / -0.00 / **0.11** | -0.01 / 0.04 / 0.07 / **0.15** | -0.02 / 0.00 / 0.01 / **0.10** |
| trade | -0.00 / -0.12 / -0.11 / **0.02** | 0.00 / 0.01 / 0.01 / **0.02** | -0.02 / -0.28 / -0.23 / **0.01** |
| govDebt | -0.19 / **-0.16** / – / – | -0.04 / -0.01 / 0.00 / **0.02** | -0.03 / -0.03 / **0.01** / -0.02 |
| extDebt | -0.01 / -0.01 / **-0.01** / -0.06 | **0.01** / -0.05 / -0.08 / -0.04 | -0.13 / -0.23 / -0.23 / **-0.01** |
| milex | -0.01 / -0.41 / -0.41 / **0.01** | -0.02 / -0.01 / -0.01 / **0.00** | -0.00 / **0.00** / 0.00 / -0.01 |
| dmilex | 0.31 / 0.37 / 0.37 / **0.38** | 0.43 / 0.43 / 0.44 / **0.54** | 0.45 / 0.46 / 0.46 / **0.52** |
| popGrowth | 0.04 / 0.03 / 0.02 / **0.06** | **0.05** / -0.08 / -0.06 / -0.15 | **0.15** / 0.13 / 0.12 / 0.09 |
| lpop | **0.64** / 0.61 / 0.61 / 0.34 | 0.91 / 0.91 / **0.91** / 0.42 | **0.80** / 0.79 / 0.79 / 0.28 |
| urban | 0.59 / 0.60 / **0.61** / 0.07 | **0.93** / 0.92 / 0.92 / 0.29 | **0.82** / 0.82 / 0.82 / 0.28 |
| infantMort | **0.37** / 0.35 / 0.34 / 0.29 | **0.50** / 0.44 / 0.44 / 0.37 | **0.25** / 0.20 / 0.17 / 0.11 |
| lifeExp | 0.02 / **0.03** / 0.01 / 0.02 | **0.10** / 0.05 / 0.05 / 0.09 | 0.04 / 0.03 / 0.03 / **0.04** |
| electdem | **0.13** / 0.12 / 0.12 / 0.02 | **0.06** / 0.05 / 0.05 / 0.02 | 0.08 / **0.08** / 0.07 / -0.02 |
| libdem | 0.12 / **0.12** / 0.11 / 0.01 | **0.05** / 0.03 / 0.03 / 0.01 | 0.08 / **0.08** / 0.07 / -0.02 |
| regime | 0.05 / 0.07 / **0.07** / 0.02 | 0.02 / **0.06** / 0.06 / 0.02 | 0.05 / **0.08** / 0.08 / 0.01 |
| regimeAge | 0.07 / 0.08 / **0.08** / 0.07 | **0.05** / 0.04 / 0.04 / 0.04 | 0.04 / **0.05** / 0.04 / 0.04 |
| conflict | 0.11 / **0.14** / 0.14 / 0.11 | 0.17 / **0.17** / 0.17 / 0.12 | **0.12** / 0.11 / 0.11 / 0.03 |
| conflictAge | 0.03 / 0.04 / 0.04 / **0.05** | 0.05 / 0.05 / **0.05** / 0.01 | **0.02** / 0.02 / 0.02 / -0.02 |
| cinc | -0.01 / **0.01** / 0.01 / -0.03 | -0.02 / 0.00 / **0.00** / -0.03 | 0.02 / -0.00 / **0.02** / 0.01 |
| milper | -0.04 / **-0.02** / -0.03 / -0.06 | -0.01 / **0.01** / 0.00 / -0.03 | -0.05 / -0.07 / -0.04 / **-0.02** |
| coups5 | 0.07 / 0.06 / 0.07 / **0.09** | **0.13** / 0.12 / 0.12 / 0.08 | **0.04** / 0.02 / 0.02 / 0.04 |

What the state model shows:
- **The networks add a little.** Counting the better of the two versions, they beat the linear model on most
  variables: the network alone on 11, 10 and 14 of 22 by decade, and the hybrid on 12, 11 and 15. The gains are
  small: mostly 0.01–0.05, and up to about 0.1.
- **The clearest gains are in slow social series.** The network alone beats the linear model on infant mortality
  in every decade (skill 0.37, 0.50 and 0.25, against 0.34, 0.44 and 0.17). It also leads on population growth and
  GDP per head in the later decades, and on life expectancy in 2000–2009.
- **The simple models still win on noisy series.** On inflation, trade and changes in military spending, the
  one-variable AR(1) beats every model with 137 inputs in every decade, and on growth in two of the three. Those models overfit what is mostly
  noise. P5's simulator should choose per variable, on validation, between the network and AR(1).
- **Some series stay near zero skill.** Government debt, external debt, military size and military spending
  barely beat "no change", or lose to it, whatever the model.

Events: the network's AUC against the best baseline other than the base rate, with that baseline's name. Bold
marks where the network is better. The last column is log loss in 2010–2025 (lower is better):

| Event | 1990–99: AUC network (best baseline) | 2000–09: AUC network (best baseline) | 2010–25: AUC network (best baseline) | 2010–25: log loss network (best baseline) |
|---|--:|--:|--:|--:|
| coup | 0.776 (0.779 logistic) | **0.792** (0.788 logistic) | **0.819** (0.785 ownRate) | **0.059** (0.065) |
| onset | **0.753** (0.745 logistic) | **0.807** (0.778 ownRate) | **0.848** (0.831 ownRate) | 0.137 (0.135) |
| regimeChange | 0.678 (0.691 pitf) | **0.717** (0.677 pitf) | **0.667** (0.656 recent10) | 0.218 (0.214) |
| milexJump | **0.718** (0.693 logistic) | **0.718** (0.684 pitf) | **0.679** (0.639 logistic) | **0.217** (0.224) |
| crisis | **0.679** (0.637 logistic) | 0.517 (0.557 ownRate) | 0.620 (0.706 ownRate) | **0.119** (0.121) |

- **The network is the best event model in the later decades.** In 2000–2009 and 2010–2025 it beats every
  baseline's AUC on coups, onsets, regime change and military-spending jumps. The margins are 0.01–0.04, for
  example coups in 2010–2025 (0.82 against 0.79).
- **It is better calibrated where the past misleads.** Each country's own rate gave the riskiest fifth of
  countries a 12% chance of a coup in 2010–2025, and 4% had one. The network's top fifth is close to the diagonal
  (the plots are `results/world_calibration_<split>.svg`).
- **It is too cautious at the top.** For onsets and military-spending jumps, its riskiest fifth has more events
  than it predicted.
- **Crises are the exception.** The network wins in the 1990s (0.68), but in the 2000s and 2010s a country's own
  rate is better. Crises cluster in a few countries and years, and one year's state carries little warning of a
  global crisis like 2008.

### What the models use (P3.3)

Each group of inputs was shuffled across the test rows, 5 times. The table gives how much the score dropped,
averaged over the three decades, with the range across decades in brackets. When an input group is shuffled, the
state model's predictions are recomputed from the shuffled inputs, so the event model feels the group through
both paths. "stateModel" shuffles only the predicted changes the event model receives.

| Inputs shuffled | State: mean skill lost | Events: mean AUC lost |
|---|--:|--:|
| own | 0.139 (0.127 to 0.160) | 0.131 (0.112 to 0.146) |
| changes | 0.117 (0.089 to 0.154) | 0.028 (0.008 to 0.043) |
| neighbours | 0.010 (0.001 to 0.018) | 0.016 (0.013 to 0.019) |
| partners | 0.002 (0.001 to 0.005) | 0.001 (-0.003 to 0.004) |
| reported | 0.004 (0.001 to 0.008) | 0.008 (0.006 to 0.010) |
| stateModel | – | 0.011 (0.008 to 0.016) |

- **A country's own state and its recent changes carry almost everything.** Shuffling the own state costs the
  state model 0.14 skill and the event model 0.13 AUC; shuffling the recent changes costs 0.12 and 0.03.
- **Neighbours matter a little beyond a country's own history,** and consistently in all three decades: 0.016
  AUC for events (0.013–0.019) and 0.010 skill for the state.
- **Trade partners add nothing measurable** once a country's own history and neighbours are known: 0.002 skill
  and 0.001 AUC.
- **The state model's predicted changes add 0.011 AUC to the event model.** That's small but consistent, so the
  two models do more together than apart.

This is the first readable pattern: **geography beats trade**. Next year's events in a country follow its
neighbours' state, but not its trade partners'.

## Quick start

Add `alias geo='<repo>/projects/geopolitics/geo'` to `~/.zshrc`, then:

- `geo` starts the dashboard and opens it in the browser (`geo ui 9000` for another port).
- `geo all` fetches the data, checks it and runs the tests (first time only).
- `geo fetch`, `geo report`, `geo test`, `geo repl`, `geo build`: see `geo help`.

The psychohistory models and their World tab come in P2 to P7; until then the dashboard trains on its built-in
datasets or an uploaded CSV.

## Reproducing

```sh
projects/geopolitics/scripts/fetch_geo.sh                 # about 3 GB; needs openpyxl in .venv for two xlsx files
q projects/geopolitics/scripts/build_crosswalk.q          # only to change the committed crosswalk
q projects/geopolitics/experiments/geo_crosswalk.q        # the crosswalk report
q projects/geopolitics/scripts/baci_dyads.q               # BACI to country pairs, once (about 3 minutes)
q projects/geopolitics/experiments/geo_panel.q            # the panel and its report
q projects/geopolitics/experiments/geo_baselines.q -s 4   # the baselines
q projects/geopolitics/experiments/geo_world.q -s 4       # the world model (about 45 minutes; GW_QUICK=1 checks it runs)
q tests/run.q -only geo                                   # the project's tests
```

## Layout

```
projects/geopolitics/
  README.md       this file
  plans/          future/, inProgress/, completed/
  src/            geo.q (namespace .qs.geo); states.csv and codes.csv, the country crosswalk
  experiments/    geo_crosswalk.q, geo_panel.q, geo_baselines.q, geo_world.q, then the studies
  scripts/        fetch_geo.sh, xlsx_csv.py, baci_dyads.q, build_crosswalk.q and its hand-checked tables
  tests/          offline tests, with small fixtures
  data/ results/ models/   git-ignored (data/raw: downloads; data/derived: BACI pairs and the panel)
```

## References

- Goldstone et al., *A global model for forecasting political instability*, AJPS 54 (2010).
- Powell and Thyne, *Global instances of coups from 1950 to 2010: a new dataset*, JPR 48 (2011).
- Gleditsch and Ward, *Interstate system membership: a revised list of the independent states since 1816*,
  International Interactions 25 (1999).
- Davies, Pettersson and Öberg, *Organized violence 1989–2024*, JPR (2025), and Gleditsch et al., *Armed conflict
  1946–2001: a new dataset*, JPR 39 (2002): UCDP/PRIO.
- Coppedge et al., *V-Dem Dataset v16*, Varieties of Democracy Project (2026).
- Gaulier and Zignago, *BACI: international trade database at the product level*, CEPII WP 2010-23.
- Bailey, Strezhnev and Voeten, *Estimating dynamic state preferences from United Nations voting data*, JCR 61
  (2017).
- Laeven and Valencia, *Systemic banking crises database II*, IMF Economic Review 68 (2020).
- Felbermayr et al., *The Global Sanctions Data Base*, European Economic Review 129 (2020).
- Leeds et al., *Alliance treaty obligations and provisions, 1815–1944*, International Interactions 28 (2002).
- Turchin, *Historical Dynamics* (2003), and Meadows et al., *The Limits to Growth* (1972).
