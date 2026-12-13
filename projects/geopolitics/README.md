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
q tests/run.q -only geo                                   # the project's tests
```

## Layout

```
projects/geopolitics/
  README.md       this file
  plans/          future/, inProgress/, completed/
  src/            geo.q (namespace .qs.geo); states.csv and codes.csv, the country crosswalk
  experiments/    geo_crosswalk.q, geo_panel.q, then the studies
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
