/ Psychohistory project: the country crosswalk and the raw-file readers.
/ The crosswalk tests use the committed src/states.csv and src/codes.csv; the reader tests use small fixture files in
/ tests/fixtures/data/raw; geo_crosswalk_real needs the downloaded data and skips without it.

/ the committed crosswalk, and the years each state owns
.tgeo.cw:{[] .qs.geo.codes[]}
.tgeo.sy:{[] .qs.geo.stateYears[.qs.geo.states[];1946;.qs.geo.lastYear]}
/ one (code, year) through the committed crosswalk
.tgeo.one:{[kind;code;year] first .qs.geo.match[.tgeo.cw[];.tgeo.sy[];kind;enlist code;enlist year]}
/ run f with the readers pointed at the fixture files, then point them back
.tgeo.withFixtures:{[f]
    h:.qs.geo.home; .qs.geo.home:.t.root,"/projects/geopolitics/tests/fixtures";
    r:@[{(1b;x[])};f;{(0b;x)}];
    .qs.geo.home:h;
    if[not r 0; 'r 1];
    r 1
 }

.t.add[`geo_norm;{
    .t.eq[.qs.geo.norm "Côte d'Ivoire";"c te d ivoire"];
    .t.eq[.qs.geo.norm "Korea, Rep.";"korea rep"];
    .t.eq[.qs.geo.norm "  Bosnia-Herzegovina ";"bosnia herzegovina"];
    .t.eq[.qs.geo.norm "";""];
 }];

.t.add[`geo_state_years;{
    sy:.tgeo.sy[];
    owns:{[sy;g;y] 0<count select from sy where gwno=g, year=y}[sy];
    / Yugoslavia ended in June 2006: 2005 is its last year, and Serbia's first is 2006
    .t.ok[owns[345;2005];"Yugoslavia owns 2005"];
    .t.ok[not owns[345;2006];"Yugoslavia doesn't own 2006"];
    .t.ok[owns[340;2006];"Serbia owns 2006"];
    .t.ok[not owns[340;2005];"Serbia doesn't own 2005"];
    / the GDR ended in October 1990
    .t.ok[owns[265;1989] and not owns[265;1990];"the GDR's last year is 1989"];
    .t.ok[owns[260;1990];"the Federal Republic continues through 1990"];
    / Sudan continues; South Sudan starts in July 2011
    .t.ok[owns[625;2010] and owns[625;2011] and owns[625;2020];"Sudan continues"];
    .t.ok[owns[626;2011] and not owns[626;2010];"South Sudan starts in 2011"];
    / the USSR is Russia throughout (G&W 365); Ukraine starts in 1991
    .t.ok[owns[365;1980] and owns[365;1995];"Russia/USSR is one state"];
    .t.ok[owns[369;1991] and not owns[369;1990];"Ukraine starts in 1991"];
    / one row per state-year
    .t.eq[count sy;count distinct sy];
 }];

.t.add[`geo_crosswalk_ussr_russia;{
    / the USSR's and Russia's codes all reach G&W 365; its successors start their own series
    .t.eq[.tgeo.one[`iso3;`SUN;1980];365];
    .t.eq[.tgeo.one[`iso3;`RUS;1980];365];
    .t.eq[.tgeo.one[`iso3;`RUS;1995];365];
    .t.eq[.tgeo.one[`cow;`365;1985];365];
    .t.eq[.tgeo.one[`name;`$"soviet union";1985];365];
    .t.eq[.tgeo.one[`iso3;`UKR;1995];369];
    .t.ok[null .tgeo.one[`iso3;`UKR;1985];"no Ukrainian state before 1991"];
    .t.ok[null .tgeo.one[`iso3;`SUN;1995];"SUN after 1991 (a dissolved partner in IMF data) isn't Russia"];
 }];

.t.add[`geo_crosswalk_yugoslavia_serbia;{
    .t.eq[.tgeo.one[`iso3;`YUG;1985];345];
    .t.eq[.tgeo.one[`iso3;`SRB;2000];345];   / Serbia before 2006 is reported for the Federal Republic
    .t.eq[.tgeo.one[`iso3;`SRB;2010];340];
    .t.eq[.tgeo.one[`cow;`345;1990];345];
    .t.eq[.tgeo.one[`cow;`345;2010];340];    / CoW continues Yugoslavia as Serbia
    .t.eq[.tgeo.one[`iso3;`MNE;2010];341];
    .t.ok[null .tgeo.one[`iso3;`MNE;2000];"no Montenegrin state before 2006"];
    .t.eq[.tgeo.one[`iso3;`HRV;1995];344];
    .t.ok[null .tgeo.one[`iso3;`HRV;1990];"no Croatian state before 1992"];
 }];

.t.add[`geo_crosswalk_sudan;{
    .t.eq[.tgeo.one[`iso3;`SDN;2005];625];
    .t.eq[.tgeo.one[`iso3;`SDN;2015];625];
    .t.eq[.tgeo.one[`iso3;`SSD;2015];626];
    .t.ok[null .tgeo.one[`iso3;`SSD;2005];"no South Sudanese state before 2011"];
    .t.eq[.tgeo.one[`gw;`626;2012];626];
 }];

.t.add[`geo_crosswalk_germany_yemen;{
    .t.eq[.tgeo.one[`iso3;`DEU;1980];260];
    .t.eq[.tgeo.one[`iso3;`DEU;2000];260];
    .t.eq[.tgeo.one[`cow;`255;2000];260];
    .t.eq[.tgeo.one[`iso3;`DDR;1980];265];
    .t.ok[null .tgeo.one[`iso3;`DDR;1990];"the GDR owns no year after 1989"];
    .t.eq[.tgeo.one[`name;`$"german democratic republic";1985];265];
    .t.eq[.tgeo.one[`iso3;`YEM;1980];678];
    .t.eq[.tgeo.one[`iso3;`YEM;2000];678];
    .t.eq[.tgeo.one[`cow;`679;2000];678];
    .t.eq[.tgeo.one[`iso3;`YMD;1980];680];
 }];

.t.add[`geo_crosswalk_microstates;{
    / CoW and G&W number these differently: CoW's 970 is Nauru, G&W's 970 is Kiribati
    .t.eq[.tgeo.one[`cow;`970;2010];971];
    .t.eq[.tgeo.one[`cow;`946;2010];970];
    .t.eq[.tgeo.one[`cow;`955;2010];972];
    .t.eq[.tgeo.one[`cow;`947;2010];973];
    .t.eq[.tgeo.one[`iso3;`NRU;2010];971];
 }];

.t.add[`geo_crosswalk_consistent;{
    / no code names two states in the same year, and every coded row's state is in the master list
    cw:.tgeo.cw[]; st:.qs.geo.states[];
    j:ej[`gwno;select kind, code, gwno from cw where not null gwno;.tgeo.sy[]];
    .t.eq[count select from (select n:count distinct gwno by kind, code, year from j) where n>1;0];
    .t.eq[exec distinct gwno from cw where not null gwno, not gwno in st`gwno;`long$()];
    / the plan's size check: about 190 states in 2020
    n:count select from .tgeo.sy[] where year=2020;
    .t.ok[n within 190 200;"states in 2020: ",string n];
 }];

.t.add[`geo_match_rules;{
    st:([] gwno:1 2; gwabb:`A`B; name:("A";"B"); start:1950.01.01 1970.06.01; end:1970.03.01 0Nd; micro:00b);
    sy:.qs.geo.stateYears[st;1946;1980];
    cw:([] kind:`iso3`iso3`iso3`iso3; code:`X`X`Y`Z; gwno:1 2 2 0N; y0:4#0N; y1:4#0N; note:4#enlist "");
    / one code, two states at different times: the state alive that year wins
    .t.eq[.qs.geo.match[cw;sy;`iso3;`X`X`X`Y`Q`Z;1960 1975 1946 1975 1975 1975];1 2 0N 2 0N 0N];
    u:.qs.geo.unmatched[cw;sy;`iso3;`X`X`Y`Q`Z;1946 1960 1960 1975 1975];
    .t.eq[exec why from u where code=`X;enlist `notstate];
    .t.eq[exec why from u where code=`Y;enlist `notstate];
    .t.eq[exec why from u where code=`Q;enlist `nocode];
    .t.eq[exec why from u where code=`Z;enlist `ignored];
    / a code naming two live states at once signals, and y0-y1 can split it
    bad:([] kind:`iso3`iso3; code:`W`W; gwno:1 2; y0:0N 0N; y1:0N 0N; note:2#enlist "");
    st2:update end:0Nd from st;
    sy2:.qs.geo.stateYears[st2;1946;1980];
    .t.throws[{[a] .qs.geo.match[a 0;a 1;`iso3;enlist `W;enlist 1975]};(bad;sy2)];
    split:update y1:1969 1980, y0:1946 1970 from bad;
    .t.eq[.qs.geo.match[split;sy2;`iso3;`W`W;1960 1975];1 2];
 }];

.t.add[`geo_read_gw;{
    t:.tgeo.withFixtures {.qs.geo.read.gw[]};
    .t.eq[t`gwno;625 626 680 971];
    .t.eq[t`start;1956.01.01 2011.07.09 1967.11.30 1968.01.31];
    .t.eq[t`end;2017.12.31 2017.12.31 1990.05.21 2017.12.31];
    .t.eq[t`micro;0001b];
    .t.eq[t[2;`name];"Yemen, People's Republic of"];
 }];

.t.add[`geo_read_milex;{
    t:.tgeo.withFixtures {.qs.geo.read.milex["Share_of_GDP"]};
    / region headings dropped; "xxx", "..." and ". ." become null
    .t.eq[distinct t`name;("Algeria";"Congo, DR")];
    .t.eq[t`year;1960 1961 1962 1963 1960 1961 1962 1963];
    .t.eq[null t`val;11001010b];
    .t.near[t[2 3 5 7;`val];0.025 0.03 0.02 0.04;1e-12];
 }];

.t.add[`geo_read_arms;{
    t:.tgeo.withFixtures {.qs.geo.read.arms[]};
    .t.eq[t`recipient;("Afghanistan";"Hezbollah (Lebanon)")];
    .t.eq[t`supplier;("Soviet Union";"Iran")];
    .t.eq[t`orderYear;1960 1980];
    .t.eq[t`deliveries;("1960; 1961";"")];
    .t.ok[(4f~t[0;`tiv]) and null t[1;`tiv];"delivered TIV"];
 }];

.t.add[`geo_read_crises;{
    t:.tgeo.withFixtures {.qs.geo.read.crises[]};
    .t.eq[count t;8];
    .t.eq[exec year from t where name like "Argentina", kind=`banking;1980 1989];
    .t.eq[exec year from t where name like "Argentina", kind=`debt;1982 2001];
    .t.eq[exec kind from t where name like "Albania";`banking`currency`debt`restructuring];
 }];

/ with the real data: the sources read quickly here join completely (the full report is experiments/geo_crosswalk.q)
.t.add[`geo_crosswalk_real;{
    if[not all .qs.geo.haveRaw each ("wdi/SP.POP.TOTL.json";"coups/pt_20260829.csv";"crises/sheets/Crisis_Years.csv";
        "milex/sheets/Share_of_GDP.csv";"arms/trade-register.csv"); .t.skip "no data: run projects/geopolitics/scripts/fetch_geo.sh"];
    cw:.tgeo.cw[]; sy:.tgeo.sy[];
    nocode:{[cw;sy;k;c;y] exec code from .qs.geo.unmatched[cw;sy;k;c;y] where why=`nocode}[cw;sy];
    w:.qs.geo.read.wdi["SP.POP.TOTL"];
    .t.eq[nocode[`iso3;w`iso3;w`year];`symbol$()];
    p:.qs.geo.read.coups[];
    .t.eq[nocode[`cow;`$string p`ccode;p`year];`symbol$()];
    m:.qs.geo.read.milex["Share_of_GDP"];
    .t.eq[nocode[`name;`$.qs.geo.norm each m`name;m`year];`symbol$()];
    c:.qs.geo.read.crises[];
    .t.eq[nocode[`name;`$.qs.geo.norm each c`name;c`year];`symbol$()];
    a:.qs.geo.read.arms[];
    .t.eq[nocode[`name;`$.qs.geo.norm each a`recipient;a`orderYear];`symbol$()];
    / the coup count in the 2026-08-29 file
    .t.eq[count p;497];
 }];

/ ---------------------------------------------------------------------------------------------------------------
/ The panel (P1), on a small synthetic world: states 1 and 2 are land neighbours and trade with each other, state 3
/ is an island that trades with state 1. Years 1990-2000.
.tgeo.world:{[]
    yrs:1990+til 11;
    sy:([] gwno:raze 11#'1 2 3; year:raze 3#enlist yrs);
    k:count sy;
    wdi:update gdppc:1000+gwno*100+year-1990, growth:2f, cpi:5f, tradeShare:50f, pop:1e6*gwno, urban:40f, infantMort:30f, lifeExp:60f from sy;
    wdi:update cpi:0n from wdi where gwno=3, year<1995;               / missing early, to be filled
    owid:update regime:?[(gwno=2) and year>=1995;2f;1f], regimeAge:0f, electdem:0.5, libdem:0.3 from sy;
    ucdp:([] gwno:2 2; year:1993 1994; conflict:1 1f; onset:1 0f);
    coups:([] gwno:enlist 1; year:enlist 1996; coups:enlist 1f; coupsWon:enlist 0f);
    milex:update milexShare:0.02, milexReal:100f*1.5 xexp (year-1990)*gwno=1 from sy;
    con:([] gwno:1 2; other:2 1; year:1990 1990);
    con:raze {[c;y] update year:y from c}[con] each yrs;
    tr:raze {[y] ([] gwno:1 1; other:2 3; year:y; usd:3e9 1e9; src:`imf`imf)} each yrs;
    e:([] gwno:`long$(); year:`long$());
    `stateYears`wdi`owid`milex`nmc`ucdp`coups`crises`sanctions`contiguity`trade!(sy;wdi;owid;milex;e;ucdp;coups;e;e;con;tr)
 }

.t.add[`geo_panel_build;{
    p:.qs.geo.build .tgeo.world[];
    .t.eq[count p;33];
    .t.ok[all (.qs.geo.stateVars[]) in cols p;"every state variable is a column"];
    / the optional event columns are absent when their sources are empty
    .t.ok[not any `e_crisis`e_sanctions in cols p;"no optional event columns"];
    .t.ok[all `e_coup`e_onset`e_regimeChange`e_milexJump in cols p;"the core events"];
    / filling (P-D6): state 3's CPI before 1995 is filled from the year's median, and flagged
    r:exec pv_infl, infl from p where gwno=3, year=1992;
    .t.eq[first r`pv_infl;0f];
    .t.near[first r`infl;.qs.geo.slog 0.05;1e-12];
    .t.eq[exec pv_infl from p where gwno=3, year=1996;enlist 1f];
    / neighbours: 1 and 2 see each other; 3 has none and gets the year's median
    .t.eq[exec nbN from p where year=1995;1 1 0f];
    .t.near[exec nb_lgdppc from p where gwno=1, year=1995;exec lgdppc from p where gwno=2, year=1995;1e-12];
    .t.eq[exec nbConflict from p where gwno=1, year in 1993 1995;1 0f];
    / partners: state 1 trades 3e9 with 2 and 1e9 with 3
    w:exec lgdppc from p where year=1995;
    .t.near[exec tp_lgdppc from p where gwno=1, year=1995;enlist (0.75*w 1)+0.25*w 2;1e-12];
    .t.near[exec tp_lgdppc from p where gwno=3, year=1995;enlist w 0;1e-12];
    .t.eq[exec tpIMF from p where year=1995;1 1 1f];
    / events
    .t.eq[exec year from p where e_coup=1;enlist 1996];
    .t.eq[exec gwno from p where e_onset=1;enlist 2];
    .t.eq[exec year from p where gwno=2, e_regimeChange=1;enlist 1995];
    .t.ok[null first exec e_regimeChange from p where gwno=1, year=1990;"no regime change can be known in the first year"];
    / state 1's real military spending grows 50% a year: a jump every year after the first
    .t.eq[exec e_milexJump from p where gwno=1;0n,10#1f];
    .t.eq[exec sum e_milexJump from p where gwno=2;0f];
    / coups elsewhere in the region over 3 years: states 1, 2 and 3 are all in the Americas
    .t.eq[exec regionCoups from p where year=1997;0 1 1f];
    .t.eq[exec coups5 from p where gwno=1, year in 1995 1996 2000;0 1 1f];   / 1996 is still inside 1996-2000
 }];

.t.add[`geo_hindsight_check;{
    src:.tgeo.world[];
    h:.qs.geo.hindsight[.qs.geo.build;src;2;1994];
    .t.eq[h`past;`symbol$()];
    .t.ok[0<count h`future;"the spike changes year t+1"];
    / a deliberate one-year leak is caught: a copy of the WDI loader that reads next year's values
    leaky:{[src] .qs.geo.build @[src;`wdi;{update year:year-1 from x}]};
    h:.qs.geo.hindsight[leaky;src;2;1994];
    .t.ok[`lgdppc in h`past;"leak caught"];
    / and a leak inside the build itself (a feature that peeks at next year)
    leaky2:{[src] update lgdppc:next lgdppc by gwno from .qs.geo.build src};
    .t.ok[`lgdppc in (.qs.geo.hindsight[leaky2;src;2;1994])`past;"leak in build caught"];
 }];

.t.add[`geo_optional_events;{
    src:.tgeo.world[];
    src[`crises]:([] gwno:enlist 1; year:enlist 1995; banking:enlist 1f; currency:enlist 0n; debt:enlist 0n);
    p:.qs.geo.build src;
    .t.ok[`e_crisis in cols p;"the crisis event appears with its source"];
    .t.eq[exec year from p where e_crisis=1;enlist 1995];
    .t.eq[exec sum e_crisis from p;1f];
 }];

/ the real panel, if it has been built
.t.add[`geo_panel_real;{
    if[()~key .qs.geo.panelFile[]; .t.skip "no panel: run q projects/geopolitics/experiments/geo_panel.q"];
    p:.qs.geo.panel[];
    .t.ok[12000<count p;"about 12,700 state-years"];
    / no nulls outside the events
    c:(cols p) except `region,(cols p) where (cols p) like "e_*";
    .t.eq["j"$sum {[p;c] sum null p c}[p] each c;0];
    / one row per state-year
    .t.eq[count p;count distinct select gwno, year from p];
    / Niger's 2023 coup ended its regime: a coup, a regime change and a regime age of 0 that year
    r:select e_coup, e_regimeChange, regimeAge from p where gwno=436, year=2023;
    .t.eq[r;([] e_coup:enlist 1f; e_regimeChange:enlist 1f; regimeAge:enlist 0f)];
 }];

.t.add[`geo_scaler;{
    p:([] year:1990 1991 1992 1993 1994 2010; a:1 2 3 4 5 1000f; b:6#7f);
    sc:.qs.geo.scaler[p;`a`b;1994];
    / fitted on 1990-1994 only: the 2010 outlier changes nothing
    .t.eq[sc`a;3 2f];
    .t.eq[sc`b;7 1f];
    s:.qs.geo.scale[p;sc];
    .t.eq[s`a;-1 -0.5 0 0.5 1 10];   / the outlier is capped at 10
    .t.eq[s`b;6#0f];
 }];

.t.add[`geo_harness_scores;{
    / ranks: ties share their average rank
    .t.eq[.qs.geo.rank 3 1 2 2f;4 1 2.5 2.5];
    / a perfect ranking scores AUC 1, a reversed one 0, a constant 0.5; null targets are dropped
    ev:0 0 1 1 0n; yr:5#2000;
    .t.near[(.qs.geo.eventScores[0.1 0.2 0.8 0.9 0.5;ev;yr;2])`auc;1f;1e-9];
    .t.near[(.qs.geo.eventScores[0.9 0.8 0.2 0.1 0.5;ev;yr;2])`auc;0f;1e-9];
    s:.qs.geo.eventScores[4#0.5;4#ev;4#yr;2];
    .t.near[s`auc;0.5;1e-9];
    .t.near[s`brier;0.25;1e-9];
    .t.near[s`logLoss;log 2;1e-9];
    / top-k: of the 2 riskiest each year, the share with the event, averaged over years
    s:.qs.geo.eventScores[0.9 0.8 0.1 0.9 0.8 0.1;1 0 1 1 1 0f;2000 2000 2000 2001 2001 2001;2];
    .t.near[s`topk;0.75;1e-9];
    / calibration: equal bins sorted by prediction
    c:.qs.geo.calibration[0.1 0.4 0.2 0.3;0 1 0 1f;2];
    .t.eq[c`band;0 1];
    .t.near[c`predicted;0.15 0.35;1e-9];
    .t.eq[c`observed;0 1f];
    .t.eq[c`rows;2 2];
 }];

.t.add[`geo_harness_ridge;{
    / a noiseless line is recovered with a tiny penalty; a huge penalty leaves the mean
    X:{[a] (a;a*a)} each 1f+til 20; Y:{[r] enlist 3+(2*r 0)-0.5*r 1} each X;
    m:.qs.geo.ridge[X;Y;1e-12];
    .t.near[first m 0;3f;1e-6];
    .t.near[raze m 1;2 -0.5;1e-6];
    .t.near[raze .qs.geo.ridgePredict[m;enlist 7 49f];3+14-24.5;1e-6];
    m:.qs.geo.ridge[X;Y;1e9];
    .t.near[first m 0;avg raze Y;1e-3];
 }];

.t.add[`geo_harness_design;{
    p:.qs.geo.build .tgeo.world[];
    d:.qs.geo.design p;
    / a row per state-year that has the next year, from the first target year
    .t.eq[count d;count select from p where year<2000];
    .t.ok[all d[`ty]=1+d`year;"target year is the next year"];
    / the target is next year's change; the last-change input is this year's
    r:first select from d where gwno=1, year=1995;
    q:exec lpop from p where gwno=1, year within 1994 1996;
    .t.near[r`d_lpop;q[2]-q 1;1e-9];
    .t.near[r`l1_lpop;q[1]-q 0;1e-9];
    / splits don't overlap and validation is the last 5 training years
    sp:.qs.geo.split[update ty:year+1 from ([] year:1960+til 60);.qs.geo.splits 0];
    .t.eq[max sp[`train]`ty;1984];
    .t.eq[(min;max)@\:sp[`val]`ty;1985 1989];
    .t.eq[(min;max)@\:sp[`test]`ty;1990 1999];
 }];

.t.add[`geo_world_helpers;{
    / masked losses: a null target adds no error and no gradient
    A:(0.5 1f;2 3f); Y:(1 0n;2 1f);
    .t.near[.qs.loss.v[`nmse][A;Y];0.5*(0.25+4)%2;1e-12];
    .t.eq[.qs.loss.g[`nmse][A;Y];(-0.25 0;0 1f)];
    P:(0.2 0.7;0.9 0.5); E:(0 0n;1 1f);
    .t.near[.qs.loss.v[`nbce][P;E];neg (log[0.8]+log[0.9]+log 0.5)%2;1e-9];
    .t.eq[0f=.qs.loss.g[`nbce][P;E] . 0 1;1b];
    / a network trains with them, nulls and all
    X:{[a] (a;a*a)} each 0.1*til 40; T:{[r] (r 0;$[r[0]>2;0n;r 1])} each X;
    m:.qs.geo.fitNet[X;T;X;T;`hidden`act`out`loss`lr`epochs!(enlist 8;`tanh;`linear;`nmse;0.01;50);7];
    .t.ok[not any null raze .qs.predict[m;X];"predictions with null targets in training"];
    / skill: 1 for a perfect prediction, 0 for no change, rows with unknown targets ignored
    Ac:(1 2f;0n 4f;3 0n); .t.eq[.qs.geo.skill[Ac;Ac];1 1f]; .t.eq[.qs.geo.skill[0f*Ac;Ac];0 0f];
    / shuffling moves the chosen columns together and leaves the rest alone
    Xs:.qs.geo.shuffleCols[(1 10 100f;2 20 200f;3 30 300f);0 2;2 0 1];
    .t.eq[Xs;(3 10 300f;1 20 100f;2 30 200f)];
    / targets: changes only where both years were reported
    t:([] d_a:1 2f; ok_a:1 0f; y_coup:0 1f);
    .t.eq[.qs.geo.eventTargets[t;enlist`coup];enlist each 0 1f];
    / the calibration plot is one svg with a point per band and model
    cal:([] event:`a`a`b`b; model:`m`m`m`m; band:0 1 0 1; predicted:0.1 0.2 0.1 0.3; observed:0.1 0.3 0 0.2; rows:4#10);
    s:.qs.geo.calSvg[cal;"test"];
    .t.ok[(first s) like "<svg*";"an svg element first"]; .t.eq[last s;"</svg>"];
    .t.eq[sum s like "<circle*";5i];   / 4 points and the legend's
 }];

.t.add[`geo_world_refit;{
    / ridge per column: each column fit on its own known rows; a null penalty predicts 0
    X:{[a] (a;a*a)} each 1f+til 20;
    Y:{[r] (3+2*r 0;$[r[0]>10;0n;1-r 1];r 0)} each X;
    ms:.qs.geo.ridgeCols[X;Y;1e-12 1e-12 0n];
    P:.qs.geo.ridgeColsPredict[ms;X];
    .t.near[P[;0];Y[;0];1e-6];
    .t.near[P[til 10;1];Y[til 10;1];1e-6];
    .t.eq[P[;2];20#0f];
    / refit trains on training and validation rows together, ending as a model of the right shape
    c:`hidden`act`out`loss`lr`epochs!(enlist 4;`tanh;`linear;`nmse;0.01;20);
    m:.qs.geo.fitNetRefit[10#X;10#Y[;enlist 0];10_X;10_Y[;enlist 0];c;3];
    .t.eq[count first .qs.predict[m;X];1];
 }];
