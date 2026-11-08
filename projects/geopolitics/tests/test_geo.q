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
