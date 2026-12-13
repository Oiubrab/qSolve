/ Psychohistory project: countries, the crosswalk between code systems, and readers for the raw sources.
/ See projects/geopolitics/README.md and plans/inProgress/psychohistory_plan.md.

/ where the project lives: .qs.geo.home if a script sets it (the experiments and the tests set it from the repository
/ root), otherwise projects/geopolitics relative to the working directory
.qs.geo.dir:{[] $[`home in key `.qs.geo; .qs.geo.home; "projects/geopolitics"]}
.qs.geo.rawDir:{[] .qs.geo.dir[],"/data/raw"}
.qs.geo.resultsDir:{[] .qs.geo.dir[],"/results"}
.qs.geo.raw:{[rel] hsym `$.qs.geo.rawDir[],"/",rel}
.qs.geo.src:{[rel] hsym `$.qs.geo.dir[],"/src/",rel}
.qs.geo.haveRaw:{[rel] not ()~key .qs.geo.raw rel}

/ the last year any panel covers
.qs.geo.lastYear:2025

/ ---------------------------------------------------------------------------------------------------------------
/ Countries

/ Names are compared across sources after this: lower case; every character but a-z and 0-9 (including each byte
/ of a non-ASCII letter) becomes a space; runs of spaces collapse. "Côte d'Ivoire" -> "c te d ivoire".
.qs.geo.norm:{[s] s:lower s; s[where not s in .Q.a,.Q.n]:" "; " " sv (" " vs s) except enlist ""}

/ 31 December of each year y
.qs.geo.dec31:{[y] -1+"d"$2000.01m+12*1+y-2000}

/ The master list, src/states.csv: every Gleditsch & Ward state alive at some time since 1946.
/ gwno, gwabb, name, start, end (null: still exists), micro (from G&W's microstates list)
.qs.geo.states:{[] ("JS*DDB";enlist ",") 0: .qs.geo.src "states.csv"}

/ The crosswalk, src/codes.csv: kind (cow, iso3 or name), code, gwno (null: a reviewed non-state, ignored), y0 and
/ y1 (the years the row applies to; null: open), note
.qs.geo.codes:{[] t:("SSJJJ*";enlist ",") 0: .qs.geo.src "codes.csv"; t}

/ The years a state owns: those whose 31 December falls within its dates. Yugoslavia ended in June 2006, so it owns
/ 2005 and Serbia owns 2006; the GDR ended in October 1990, so 1990 belongs to the Federal Republic alone.
.qs.geo.stateYears:{[st;y0;y1]
    t:raze {[st;y] d:.qs.geo.dec31 y; select gwno, year:y from st where start<=d, (null end) or end>=d}[st] each y0+til 1+y1-y0;
    `gwno`year xasc t
 }

/ Which state each (code, year) belongs to, in one code system. A crosswalk row applies when the year is inside its
/ y0-y1 and its state owns that year, so one code can name different states at different times (DEU is the Federal
/ Republic from 1949 and Germany before 1945). Returns gwno per input (null: no state); signals if two states match.
.qs.geo.match:{[cw;sy;kind0;codes;years]
    c:select code, gwno, y0, y1 from cw where kind=kind0, not null gwno;
    u:distinct ([] code:codes; year:"j"$years);
    j:ej[`code;u;c];
    j:select code, year, gwno from j where (null y0) or y0<=year, (null y1) or y1>=year;
    j:select from (j lj `gwno`year xkey update owned:1b from sy) where owned;
    n:select k:count i by code, year from j;
    if[count b:select from n where k>1; e:"crosswalk: ",(string kind0)," codes match two states: ",-3!0!b; 'e];
    exec gwno from ([] code:codes; year:"j"$years) lj `code`year xkey select code, year, gwno from j
 }

/ Every (code, year) of a source that doesn't join to a state, summarised by code: y0, y1, rows, and why:
/   nocode   the code isn't in the crosswalk at all (needs review)
/   ignored  the crosswalk lists it as a reviewed non-state (an aggregate, territory or non-state actor)
/   notstate the code is known, but its state doesn't own that year (a colony before independence, say)
.qs.geo.unmatched:{[cw;sy;kind0;codes;years]
    g:.qs.geo.match[cw;sy;kind0;codes;years];
    t:select from ([] code:codes; year:"j"$years) where null g;
    known:exec distinct code from cw where kind=kind0;
    ign:exec distinct code from cw where kind=kind0, null gwno;
    t:update why:?[code in ign;`ignored;?[code in known;`notstate;`nocode]] from t;
    `why`code xasc 0!select y0:min year, y1:max year, rows:count i by why, code from t
 }

/ ---------------------------------------------------------------------------------------------------------------
/ Reading the raw files. Each reader returns the source as a table, with only light cleaning; P1 shapes the panel.

/ the first line of a file (without reading all of it), quotes and a byte-order mark removed, split on commas
.qs.geo.header:{[path] h:first "\n" vs "c"$read1 (path;0;65536&hcount path); if["\357\273\277"~3#h; h:3_h]; `$ssr[;"\"";""] each "," vs h except "\r"}

/ a CSV with a header line, keeping the named columns with the given types (one character each) and skipping the rest
.qs.geo.csv:{[path;want;types]
    h:.qs.geo.header path;
    if[count m:want except h; e:"missing columns in ",(string path),": ",-3!m; 'e];
    t:@[count[h]#" ";h?want;:;types];
    (t;enlist ",") 0: path
 }

/ Gleditsch & Ward's lists: tab-separated, dates as dd:mm:yyyy, Latin-1 names
.qs.geo.read.gw:{[]
    f:{[rel;micro] t:flip `gwno`gwabb`name`start`end!("JS*SS";"\t") 0: .qs.geo.raw rel;
        d:{"D"$"." sv reverse ":" vs string x} each;
        update start:d start, end:d end, micro:micro from t};
    f["gw/iisystem.dat";0b],f["gw/microstatessystem.dat";1b]
 }

.qs.geo.read.cowStates:{[] .qs.geo.csv[.qs.geo.raw "cow/states/States2024/statelist2024.csv";`stateabb`ccode`statenme`styear`endyear;"SJ*JJ"]}

.qs.geo.read.voeten:{[] .qs.geo.csv[.qs.geo.raw "voeten/IdealpointestimatesFP_2026FP.csv";`ccode`session`IdealPointFP`iso3c`Countryname`year;"JJFS*J"]}

/ the UN Digital Library's General Assembly votes, one row per member state per resolution (about a million rows)
.qs.geo.read.unVotes:{[]
    t:.qs.geo.csv[.qs.geo.raw "unvotes/2026_10_15_votes_ga.csv";`undl_id`ms_code`ms_name`ms_vote`date`session`resolution;"JSSSDJS"];
    update year:`year$date from t
 }

/ one World Bank WDI indicator: iso3, name, year, val (nulls kept)
.qs.geo.read.wdi:{[ind]
    j:.j.k raze read0 .qs.geo.raw "wdi/",ind,".json";
    d:j 1;
    ([] iso3:`$d@\:`countryiso3code; name:{x`value} each d@\:`country; year:"J"$d@\:`date;
        val:{$[(::)~x;0n;"f"$x]} each d@\:`value)
 }

/ an Our World in Data grapher series: entity, code, year, and the value column named in the file
.qs.geo.read.owid:{[series;col;typ] .qs.geo.csv[.qs.geo.raw "owid/",series,".csv";`entity`code`year,col;"*SJ",typ]}

/ IMF IMTS annual goods trade, flow `XG_FOB_USD (exports) or `MG_CIF_USD (imports): reporter, partner, year, US$
.qs.geo.read.imf:{[flow]
    t:.qs.geo.csv[.qs.geo.raw "imf/imts_",(string flow),".csv";`COUNTRY`COUNTERPART_COUNTRY`TIME_PERIOD`OBS_VALUE;"SSJF"];
    `reporter`partner`year`usd xcol t
 }

/ BACI's country list (its own numeric codes, with ISO3)
.qs.geo.read.baciCountries:{[]
    ("JSSS";enlist ",") 0: system "unzip -p '",(1_string .qs.geo.raw "baci/BACI_HS92_V202601.zip"),"' country_codes_V202601.csv"
 }

/ Powell & Thyne coups: country, CoW and G&W codes, date, coup (1 failed, 2 successful)
.qs.geo.read.coups:{[] .qs.geo.csv[.qs.geo.raw "coups/pt_20260829.csv";`country`ccode`ccode_gw`year`month`day`coup;"*JJJJJJ"]}

/ UCDP/PRIO armed conflicts, one row per conflict-year; gwno_a and gwno_loc are comma-separated lists of G&W codes
.qs.geo.read.ucdp:{[]
    .qs.geo.csv[.qs.geo.raw "ucdp/acd/UcdpPrioConflict_v26_1.csv";
        `conflict_id`location`side_a`side_b`incompatibility`year`intensity_level`type_of_conflict`start_date`start_date2`gwno_a`gwno_a_2nd`gwno_b`gwno_loc;
        "J***JJJJDD****"]
 }

/ SIPRI military expenditure, one sheet (Share_of_GDP, Constant_2024_US, ...) made long: name, year, val.
/ ". ." (no data) and "xxx" (not a state then) become null; region heading rows (no values at all) are dropped.
.qs.geo.read.milex:{[sheet]
    l:read0 .qs.geo.raw "milex/sheets/",sheet,".csv";
    h:first where l like "Country,*";
    hd:"," vs l h;
    yc:where hd like "[12][0-9][0-9][0-9]";
    c:(count[hd]#"*";",") 0: (1+h)_l;
    nm:c 0;
    v:{[x] w:where x in (". .";"xxx";"...";". . "); "F"$@[x;w;:;count[w]#enlist ""]} each c yc;
    t:raze {[nm;yrs;v;i] ([] name:count[yrs]#enlist nm i; year:yrs; val:v[;i])}[nm;"J"$hd yc;v] each til count nm;
    names:distinct nm where (count each nm)>0;
    / a country with only "xxx" or ". ." keeps its rows (all null) so its name is still checked against the crosswalk
    select from t where name in names, not (.qs.geo.norm each name) in .qs.geo.norm each .qs.geo.milexHeadings
 }
/ region and subregion headings in SIPRI's sheets, which are not countries
.qs.geo.milexHeadings:("Africa";"North Africa";"Sub-Saharan Africa";"Americas";"Central America and the Caribbean";
    "North America";"South America";"Asia & Oceania";"Central Asia";"East Asia";"Oceania";"South Asia";
    "South East Asia";"Europe";"Central Europe";"Eastern Europe";"Western Europe";"Middle East";"Asia and Oceania";
    "South-East Asia";"Central and Western Europe")

/ SIPRI's arms trade register, one row per deal: recipient, supplier, order year, delivery years (a string such as
/ "1960; 1961"), and the TIV of what was delivered
.qs.geo.read.arms:{[]
    l:read0 .qs.geo.raw "arms/trade-register.csv";
    h:first where l like "Recipient,Supplier,*";
    hd:"," vs l h;
    t:(count[hd]#"*";",") 0: (1+h)_l;
    t:flip `recipient`supplier`orderYear`deliveries`tiv!(t 0;t 1;"J"$t 2;t 10;"F"$t 15);
    t
 }

/ Laeven & Valencia crisis start years: name, kind (banking, currency, debt, restructuring), year
.qs.geo.read.crises:{[]
    l:2_read0 .qs.geo.raw "crises/sheets/Crisis_Years.csv";
    c:("*****";",") 0: l;
    kinds:`banking`currency`debt`restructuring;
    t:raze {[c;kinds;k] ([] name:c 0; kind:kinds k; ys:c 1+k)}[c;kinds] each til 4;
    t:select name:`$name, kind, ys from t where 0<count each name;
    t:ungroup select name, kind, year:{w:" " vs ssr[x;",";" "]; r:"J"$w where 0<count each w; $[count r;r;`long$()]} each ys from t;
    select name:string name, kind, year from t where not null year
 }

/ Correlates of War and ATOP files keyed by CoW codes (only the key columns, for the crosswalk report; P1 reads more)
.qs.geo.read.nmc:{[] .qs.geo.csv[.qs.geo.raw "cow/nmc/supplemental/NMC-70-wsupplementary.csv";`stateabb`ccode`year`milex`milper`irst`pec`tpop`upop`cinc;"SJJFFFFFFF"]}
.qs.geo.read.contiguity:{[] .qs.geo.csv[.qs.geo.raw "cow/contiguity/DirectContiguity320/contdird.csv";`state1no`state2no`year`conttype;"JJJJ"]}
.qs.geo.read.cowAlliances:{[] .qs.geo.csv[.qs.geo.raw "cow/alliances/version4.1_csv/alliance_v4.1_by_member_yearly.csv";`ccode`year;"JJ"]}
.qs.geo.read.atop:{[] .qs.geo.csv[.qs.geo.raw "atop/csv/ATOP 5.1 (.csv)/atop5_1ddyr.csv";`stateA`stateB`year;"JJJ"]}

/ ===============================================================================================================
/ P1: the panel. One row per state and year (G&W number, 1946 to .qs.geo.lastYear).
/ -
/ .qs.geo.sources[] loads every source into tables keyed by gwno and year (or by a pair of states and a year), and
/ .qs.geo.build[src] turns them into the panel. build reads nothing from disk, so a test can change src and rebuild
/ (the hindsight test, P1.4). Each value in a row for year t uses only source rows for years up to t.

.qs.geo.derivedDir:{[] .qs.geo.dir[],"/data/derived"}
.qs.geo.slog:{[v] signum[v]*log 1+abs v}             / signed log
.qs.geo.med:{[v] med v where not null v}

/ several codes can reach the same state-year (OWID's DEU and OWID_GFR, say): keep one value per state-year, the
/ first non-null in the order given
.qs.geo.firstOf:{[v] first v where not null v}

/ a source table with code, year and value columns, matched to states: gwno, year and the values, one row per
/ state-year (rows that match no state are dropped; the crosswalk report lists them)
.qs.geo.toStates:{[cw;sy;kind;t]
    t:update gwno:.qs.geo.match[cw;sy;kind;code;year] from t;
    t:delete code from select from t where not null gwno;
    c:(cols t) except `gwno`year;
    0!?[t;();`gwno`year!`gwno`year;c!{(`.qs.geo.firstOf;x)} each c]
 }

/ ---------------------------------------------------------------------------------------------------------------
/ Loaders (P1.1). Each takes the crosswalk and state-years and returns gwno, year and its columns.

/ World Bank WDI: short name -> indicator code
.qs.geo.wdiCodes:`gdppc`growth`gdpusd`cpi`deflator`tradeShare`govDebt`extDebt`pop`popGrowth`urban`infantMort`lifeExp`milexWdi!
    ("NY.GDP.PCAP.KD";"NY.GDP.MKTP.KD.ZG";"NY.GDP.MKTP.CD";"FP.CPI.TOTL.ZG";"NY.GDP.DEFL.KD.ZG";"NE.TRD.GNFS.ZS";
     "GC.DOD.TOTL.GD.ZS";"DT.DOD.DECT.GN.ZS";"SP.POP.TOTL";"SP.POP.GROW";"SP.URB.TOTL.IN.ZS";"SP.DYN.IMRT.IN";
     "SP.DYN.LE00.IN";"MS.MIL.XPND.GD.ZS")
.qs.geo.load.wdi:{[cw;sy]
    one:{[cw;sy;nm;ind] w:.qs.geo.read.wdi ind;
        t:.qs.geo.toStates[cw;sy;`iso3;select code:iso3, year, v:val from w where not null val];
        `gwno`year xkey (`gwno`year,nm) xcol t}[cw;sy];
    0!(uj/) one'[key .qs.geo.wdiCodes;value .qs.geo.wdiCodes]
 }

/ V-Dem through OWID: regime (Regimes of the World, 0 closed autocracy to 3 liberal democracy), the electoral and
/ liberal democracy indices, and regimeAge, the years since the regime category last changed. regimeAge is counted
/ over each OWID series' whole history from 1789, using only earlier years.
.qs.geo.rowCodes:`$("Closed autocracy";"Electoral autocracy";"Electoral democracy";"Liberal democracy")
.qs.geo.load.owid:{[cw;sy]
    r:.qs.geo.read.owid["political-regime";`regime_row_owid;"S"];
    r:`code`year xasc select code, year, regime:"f"$.qs.geo.rowCodes?regime_row_owid from r where not null code;
    / years since the last change: a run counter that restarts whenever the category differs from last year's
    r:update chg:(regime<>prev regime) or (code<>prev code) from r;
    r:update regimeAge:{[c] (til count c)-maxs (til count c)*c} chg by code from r;
    r:delete chg from r;
    e:.qs.geo.read.owid["electoral-democracy-index";`electdem_vdem__estimate_best;"F"];
    l:.qs.geo.read.owid["liberal-democracy-index";`libdem_vdem__estimate_best;"F"];
    r:r lj `code`year xkey select code, year, electdem:electdem_vdem__estimate_best from e where not null code;
    r:r lj `code`year xkey select code, year, libdem:libdem_vdem__estimate_best from l where not null code;
    .qs.geo.toStates[cw;sy;`iso3;select from r where year>=1946]
 }

/ SIPRI military expenditure: share of GDP, and real spending (constant 2024 US$ millions)
.qs.geo.load.milex:{[cw;sy]
    s:.qs.geo.read.milex["Share_of_GDP"];
    r:.qs.geo.read.milex["Constant_2024_US"];
    t:(select code:`$.qs.geo.norm each name, year, milexShare:val from s) lj
        `code`year xkey select code:`$.qs.geo.norm each name, year, milexReal:val from r;
    .qs.geo.toStates[cw;sy;`name;t]
 }

/ Correlates of War national material capabilities (to 2022): cinc (share of world capabilities), military personnel
/ (thousands) and total population (thousands)
.qs.geo.load.nmc:{[cw;sy]
    n:.qs.geo.read.nmc[];
    n:select code:`$string ccode, year, cinc:?[cinc<0;0n;cinc], milper:?[milper<0;0n;milper], tpop:?[tpop<0;0n;tpop] from n;
    .qs.geo.toStates[cw;sy;`cow;n]
 }

/ UCDP/PRIO: per state and year, conflict (the highest intensity on its territory: 0 none, 1 minor, 2 war), and
/ onset (a conflict on its territory that wasn't active in either of the two previous years, so a new conflict or one
/ that returns after two or more quiet years; UCDP's own onset rule). Conflicts are located by gwno_loc.
.qs.geo.load.ucdp:{[cw;sy]
    u:.qs.geo.read.ucdp[];
    u:ungroup select conflict_id, year, intensity_level, code:{`$trim each "," vs x} each gwno_loc from u;
    u:`conflict_id`code`year xasc u;
    u:update gap:year-prev year, first1:(conflict_id<>prev conflict_id) or code<>prev code from u;
    u:update onset:first1 or gap>2 from u;
    u:select from u where not null code;
    t:select conflict:max intensity_level, onset:max onset by code, year from u;
    t:update "f"$conflict, "f"$onset from t;
    .qs.geo.toStates[cw;sy;`gw;0!t]
 }

/ Powell & Thyne: coup attempts in the year (failed and successful) and successful ones
.qs.geo.load.coups:{[cw;sy]
    p:.qs.geo.read.coups[];
    t:0!select coups:count i, coupsWon:sum coup=2 by code:`$string ccode, year from p;
    t:update "f"$coups, "f"$coupsWon from t;
    .qs.geo.toStates[cw;sy;`cow;t]
 }

/ Laeven & Valencia (tier C): start years of banking, currency and sovereign-debt crises. Empty without the file.
.qs.geo.load.crises:{[cw;sy]
    if[not .qs.geo.haveRaw "crises/sheets/Crisis_Years.csv";
        :([] gwno:`long$(); year:`long$(); banking:`float$(); currency:`float$(); debt:`float$())];
    c:select from .qs.geo.read.crises[] where kind in `banking`currency`debt;
    t:0!select banking:any kind=`banking, currency:any kind=`currency, debt:any kind=`debt
        by code:`$.qs.geo.norm each name, year from c;
    t:update "f"$banking, "f"$currency, "f"$debt from t;
    .qs.geo.toStates[cw;sy;`name;t]
 }

/ Global Sanctions Data Base (tier C): not yet read; its loader returns an empty table until the files arrive
.qs.geo.load.sanctions:{[cw;sy] ([] gwno:`long$(); year:`long$(); sanctioned:`float$())}

/ which optional (tier-C) sources are on disk
.qs.geo.optional:{[] `crises`sanctions!(.qs.geo.haveRaw "crises/sheets/Crisis_Years.csv";
    0<count key .qs.geo.raw "gsdb")}

/ land neighbours (CoW direct contiguity, type 1), one row per ordered pair and year, to 2016. The panel uses 2016's
/ borders for later years (P1.3), since CoW's file ends there.
.qs.geo.load.contiguity:{[cw;sy]
    c:select from .qs.geo.read.contiguity[] where conttype=1;
    c:update g1:.qs.geo.match[cw;sy;`cow;`$string state1no;year], g2:.qs.geo.match[cw;sy;`cow;`$string state2no;year] from c;
    distinct select gwno:g1, other:g2, year from c where not null g1, not null g2, g1<>g2
 }

/ Trade between pairs of states, one row per unordered pair (gwno<other) and year, in US$ (P-Q3): BACI from 1995
/ where it has the pair, the IMF otherwise. IMF flow a->b is a's reported exports to b, or else b's reported imports
/ from a; a pair's trade is the sum of both directions. src is `baci or `imf in each row.
.qs.geo.load.imfTrade:{[cw;sy]
    x:.qs.geo.read.imf `XG_FOB_USD; m:.qs.geo.read.imf `MG_CIF_USD;
    / exports a->b, as a reported them or as b reported its imports
    f:(select from x where not null usd) uj select reporter:partner, partner:reporter, year, usdM:usd from m where not null usd;
    f:0!select usd:.qs.geo.firstOf usd, usdM:.qs.geo.firstOf usdM by reporter, partner, year from f;
    f:select a:reporter, b:partner, year, usd:?[null usd;usdM;usd] from f where (not null usd) or not null usdM;
    .qs.geo.pairs[cw;sy;f]
 }
.qs.geo.load.baciTrade:{[cw;sy]
    p:hsym `$.qs.geo.derivedDir[],"/baci_dyads.csv";
    if[()~key p; '"no ",(1_string p),": run q projects/geopolitics/scripts/baci_dyads.q"];
    d:("JJJF";enlist ",") 0: p;
    bc:.qs.geo.read.baciCountries[];
    m:exec country_code!country_iso3 from bc;
    .qs.geo.pairs[cw;sy;select a:m exporter, b:m importer, year, usd from d]
 }
/ directed flows a->b (codes) to unordered state pairs: summed over both directions and over codes of one state
.qs.geo.pairs:{[cw;sy;f]
    f:update ga:.qs.geo.match[cw;sy;`iso3;a;year], gb:.qs.geo.match[cw;sy;`iso3;b;year] from f;
    f:select from f where not null ga, not null gb, ga<>gb;
    0!select usd:sum usd by gwno:ga&gb, other:ga|gb, year from f
 }
.qs.geo.load.trade:{[cw;sy]
    b:update src:`baci from .qs.geo.load.baciTrade[cw;sy];
    i:update src:`imf from .qs.geo.load.imfTrade[cw;sy];
    i:select from i where not ([] gwno; other; year) in select gwno, other, year from b;
    `year`gwno`other xasc b,i
 }

/ every source, as one dictionary of tables (the input to .qs.geo.build)
.qs.geo.sources:{[]
    st:.qs.geo.states[]; cw:.qs.geo.codes[]; sy:.qs.geo.stateYears[st;1946;.qs.geo.lastYear];
    f:{[cw;sy;nm] -1 "  loading ",string nm; (` sv `.qs.geo.load,nm)[cw;sy]}[cw;sy];
    n:`wdi`owid`milex`nmc`ucdp`coups`crises`sanctions`contiguity`trade;
    (`stateYears,n)!(enlist sy),f each n
 }

/ ---------------------------------------------------------------------------------------------------------------
/ The state vector (P1.2): name -> (transform; reason). Each transform is a q expression over the joined source
/ columns of one state's rows in year order (prev reads the year before). Reasons go in the README.
.qs.geo.stateSpec:([] name:`$(); expr:(); reason:())
.qs.geo.spec:{[nm;e;r] `.qs.geo.stateSpec upsert (nm;e;r);}
.qs.geo.spec[`lgdppc;"log gdppc";"wealth: the strongest single correlate of stability (log, since growth is proportional)"]
.qs.geo.spec[`growth;"0.01*growth";"the business cycle; recessions precede unrest"]
.qs.geo.spec[`infl;".qs.geo.slog 0.01*?[null cpi;deflator;cpi]";"inflation, signed log so hyperinflations don't dominate; CPI, else the GDP deflator"]
.qs.geo.spec[`trade;"log 1+0.01*tradeShare";"openness to the world economy"]
.qs.geo.spec[`govDebt;"log 1+0.01*govDebt";"fiscal stress (central government debt; sparse)"]
.qs.geo.spec[`extDebt;"log 1+0.01*extDebt";"external debt, the classic crisis variable for developing countries"]
.qs.geo.spec[`milex;".qs.geo.lg[0.0001] ?[null milexShare;0.01*milexWdi;milexShare]";"military burden: SIPRI share of GDP, else WDI's"]
.qs.geo.spec[`dmilex;".qs.geo.slog (milexReal-prev milexReal)%prev milexReal";"real military spending growth: arming up"]
.qs.geo.spec[`popGrowth;"0.01*popGrowth";"demographic pressure"]
.qs.geo.spec[`lpop;"log ?[null pop;1000*tpop;pop]";"size (WDI, else CoW population)"]
.qs.geo.spec[`urban;"0.01*urban";"urbanisation: where protest and coups happen"]
.qs.geo.spec[`infantMort;"log infantMort";"PITF's best single predictor of instability; a measure of state capacity"]
.qs.geo.spec[`lifeExp;"0.01*lifeExp";"overall development, and covers years before infant mortality is reported"]
.qs.geo.spec[`electdem;"electdem";"V-Dem electoral democracy (0-1)"]
.qs.geo.spec[`libdem;"libdem";"V-Dem liberal democracy (0-1)"]
.qs.geo.spec[`regime;"regime";"Regimes of the World, 0-3: partial democracies and anocracies are the unstable middle"]
.qs.geo.spec[`regimeAge;"log 1+regimeAge";"years since the regime type last changed: new regimes are fragile"]
.qs.geo.spec[`conflict;"0^conflict";"armed conflict on its territory now: 0 none, 1 minor, 2 war"]
.qs.geo.spec[`conflictAge;"log 1+.qs.geo.since 0<0^conflict";"years since the last conflict year (counted from 1946): conflicts recur"]
.qs.geo.spec[`cinc;".qs.geo.lg[1e-6] cinc";"material power, CoW's composite index (to 2022)"]
.qs.geo.spec[`milper;"log 1+milper";"size of the armed forces (thousands)"]
.qs.geo.spec[`coups5;"msum[5;0^coups]";"coup attempts in the last 5 years: the coup trap"]

/ log of v, floored at lo, keeping nulls (lo|0n is lo in q, which would hide a missing value)
.qs.geo.lg:{[lo;v] ?[null v;0n;log lo|v]}

/ years since the flag was last true, counting the current year as 0 when it's true; before any true year, years
/ since the first row
.qs.geo.since:{[f] i:til count f; i-maxs i*f}

/ the region of a state, from its G&W number: Americas (<200), Europe (<400), Africa (<630), Middle East (<700),
/ Asia and Oceania
.qs.geo.region:{[g] ?[g<200;`americas;?[g<400;`europe;?[g<630;`africa;?[g<700;`mideast;`asia]]]]}

/ the state-variable names, and the event names (the core four, then any optional ones present in src)
.qs.geo.stateVars:{[] exec name from .qs.geo.stateSpec}

/ infinities (log 0) become null
.qs.geo.fin:{[v] ?[v in -0w 0w;0n;v]}

/ the core event types (P1.5), each a q expression over one state's rows in year order, with its onset rule.
/ An event is null where it can't be decided (the year before is missing).
.qs.geo.eventSpec:([] name:`$(); expr:(); rule:())
.qs.geo.espec:{[nm;e;r] `.qs.geo.eventSpec upsert (nm;e;r);}
.qs.geo.espec[`coup;"\"f\"$0<0^coups";"a coup attempt, failed or successful (Powell & Thyne)"]
.qs.geo.espec[`onset;"0^onset";"an armed conflict (25+ battle deaths) on its territory that wasn't active in either of the two previous years (UCDP/PRIO)"]
.qs.geo.espec[`regimeChange;"?[(null regime) or null prev regime;0n;\"f\"$regime<>prev regime]";"the Regimes of the World category differs from last year's (V-Dem)"]
.qs.geo.espec[`milexJump;"?[null dmilex;0n;\"f\"$dmilex>=log 1.3]";"real military spending up 30% or more on last year (SIPRI)"]
/ optional events: name -> (source; expression), used only when the source has rows. Laeven & Valencia cover
/ 1970-2017: a crisis is 0 in those years when none started, and unknown outside them.
.qs.geo.optEvents:`crisis`sanctions!((`crises;"?[year within 1970 2017;\"f\"$0<(0^banking)+(0^currency)+0^debt;0n]");(`sanctions;"0^sanctioned"))

/ build the panel from src (a dictionary from .qs.geo.sources, or one a test made). Columns:
/   gwno, year, region
/   each state variable v (filled), and pv_<v> (1 if the value was reported, 0 if filled: P-D6)
/   nb_<v>: the average over land neighbours; tp_<v>: the trade-weighted average over trading partners
/   nbN (number of land neighbours), nbConflict (neighbours with conflict now), regionCoups (coup attempts elsewhere
/   in the region over the last 3 years), tpN (number of trading partners), tpIMF (1 if this year's partner weights
/   come from IMF data only)
/   e_<event>: 1 if the event happened that year (P1.5); targets (next year's events) are set by the models
.qs.geo.build:{[src]
    p:select gwno, year from src`stateYears;
    p:update region:.qs.geo.region gwno from p;
    j:{[p;t] $[count (cols t) except `gwno`year; p lj `gwno`year xkey t; p]};   / a table with no value columns adds nothing
    p:j/[p;src`wdi`owid`milex`nmc`ucdp`coups`crises`sanctions];
    p:`gwno`year xasc p;
    / a source with no rows (an absent optional one) adds no columns: add the columns the expressions use, as nulls
    need:`gdppc`growth`cpi`deflator`tradeShare`govDebt`extDebt`milexShare`milexWdi`milexReal`popGrowth`pop`tpop`urban`infantMort`lifeExp`electdem`libdem`regime`regimeAge`conflict`onset`cinc`milper`coups`coupsWon`banking`currency`debt`sanctioned;
    if[count m:need except cols p; p:![p;();0b;m!count[m]#enlist (#;(count;`i);0n)]];
    / the state vector and the events, per state (prev and msum must not reach across states)
    svars:.qs.geo.stateVars[];
    byg:(enlist`gwno)!enlist`gwno;
    p:![p;();byg;svars!parse each exec expr from .qs.geo.stateSpec];
    p:@[p;svars;.qs.geo.fin];
    ev:exec name from .qs.geo.eventSpec;
    p:![p;();byg;(`$"e_",/:string ev)!parse each exec expr from .qs.geo.eventSpec];
    oe:{[src;k] 0<count src first .qs.geo.optEvents k}[src] each key .qs.geo.optEvents;
    oe:(key .qs.geo.optEvents) where oe;
    if[count oe; p:![p;();byg;(`$"e_",/:string oe)!parse each last each .qs.geo.optEvents oe]];
    / present flags, then fill (P-D6): the state's last reported value, else the year's world median, else 0
    pv:`$"pv_",/:string svars;
    p:![p;();0b;pv!{(`float$;(not;(null;x)))} each svars];
    p:![p;();byg;svars!{(fills;x)} each svars];
    p:![p;();(enlist`year)!enlist`year;svars!{(^;(`.qs.geo.med;x);x)} each svars];
    p:![p;();0b;svars!{(^;0f;x)} each svars];
    / neighbours: CoW's 2016 borders for later years, kept where both states exist that year
    c:src`contiguity;
    if[count c;
        ly:max c`year;
        c:c,raze {[c;ly;sy;y] k:select gwno, other, year:y from c where year=ly;
            k:select from k where ([] gwno; year) in sy; select from k where ([] gwno:other; year) in sy}[c;ly;select gwno, year from src`stateYears] each (ly+1)+til 0|.qs.geo.lastYear-ly];
    vals:(`other`year,svars)#update other:gwno from p;
    nb:ej[`other`year;c;vals];
    nbv:`$"nb_",/:string svars;
    nbt:0!?[nb;();`gwno`year!`gwno`year;(nbv,`nbN`nbConflict)!({(avg;x)} each svars),((count;`i);(sum;(>;`conflict;0)))];
    p:p lj `gwno`year xkey nbt;
    p:update nbN:0f^"f"$nbN, nbConflict:0f^"f"$nbConflict from p;
    / trading partners, weighted by this year's trade
    t:src`trade;
    t:(select gwno, other, year, usd, src from t),select gwno:other, other:gwno, year, usd, src from t;
    t:update w:usd%sum usd by gwno, year from t where usd>0;
    t:select from t where w>0;
    tp:ej[`other`year;t;vals];
    tpv:`$"tp_",/:string svars;
    tpt:0!?[tp;();`gwno`year!`gwno`year;(tpv,`tpN`tpIMF)!({(wsum;`w;x)} each svars),((count;`i);(all;(=;`src;enlist`imf)))];
    p:p lj `gwno`year xkey tpt;
    p:update tpN:0f^"f"$tpN, tpIMF:0f^"f"$tpIMF from p;
    / states with no neighbours or no recorded trade: the year's world median, as for any filled value
    nf:nbv,tpv;
    p:![p;();(enlist`year)!enlist`year;nf!{(^;(`.qs.geo.med;x);x)} each nf];
    p:![p;();0b;nf!{(^;0f;x)} each nf];
    / coups elsewhere in the region over the last 3 years
    r:`region`year xasc select rc:sum 0^coups by region, year from p;
    r:update rc3:msum[3;rc] by region from r;
    p:p lj `region`year xkey select region, year, rc3 from 0!r;
    p:update regionCoups:rc3-msum[3;0^coups] by gwno from p;
    / keep only the panel's columns
    keep:`gwno`year`region,svars,pv,nbv,`nbN`nbConflict`regionCoups,tpv,`tpN`tpIMF,(`$"e_",/:string ev,oe);
    `gwno`year xasc keep#p
 }

/ the panel's file: data/derived/panel (a q binary table), written by experiments/geo_panel.q
.qs.geo.panelFile:{[] hsym `$.qs.geo.derivedDir[],"/panel"}
.qs.geo.panel:{[] f:.qs.geo.panelFile[]; if[()~key f; '"no panel: run q projects/geopolitics/experiments/geo_panel.q"]; get f}

/ The hindsight check (P1.4): plant a large spike in state g's year t+1 source rows (every numeric column of every
/ table, and every pair that includes g), rebuild, and compare. Returns `past`future: the columns whose values changed
/ in any row for year t or earlier (any state), and those that changed in year t+1 rows (to show the spike took).
/ past must be empty: nothing at year t may see year t+1.
.qs.geo.hindsight:{[build;src;g;t]
    a:build src;
    spike:{[g;t;nm;tb]
        if[nm=`stateYears; :tb];
        num:(cols tb) where (lower (0!meta tb)`t) in "jf";
        num:num except `gwno`other`year;
        w:$[`other in cols tb; where (tb[`year]=t+1) and (tb[`gwno]=g) or (tb`other)=g; where (tb[`year]=t+1) and tb[`gwno]=g];
        if[0=count w; :tb];
        {[tb;w;c] @[tb;c;:;@[tb c;w;{?[null x;1f;1000*x+1]}]]}[;w]/[tb;num]
    }[g;t];
    s2:(key src)!spike'[key src;value src];
    b:build s2;
    diff:{[a;b] if[not (count a)=count b; :enlist `rows]; (cols a) where not {[a;b;c] (a c)~b c}[a;b] each cols a};
    `past`future!(diff[select from a where year<=t;select from b where year<=t];
        diff[select from a where year=t+1;select from b where year=t+1])
 }

/ Robust scaling (P1.2), fitted on training years only: each column's median and interquartile range over rows
/ with year <= lastTrain. Returns a dictionary column -> (median; iqr); an iqr of 0 becomes 1 (a constant column,
/ or a 0/1 flag that is nearly always one value, is only centred).
.qs.geo.scaler:{[p;cs;lastTrain]
    t:select from p where year<=lastTrain;
    q:{[v] v:asc v where not null v; n:count v; (v `long$0.25*n-1;med v;v `long$0.75*n-1)};
    cs!{[q;v] r:q v; i:r[2]-r 0; (r 1;$[i>0;i;1f])}[q] each t cs
 }
/ apply a scaler: (v - median) % iqr, for each column it names, capped at +-10 so a few extreme rows (a new state's
/ first-year swings, a hyperinflation) can't dominate a linear fit
.qs.geo.clip:10f
.qs.geo.scale:{[p;sc] ![p;();0b;(key sc)!{[c;s] (|;neg .qs.geo.clip;(&;.qs.geo.clip;(%;(-;c;s 0);s 1)))}'[key sc;value sc]]}

/ ===============================================================================================================
/ P2: the evaluation harness, shared by the baselines (P2) and the models (P3).
/ -
/ A row is a state at year t. Its inputs use the panel through year t; its targets are year t+1: the change in each
/ state variable, and each event. ty (= t+1) is the target year, which places the row in a split.

/ the rolling splits (P-D4): train on target years up to trainEnd (the last 5 of them are validation), test on
/ testStart-testEnd
.qs.geo.splits:([] name:`s1990s`s2000s`s2010s; trainEnd:1989 1999 2009; testStart:1990 2000 2010; testEnd:1999 2009 2025)
/ the first target year used: WDI starts in 1960, and the inputs look back two years
.qs.geo.firstTarget:1963

/ the design table: gwno, year (t), ty, region, the inputs (.qs.geo.inputCols), and the targets:
/   d_<v> next year's change in state variable v; ok_<v> 1 if both years' values were reported (only those are scored)
/   y_<e> next year's event e (null if unknown)
/ Rows need the same state in year t+1. Inputs: the state now (v), its last two changes (l1_<v>, l2_<v>), the pv_
/ flags, the neighbour and partner averages and the counts.
.qs.geo.design:{[p]
    sv0:.qs.geo.stateVars[];
    ev:(cols p) where (cols p) like "e_*";
    byg:(enlist`gwno)!enlist`gwno;
    p:`gwno`year xasc p;
    l1:`$"l1_",/:string sv0; l2:`$"l2_",/:string sv0;
    d:`$"d_",/:string sv0; ok:`$"ok_",/:string sv0; pv:`$"pv_",/:string sv0;
    yv:`$"y_",/:2_'string ev;
    / last two changes (0 where the state has no earlier year)
    p:![p;();byg;l1!{(^;0f;(-;x;(prev;x)))} each sv0];
    p:![p;();byg;l2!{(^;0f;(prev;(-;x;(prev;x))))} each sv0];
    / targets from the next row, if it's the next year
    p:update nxt:(next year)=year+1 by gwno from p;
    p:![p;();byg;d!{(-;(next;x);x)} each sv0];
    p:![p;();byg;ok!{[v;f] (&;(=;1f;f);(=;1f;(next;f)))}'[sv0;pv]];
    p:![p;();byg;yv!{(next;x)} each ev];
    p:select from p where nxt, (year+1)>=.qs.geo.firstTarget;
    p:update ty:year+1 from p;
    (`gwno`year`ty`region,.qs.geo.inputCols[p],d,ok,yv)#p
 }
/ the input columns of a panel or design table
.qs.geo.inputCols:{[p]
    sv0:.qs.geo.stateVars[];
    c:sv0,(`$"l1_",/:string sv0),(`$"l2_",/:string sv0),(`$"pv_",/:string sv0),(`$"nb_",/:string sv0),(`$"tp_",/:string sv0),
        `nbN`nbConflict`regionCoups`tpN`tpIMF;
    c where c in cols p
 }

/ one split of a design table: `train`val`test tables (validation: the last 5 training target years)
.qs.geo.split:{[d;s]
    e:s`trainEnd; a:s`testStart; b:s`testEnd;
    `train`val`test!(select from d where ty<=e-5; select from d where ty within (e-4;e); select from d where ty within (a;b))
 }

/ a matrix (list of rows) of columns cs of table t
.qs.geo.mat:{[t;cs] "f"$flip t cs}

/ ridge regression of every column of Y on X (with an unpenalised intercept): returns (intercept; weights), weights
/ one row per input. lambda is relative to the number of rows.
.qs.geo.ridge:{[X;Y;lambda]
    mx:avg X; my:avg Y;
    Xc:X-\:mx; Yc:Y-\:my;
    k:count first X;
    A:(flip[Xc] mmu Xc)+(lambda*count X)*{x=/:x} til k;
    W:inv[A] mmu flip[Xc] mmu Yc;
    (my-mx mmu W;W)
 }
.qs.geo.ridgePredict:{[m;X] (X mmu m 1)+\:m 0}

/ event scores (P-D7) for probabilities pr against outcomes y (0/1), grouped by year for top-k:
/ brier, logLoss, auc, and topk (of the k highest-risk states each year, the share that had the event)
.qs.geo.eventScores:{[pr;y;yr;k]
    w:where not null y; pr:pr w; y:y w; yr:yr w;
    pc:0.0001|0.9999&pr;
    brier:avg (pr-y) xexp 2;
    ll:neg avg (y*log pc)+(1-y)*log 1-pc;
    / AUC: the chance a random event row outranks a random non-event row (ties count half)
    r:.qs.geo.rank pr; n1:sum y; n0:count[y]-n1;
    auc:$[(n1>0) and n0>0; ((sum r where y=1)-n1*(n1+1)%2)%n1*n0; 0n];
    tk:{[pr;y;yr;k;g] i:where yr=g; j:i k#idesc pr i; avg y j}[pr;y;yr;k] each distinct yr;
    `brier`logLoss`auc`topk!(brier;ll;auc;avg tk)
 }
/ a calibration curve: rows sorted by predicted risk and cut into nb equal bins; each bin's mean prediction against
/ the share that had the event. A calibrated model has the two columns close.
.qs.geo.calibration:{[pr;y;nb]
    w:where not null y; pr:pr w; y:y w; n:count y;
    b:@[n#0;iasc pr;:;floor nb*(til n)%n];
    0!select predicted:avg p, observed:avg o, rows:count i by band from ([] band:b; p:pr; o:"f"$y)
 }
/ ranks from 1, ties given their average rank
.qs.geo.rank:{[v] o:iasc v; r:@[count[v]#0f;o;:;1f+til count v]; g:group v; (avg each r value g)(key g)?v}

/ a logistic model (no hidden layer) or small MLP with the library, trained with early stopping on validation
/ rows. X, Xv are matrices; y, yv vectors of 0/1. Returns the model.
.qs.geo.fitLogistic:{[X;y;Xv;yv;hidden;l2;seed]
    m:.qs.init[count first X;hidden,1;((count hidden)#`tanh),`sigmoid;seed];
    o:`loss`optimiser`lr`epochs`batch`l2`patience`keepBest`verbose`seed!(`bce;`adam;0.003;200;128;l2;10;1b;0;seed);
    (.qs.train[m;`X`Y`Xval`Yval!(X;enlist each "f"$y;Xv;enlist each "f"$yv);o])`model
 }
.qs.geo.predictProb:{[m;X] first each .qs.predict[m;X]}

/ - P3: the world model (the losses that skip missing targets, nmse and nbce, are in the library)
.qs.geo.modelsDir:{[] .qs.geo.dir[],"/models"}

/ targets as matrices (one row per design row): next year's change per state variable, null unless both years
/ were reported; and next year's events, null where unknown
.qs.geo.stateTargets:{[t] flip {[t;v] ?[1f=t `$"ok_",string v;"f"$t `$"d_",string v;0n]}[t] each .qs.geo.stateVars[]}
.qs.geo.eventTargets:{[t;evn] flip "f"$t `$"y_",/:string evn}

/ train one network to configuration c (hidden, act, out, loss and training options) with early stopping
.qs.geo.fitNet:{[X;Y;Xv;Yv;c;seed]
    m:.qs.init[count first X;c[`hidden],count first Y;((count c`hidden)#c`act),c`out;seed];
    o:(`epochs`batch`optimiser`patience`keepBest`verbose!(300;128;`adam;10;1b;0)),(`hidden`act`out _ c),enlist[`seed]!enlist seed;
    (.qs.train[m;`X`Y`Xval`Yval!(X;Y;Xv;Yv);o])`model
 }
/ the same, then trained again from the same start on training and validation rows together, for the number of
/ epochs early stopping chose: the final model sees the most recent years, as the linear baseline does
.qs.geo.fitNetRefit:{[X;Y;Xv;Yv;c;seed]
    m:.qs.init[count first X;c[`hidden],count first Y;((count c`hidden)#c`act),c`out;seed];
    o:(`epochs`batch`optimiser`patience`keepBest`verbose!(300;128;`adam;10;1b;0)),(`hidden`act`out _ c),enlist[`seed]!enlist seed;
    e:1|(.qs.train[m;`X`Y`Xval`Yval!(X;Y;Xv;Yv);o])`bestEpoch;
    (.qs.train[m;`X`Y!(X,Xv;Y,Yv);o,`epochs`patience`keepBest!(e;0N;0b)])`model
 }
/ ridge per target column on the rows where that target is known, penalty lams k for column k (null: predict 0)
.qs.geo.ridgeCols:{[X;Y;lams]
    {[X;Y;lams;k] if[null lams k; :()]; w:where not null y:Y[;k]; .qs.geo.ridge[X w;enlist each y w;lams k]}[X;Y;lams] each til count lams
 }
.qs.geo.ridgeColsPredict:{[ms;X] flip {[X;m] $[count m; first each .qs.geo.ridgePredict[m;X]; count[X]#0f]}[X] each ms}
/ the mean prediction of several models
.qs.geo.ensemble:{[ms;X] avg .qs.predict[;X] each ms}

/ skill against no change per column: 1 - sum (p-a)^2 % sum a^2, over the rows where the target a is known
.qs.geo.skill:{[P;A] {[p;a] w:where not null a; 1-(sum e*e:p[w]-a w)%sum a[w]*a w}'[flip P;flip A]}

/ X (a list of rows) with columns ix shuffled together, by the row order perm
.qs.geo.shuffleCols:{[X;ix;perm] c:flip X; c[ix]:c[ix][;perm]; flip c}

/ a calibration plot as SVG lines: one panel per event, mean prediction (x) against the observed rate (y) per
/ band, one series per model (at most two colours are defined), the diagonal marking perfect calibration.
/ cal has columns event, model, predicted, observed, rows.
.qs.geo.calColours:("#257de0";"#f47230")
.qs.geo.calSvg:{[cal;title]
    evs:distinct cal`event; mds:distinct cal`model;
    pw:210; ph:210; ml:44; mt:76; gap:28; w:ml+(count evs)*pw+gap; h:mt+ph+48;
    f2:{.Q.f[3;x]};
    panel:{[cal;mds;G;f2;i;e]
        pw:G`pw; ph:G`ph; ml:G`ml; mt:G`mt; gap:G`gap;
        c:select from cal where event=e;
        mx:1.05*max c[`predicted],c`observed;
        x0:ml+i*pw+gap;
        sx:{[x0;pw;mx;v] x0+pw*v%mx}[x0;pw;mx]; sy:{[mt;ph;mx;v] mt+ph-ph*v%mx}[mt;ph;mx];
        s:enlist "<rect x='",(string x0),"' y='",(string mt),"' width='",(string pw),"' height='",(string ph),"' fill='none' stroke='#e7e7e7'/>";
        s,:enlist "<line x1='",(string sx 0),"' y1='",(string sy 0),"' x2='",(string sx mx),"' y2='",(string sy mx),"' stroke='#9c9c9c' stroke-width='1' stroke-dasharray='4 4'/>";
        s,:enlist "<text x='",(string x0),"' y='",(string mt-10),"' font-size='13' fill='#1f1f1f'>",(string e),"</text>";
        s,:enlist "<text x='",(string x0+pw),"' y='",(string mt+ph+16),"' font-size='10' fill='#6b6b6b' text-anchor='end'>",(f2 mx),"</text>";
        s,:enlist "<text x='",(string x0-4),"' y='",(string mt+8),"' font-size='10' fill='#6b6b6b' text-anchor='end'>",(f2 mx),"</text>";
        s,:raze {[c;sx;sy;f2;k;md]
            r:`predicted xasc select from c where model=md; col:.qs.geo.calColours k;
            pts:" " sv {[sx;sy;p;o] (string sx p),",",string sy o}[sx;sy]'[r`predicted;r`observed];
            l:enlist "<polyline points='",pts,"' fill='none' stroke='",col,"' stroke-width='2'/>";
            l,{[sx;sy;f2;col;md;p;o;n] "<circle cx='",(string sx p),"' cy='",(string sy o),"' r='4.5' fill='",col,"' stroke='#ffffff' stroke-width='2'><title>",
                (string md),": predicted ",(f2 p),", observed ",(f2 o),", ",(string n)," rows</title></circle>"}[sx;sy;f2;col;md]'[r`predicted;r`observed;r`rows]
          }[c;sx;sy;f2]'[til count mds;mds];
        s
    };
    body:raze panel[cal;mds;`pw`ph`ml`mt`gap!(pw;ph;ml;mt;gap);f2]'[til count evs;evs];
    leg:raze {[ml;k;md] x:ml+k*170; ("<circle cx='",(string x+5),"' cy='36' r='4.5' fill='",(.qs.geo.calColours k),"'/>";
        "<text x='",(string x+14),"' y='40' font-size='12' fill='#1f1f1f'>",(string md),"</text>")}[ml]'[til count mds;mds];
    ("<svg xmlns='http://www.w3.org/2000/svg' width='",(string w),"' height='",(string h),"' font-family='sans-serif'>";
     "<rect width='100%' height='100%' fill='#ffffff'/>";
     "<text x='",(string ml),"' y='18' font-size='15' fill='#1f1f1f'>",title,"</text>"),leg,body,
    enlist["<text x='",(string ml),"' y='",(string h-10),"' font-size='11' fill='#6b6b6b'>x: mean predicted probability per fifth of rows by risk; y: share with the event; dashed: perfect calibration</text>"],
    enlist "</svg>"
 }
