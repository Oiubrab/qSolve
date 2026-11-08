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
