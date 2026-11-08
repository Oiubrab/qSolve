/ Build the country crosswalk, projects/geopolitics/src/states.csv and src/codes.csv.
/ Run from the repository root, after scripts/fetch_geo.sh:  q projects/geopolitics/scripts/build_crosswalk.q
/ Both files are committed. Every decision made by hand is in a table below with its reason, so a rebuild gives the
/ same files; rerun only to change them. The experiment geo_crosswalk.q then reports what still doesn't join.

\l projects/geopolitics/src/geo.q
.qs.geo.home:"projects/geopolitics";
\c 200 250

/ ---------------------------------------------------------------------------------------------------------------
/ States: Gleditsch & Ward's lists (independent states and microstates), every state alive at some time since 1946.
/ G&W end ongoing states on 31 Dec 2017, the list's last update; that becomes "still exists" (null).

gw:.qs.geo.read.gw[];
st:`gwno`start xasc select gwno, gwabb, name, start, end:?[end=2017.12.31;0Nd;end], micro from gw where end>=1946.01.01;

/ ---------------------------------------------------------------------------------------------------------------
/ Correlates of War codes. Each state takes its own G&W number unless listed here.

/ where CoW numbers a state differently
cowX:([] code:`255`679`345`946`970`955`947; gwno:260 678 340 970 971 972 973; note:(
    "CoW: Germany from 1990 (G&W keeps the Federal Republic, 260)";
    "CoW: Yemen from 1990 (G&W keeps the Arab Republic, 678)";
    "CoW: Yugoslavia continues as Serbia from 2006 (G&W starts Serbia, 340)";
    "CoW numbers Kiribati 946 (G&W 970)";
    "CoW 970 is Nauru (G&W 971; G&W 970 is Kiribati)";
    "CoW numbers Tonga 955 (G&W 972)";
    "CoW numbers Tuvalu 947 (G&W 973)"));
/ states that take no CoW code from their own number: the four microstates above, and states CoW doesn't list
cowNone:970 971 972 973 396 397 711;

cw:([] kind:`symbol$(); code:`symbol$(); gwno:`long$(); y0:`long$(); y1:`long$(); note:());
cw,:select kind:`cow, code:`$string gwno, gwno, y0:0N, y1:0N, note:count[i]#enlist "" from (distinct select gwno from st) where not gwno in cowNone;
cw,:select kind:`cow, code, gwno, y0:0N, y1:0N, note from cowX;
/ G&W numbers themselves (UCDP uses them), so every source goes through the same matching
cw,:select kind:`gw, code:`$string gwno, gwno, y0:0N, y1:0N, note:count[i]#enlist "" from distinct select gwno from st;

sy:.qs.geo.stateYears[st;1946;.qs.geo.lastYear];

/ ---------------------------------------------------------------------------------------------------------------
/ ISO3 codes, from Voeten's ideal points (which give both CoW and ISO3 for each country-session), plus the codes some
/ sources use for states without a current ISO3 code. A code naming two states at once must be split by years.

vo:.qs.geo.read.voeten[];
vo:update gwno:.qs.geo.match[cw;sy;`cow;`$string ccode;year] from vo;
if[count bad:select from vo where null gwno;
    -1 "Voeten country-years outside any state (expected: Soviet republics and India in the UN before independence):";
    show select y0:min year, y1:max year, n:count i by ccode, Countryname from bad];
iso:distinct select code:iso3c, gwno from vo where not null gwno;

isoX:([] code:`SUN`YUG`SCG`CSK`DDR`YMD`YAR`OWID_GDR`OWID_GFR`OWID_YAR`OWID_YPR`OWID_DRV`OWID_RVN`OWID_KOS`KOS`XKX`OWID_ZAN`ZAR`ROM`TMP`SRB`DEU`GER`EAT`EAZ`S19;
    gwno:365 345 345 315 265 680 678 265 260 678 680 816 817 347 347 347 511 490 360 860 345 260 260 510 511 713; note:(
    "USSR (ISO 3166-3); G&W continue it as Russia, 365";
    "Yugoslavia (ISO 3166-3)";
    "Serbia and Montenegro, 2003-2006 (ISO 3166-3); G&W 345 until June 2006";
    "Czechoslovakia (ISO 3166-3)";
    "German Democratic Republic (ISO 3166-3)";
    "South Yemen (ISO 3166-3)";
    "North Yemen, as the IMF codes it";
    "Our World in Data: German Democratic Republic";
    "Our World in Data: German Federal Republic";
    "Our World in Data: North Yemen";
    "Our World in Data: South Yemen";
    "Our World in Data: North Vietnam";
    "Our World in Data: South Vietnam";
    "Our World in Data: Kosovo";
    "IMF: Kosovo";
    "World Bank and UN: Kosovo";
    "Our World in Data: Zanzibar (1963-1964)";
    "Zaire (old ISO code)";
    "Romania (old ISO code)";
    "East Timor (old ISO code)";
    "Serbia before 2006, as the World Bank and others report it: Serbia and Montenegro then (G&W 345)";
    "Germany before 1990 is the Federal Republic (G&W 260); before 1945 Germany, 255";
    "UN votes: the Federal Republic of Germany, 1973-1989";
    "UN votes: Tanganyika, 1961-1963";
    "UN votes: Zanzibar, 1963";
    "BACI: 'Other Asia, nes' is Taiwan, as in UN Comtrade"));
iso:distinct iso,select code, gwno from isoX;
/ codes of states that ended stop at their last year, so a partner code reported later for a dissolved state (the
/ IMF's SUN after 1991, say) isn't taken for the continuing state
isoX:update y1:1991 from isoX where code=`SUN;
iso:iso lj `code`gwno xkey select code, gwno, y1, note from isoX;
cw,:select kind:`iso3, code, gwno, y0:0N, y1, note:{$[10h=type x;x;""]} each note from iso;

/ reviewed codes that are not states: aggregates, territories, non-state actors (added from the unmatched report)
\l projects/geopolitics/scripts/crosswalk_ignored.q
cw,:select kind, code, gwno:0N, y0:0N, y1:0N, note from ignored;

/ ---------------------------------------------------------------------------------------------------------------
/ Names, for the sources that only give a country's name (SIPRI, Laeven & Valencia). Every source that gives both a
/ code and a name teaches the crosswalk that name; names are compared after .qs.geo.norm.

harvest:{[cw;sy;k;codes;names;years]
    g:.qs.geo.match[cw;sy;k;codes;years];
    distinct select code:`$.qs.geo.norm each name, gwno from ([] name:names; gwno:g) where not null gwno, 0<count each name
 };
cs:.qs.geo.read.cowStates[];
cs:update year:.qs.geo.lastYear&endyear from cs where endyear>=1946;
nm:select code:`$.qs.geo.norm each name, gwno from st;
nm,:harvest[cw;sy;`cow;`$string cs`ccode;cs`statenme;cs`year];
nm,:harvest[cw;sy;`cow;`$string vo`ccode;vo`Countryname;vo`year];
un:distinct select ms_code, ms_name, year from .qs.geo.read.unVotes[];
nm,:harvest[cw;sy;`iso3;un`ms_code;string un`ms_name;un`year];
wd:distinct select iso3, name, year from .qs.geo.read.wdi["SP.POP.TOTL"];
nm,:harvest[cw;sy;`iso3;wd`iso3;wd`name;wd`year];
ow:distinct select entity, code, year from .qs.geo.read.owid["political-regime";`regime_row_owid;"S"];
nm,:harvest[cw;sy;`iso3;ow`code;ow`entity;ow`year];
bc:.qs.geo.read.baciCountries[];
nm,:harvest[cw;sy;`iso3;bc`country_iso3;string bc`country_name;count[bc]#2020];
pt:.qs.geo.read.coups[];
nm,:harvest[cw;sy;`cow;`$string pt`ccode;pt`country;pt`year];
nm:distinct update note:count[i]#enlist "" from nm;

/ names checked by hand (crosswalk_names.q): names only some sources use, names that would otherwise be ambiguous,
/ and names of non-states (gwno null). A hand-checked name replaces whatever was harvested for it.
\l projects/geopolitics/scripts/crosswalk_names.q
man:select code:`$.qs.geo.norm each name, gwno, note from names;
nm:(select from nm where not code in man`code),man;

/ a harvested name that names two states alive in the same year is ambiguous: drop it, and print it so a hand-checked
/ name can decide
amb:exec distinct code from (select n:count distinct gwno by code, year from ej[`gwno;select code, gwno from nm;sy]) where n>1;
if[count amb; -1 "ambiguous names dropped: ",", " sv string amb];
nm:select from nm where not code in amb;
cw,:select kind:`name, code, gwno, y0:0N, y1:0N, note from nm;

/ ---------------------------------------------------------------------------------------------------------------
/ Write the files, then check that no code names two states in the same year.

cw:`kind`code`gwno xasc distinct cw;
chk:ej[`gwno;select kind, code, gwno from cw where not null gwno;sy];
if[count bad:select from (select n:count distinct gwno by kind, code, year from chk) where n>1;
    -1 "codes naming two states in one year:"; show select y0:min year, y1:max year by kind, code from bad; exit 1];

.qs.geo.src["states.csv"] 0: csv 0: st;
.qs.geo.src["codes.csv"] 0: csv 0: cw;
-1 "wrote src/states.csv (",(string count st)," states) and src/codes.csv (",(string count cw)," rows: ",
    (", " sv {(string x)," ",string y}'[key c;value c:exec count i by kind from cw]),")";
exit 0
