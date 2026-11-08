/ The crosswalk report (plan item P0.2): every source's country-years run through src/codes.csv.
/   q projects/geopolitics/experiments/geo_crosswalk.q        needs scripts/fetch_geo.sh, then the crosswalk built
/ For each source: how many country-years join a state, how many are reviewed non-states ("ignored"), how many name a
/ known country in a year its state doesn't own ("notstate", a colony before independence, say), and how many have a
/ code the crosswalk doesn't know ("nocode", which must be empty once reviewed). Details go to
/ results/crosswalk_report.txt.

.cx.root:{$[count x;x;"."]} "/" sv -4_ "/" vs string .z.f;
system "l ",.cx.root,"/projects/geopolitics/src/geo.q";
.qs.geo.home:.cx.root,"/projects/geopolitics";
system "c 300 250";

st:.qs.geo.states[]; cw:.qs.geo.codes[]; sy:.qs.geo.stateYears[st;1946;.qs.geo.lastYear];

/ each source as (kind; codes; years), country-years only (distinct), from 1946 on
.cx.src:()!();
.cx.add:{[nm;k;codes;years] w:where years>=1946; t:distinct ([] code:codes w; year:"j"$years w); .cx.src[nm]:(k;t`code;t`year);};

wdi:raze {[i] select iso3, year from .qs.geo.read.wdi[i] where not null val} each
    ("NY.GDP.PCAP.KD";"NY.GDP.MKTP.KD.ZG";"NY.GDP.MKTP.CD";"FP.CPI.TOTL.ZG";"NY.GDP.DEFL.KD.ZG";"NE.TRD.GNFS.ZS";
     "GC.DOD.TOTL.GD.ZS";"DT.DOD.DECT.GN.ZS";"SP.POP.TOTL";"SP.POP.GROW";"SP.URB.TOTL.IN.ZS";"SP.DYN.IMRT.IN";
     "SP.DYN.LE00.IN";"MS.MIL.XPND.GD.ZS");
.cx.add[`wdi;`iso3;wdi`iso3;wdi`year];
ow:raze {[s;c] select entity, code, year from .qs.geo.read.owid[s;c;"*"]}'[
    ("political-regime";"electoral-democracy-index";"liberal-democracy-index");`regime_row_owid`electdem_vdem__estimate_best`libdem_vdem__estimate_best];
.cx.add[`owid;`iso3;exec code from ow where not null code;exec year from ow where not null code];
.cx.add[`owid_names;`name;exec `$.qs.geo.norm each entity from ow where null code;exec year from ow where null code];
im:raze {[f] t:.qs.geo.read.imf f; distinct (select code:reporter, year from t),select code:partner, year from t} each `XG_FOB_USD`MG_CIF_USD;
.cx.add[`imf;`iso3;im`code;im`year];
vo:.qs.geo.read.voeten[]; .cx.add[`voeten;`cow;`$string vo`ccode;vo`year];
un:distinct select ms_code, year from .qs.geo.read.unVotes[]; .cx.add[`unvotes;`iso3;un`ms_code;un`year];
pt:.qs.geo.read.coups[]; .cx.add[`coups;`cow;`$string pt`ccode;pt`year];
uc:.qs.geo.read.ucdp[];
ucg:ungroup select year, g:{`$trim each "," vs x} each gwno_loc from uc; .cx.add[`ucdp_location;`gw;ucg`g;ucg`year];
uca:ungroup select year, g:{`$trim each "," vs x} each gwno_a from uc; .cx.add[`ucdp_side_a;`gw;uca`g;uca`year];
mx:.qs.geo.read.milex["Share_of_GDP"]; .cx.add[`sipri_milex;`name;`$.qs.geo.norm each mx`name;mx`year];
ar:.qs.geo.read.arms[];
ar:update dy:{r:"J"$" " vs ssr[ssr[x;";";" "];"?";""]; r where not null r} each deliveries from ar;
ar:update dy:?[0=count each dy;enlist each orderYear;dy] from ar;
arr:ungroup select name:`$.qs.geo.norm each recipient, year:dy from ar;
ars:ungroup select name:`$.qs.geo.norm each supplier, year:dy from ar;
.cx.add[`sipri_arms;`name;arr[`name],ars`name;arr[`year],ars`year];
cr:.qs.geo.read.crises[]; .cx.add[`crises;`name;`$.qs.geo.norm each cr`name;cr`year];
nmc:.qs.geo.read.nmc[]; .cx.add[`cow_nmc;`cow;`$string nmc`ccode;nmc`year];
ct:.qs.geo.read.contiguity[]; .cx.add[`cow_contiguity;`cow;`$string ct`state1no;ct`year];
al:.qs.geo.read.cowAlliances[]; .cx.add[`cow_alliances;`cow;`$string al`ccode;al`year];
at:.qs.geo.read.atop[]; .cx.add[`atop;`cow;`$string at`stateA;at`year];
/ BACI: only its country list is checked here (its flows are read in P1.3); a code passes if it joins in any year
bc:.qs.geo.read.baciCountries[];
bcy:raze {[c;y] ([] code:c; year:count[c]#y)}[bc`country_iso3] each 1995+til 30;
.cx.add[`baci_codes;`iso3;bcy`code;bcy`year];

/ the report
.cx.lines:();
.cx.out:{[s] -1 s; .cx.lines,:enlist s;};
.cx.summary:([] source:`symbol$(); kind:`symbol$(); countryYears:`long$(); joined:`long$(); ignored:`long$(); notstate:`long$(); nocode:`long$());
.cx.detail:()!();
{[nm]
    k:.cx.src[nm] 0; c:.cx.src[nm] 1; y:.cx.src[nm] 2;
    u:.qs.geo.unmatched[cw;sy;k;c;y];
    if[nm=`baci_codes; u:select from u where not code in exec distinct code from ([] code:c; g:.qs.geo.match[cw;sy;k;c;y]) where not null g];
    s:{[u;w] "j"$exec sum rows from u where why=w}[u];
    `.cx.summary upsert (nm;k;count c;count[c]-sum s each `ignored`notstate`nocode;s`ignored;s`notstate;s`nocode);
    .cx.detail[nm]:u;
 } each key .cx.src;

.cx.out "Crosswalk report, ",string .z.d;
.cx.out "";
.cx.out each "\n" vs .Q.s .cx.summary;
{[nm] u:.cx.detail nm;
    if[count n:select from u where why in `nocode`notstate;
        .cx.out "== ",string nm;
        .cx.out each "\n" vs .Q.s select code, why, y0, y1, rows from n]} each key .cx.detail;
.cx.out "ignored codes per source: ",", " sv {[nm] (string nm),": ",string count select from .cx.detail[nm] where why=`ignored} each key .cx.detail;
f:hsym `$.qs.geo.resultsDir[],"/crosswalk_report.txt";
system "mkdir -p ",.qs.geo.resultsDir[];
f 0: .cx.lines;
-1 "wrote ",1_string f;
exit 0
