/ Build the country-year panel (plan stage P1) and report on it.
/   q projects/geopolitics/experiments/geo_panel.q       needs fetch_geo.sh, then scripts/baci_dyads.q
/ Writes data/derived/panel (the panel, a q table) and results/panel_report.txt:
/   - coverage: the share of each state variable that was reported, not filled, per decade
/   - events per decade (P1.5)
/   - BACI against IMF trade where both exist (P-Q3): how alike each state's partner weights are, and the join year
/   - the hindsight check (P1.4) on real data, for several states and years
/   - which optional sources were present

.gp.root:{$[count x;x;"."]} "/" sv -4_ "/" vs string .z.f;
system "l ",.gp.root,"/projects/geopolitics/src/geo.q";
.qs.geo.home:.gp.root,"/projects/geopolitics";
system "c 300 250";

.gp.lines:();
.gp.out:{[s] -1 s; .gp.lines,:enlist s;};
.gp.show:{[t] .gp.out each "\n" vs .Q.s t;};

t0:.z.p;
src:.qs.geo.sources[];
t1:.z.p;
p:.qs.geo.build src;
t2:.z.p;
system "mkdir -p '",.qs.geo.derivedDir[],"'";
.qs.geo.panelFile[] set p;

.gp.out "Panel report, ",string .z.d;
.gp.out "loading ",(string `int$(t1-t0)%1e9)," s, building ",(string `int$(t2-t1)%1e9)," s: ",(string count p)," state-years, ",
    (string count cols p)," columns, ",(string count distinct p`gwno)," states, ",(string min p`year),"-",string max p`year;
.gp.out "optional sources present: ",-3!.qs.geo.optional[];
.gp.out "";

/ coverage: share reported per decade
sv0:.qs.geo.stateVars[];
p:update decade:10*year div 10 from p;
cvg:{[p;v] c:`$"pv_",string v; r:?[p;();(enlist`decade)!enlist`decade;(enlist v)!enlist (avg;c)]; r}[p] each sv0;
cvg:(uj/) cvg;
.gp.out "Share of each state variable reported (not filled), by decade:";
.gp.show `decade xasc 0!{[c] flip (key flip c)!{0.01*`long$100*x} each value flip c} 0!cvg;
.gp.out "";

/ events per decade
ev:(cols p) where (cols p) like "e_*";
evc:0!?[p;();(enlist`decade)!enlist`decade;ev!{(sum;(0^;x))} each ev];
.gp.out "Events per decade (country-years with the event):";
.gp.show evc;
.gp.out "totals: ",", " sv {[p;e] (string e)," ",string sum 0^p e}[p] each ev;
.gp.out "";

/ checks against the sources' own counts
co:.qs.geo.read.coups[];
.gp.out "coups: ",(string count co)," attempts in Powell & Thyne; ",(string count select from co where year<=.qs.geo.lastYear),
    " to ",(string .qs.geo.lastYear),"; the panel has ",(string `long$sum p`e_coup)," country-years with one (several attempts in one year count once)";
/ conflict onsets against UCDP's own episodes: each conflict episode has a start date (start_date2); the panel counts
/ an onset per state where a conflict starts or returns after two quiet years, so interstate conflicts count once per
/ location and episodes with short gaps don't count again
u:.qs.geo.read.ucdp[];
epi:select episodes:count i by decade:10*(`year$start_date2) div 10 from distinct select conflict_id, start_date2 from u;
ons:select onsets:sum e_onset by decade from p;
.gp.out "conflict onsets in the panel against UCDP episode starts, by decade:";
.gp.show 0!ons lj epi;
.gp.out "";

/ BACI against IMF where both have the pair (P-Q3)
cw:.qs.geo.codes[]; sy:src`stateYears;
ba:.qs.geo.load.baciTrade[cw;sy]; im:.qs.geo.load.imfTrade[cw;sy];
both:{(select gwno, other, year, usd from x),select gwno:other, other:gwno, year, usd from x};
ba:both ba; im:both im;
ba:update w:usd%sum usd by gwno, year from ba; im:update w:usd%sum usd by gwno, year from im;
o:select from (select gwno, other, year, wb:w from ba) uj select gwno, other, year, wi:w from im where year>=1995;
o:0!select wb:sum 0^wb, wi:sum 0^wi by gwno, other, year from o;
o:select from o where (([] gwno; year) in distinct select gwno, year from ba), ([] gwno; year) in distinct select gwno, year from im;
r:0!select c:wb cor wi, top:(first idesc wb)=first idesc wi by gwno, year from o;
ry:0!select states:count i, medianCor:med c, topSame:avg top by year from r;
.gp.out "BACI against IMF partner weights, per state and year where both exist: the correlation of the weights over all";
.gp.out "partners, and how often the largest partner is the same:";
.gp.show select from ry where year in 1995 2000 2005 2010 2015 2020 2024;
.gp.out "over all years: median correlation ",(string .01*`long$100*med r`c),", largest partner the same ",(string `long$100*avg r`top),"%";
/ the join year: each state's total trade, 1994 (IMF) to 1995 (BACI), against the change from 1993 to 1994 (IMF only)
tot:{[t] 0!select usd:sum usd by gwno, year from t};
ti:tot im; tb:tot ba;
ch:{[a;b] j:ej[`gwno;select gwno, a1:usd from a;select gwno, b1:usd from b]; med abs log j[`b1]%j`a1};
.gp.out "median absolute log change in a state's total trade: 1993->1994 (IMF) ",(string .001*`long$1000*ch[select from ti where year=1993;select from ti where year=1994]),
    "; 1994 IMF -> 1995 BACI ",(string .001*`long$1000*ch[select from ti where year=1994;select from tb where year=1995]),
    "; 1995 IMF -> 1995 BACI ",(string .001*`long$1000*ch[select from ti where year=1995;select from tb where year=1995]);
.gp.out "";

/ the hindsight check on real data
.gp.out "Hindsight check (P1.4): a spike in one state's year t+1 rows, then a rebuild; columns changed at year <= t:";
cases:((2;1990);(365;1991);(625;2010);(490;1997);(700;2000);(260;2016));
{[src;c] h:.qs.geo.hindsight[.qs.geo.build;src;c 0;c 1];
    .gp.out "  state ",(string c 0),", t=",(string c 1),": ",$[count h`past;"CHANGED ",-3!h`past;"none"],
        " (",(string count h`future)," columns changed at t+1, so the spike took)"}[src] each cases;
/ and a deliberate one-year leak, which must be caught: WDI rows read one year early
leaky:{[src] .qs.geo.build @[src;`wdi;{update year:year-1 from x}]};
h:.qs.geo.hindsight[leaky;src;2;1990];
.gp.out "  with a deliberate leak (WDI one year early), state 2, t=1990: ",$[count h`past;"caught: ",-3!h`past;"NOT CAUGHT"];
.gp.out "";

f:hsym `$.qs.geo.resultsDir[],"/panel_report.txt";
system "mkdir -p '",.qs.geo.resultsDir[],"'";
f 0: .gp.lines;
-1 "wrote ",(1_string f)," and ",1_string .qs.geo.panelFile[];
exit 0
