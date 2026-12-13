/ The baselines (plan stage P2): the bar every model must clear, on all three rolling splits.
/   q projects/geopolitics/experiments/geo_baselines.q [-s 4]       needs the panel (experiments/geo_panel.q)
/ State variables (next year's change), scored per variable as skill = 1 - MSE / MSE(no change), on rows where both
/ years were reported:
/   ownMean   the state's average level over the training years
/   ar1       a pooled AR(1): next year's level from this year's, one fit per variable over all states
/   linear    ridge regression on every input (the inputs the network will get), penalty chosen on validation
/ Events (next year's), scored by Brier score, log loss, AUC and top-10 (of the 10 highest-risk states each test
/ year, the share that had the event):
/   base      the training base rate
/   recent10  the training rate given whether the state had the event in the last 10 years
/   ownRate   the state's own training rate, shrunk toward the base rate (5 pseudo-years)
/   pitf      a logistic model on PITF-style variables: regime type, infant mortality relative to the year's world
/             median, and whether a neighbour has an armed conflict (state-led discrimination isn't in our data)
/   logistic  a logistic model on every input, early-stopped on validation
/ Writes results/baselines.txt and results/baselines_<split>.csv.

.gb.root:{$[count x;x;"."]} "/" sv -4_ "/" vs string .z.f;
{system "l ",.gb.root,"/",x} each ("src/defineEquation.q";"projects/geopolitics/src/geo.q");
.qs.geo.home:.gb.root,"/projects/geopolitics";
system "c 300 250";

.gb.lines:();
.gb.out:{[s] -1 s; .gb.lines,:enlist s;};
.gb.show:{[t] .gb.out each "\n" vs .Q.s t;};
.gb.r:{[k;v] (10 xexp neg k)*`long$v*10 xexp k};

p:.qs.geo.panel[];
ev:(cols p) where (cols p) like "e_*";
evn:`$2_'string ev;
/ events in the last 10 years (through year t), for recent10
p:![p;();(enlist`gwno)!enlist`gwno;(`$"h_",/:string evn)!{(msum;10;(0^;x))} each ev];
d:.qs.geo.design p;
d:d lj `gwno`year xkey (`gwno`year,`$"h_",/:string evn)#p;
/ the PITF inputs
d:update infRel:infantMort-.qs.geo.med infantMort by year from d;
d:update r1:"f"$regime=1, r2:"f"$regime=2, r3:"f"$regime=3, nbWar:"f"$nbConflict>0 from d;
pitfCols:`r1`r2`r3`infRel`nbWar;
inCols:.qs.geo.inputCols d;
sv0:.qs.geo.stateVars[];

.gb.out "Baselines report, ",string .z.d;
.gb.out (string count d)," rows (state-years with a next year), target years ",(string min d`ty),"-",(string max d`ty),
    "; ",(string count inCols)," inputs";
.gb.out "";

/ state-variable baselines on one split: a table, one row per variable
.gb.state:{[d;inCols;s]
    sp:.qs.geo.split[d;s];
    tr:sp[`train],sp`val;                                       / the training years, validation included
    sc:.qs.geo.scaler[tr;inCols;s`trainEnd];
    {[sp;tr;inCols;sc;v]
        dv:`$"d_",string v; okv:`$"ok_",string v;
        f:{[okv;t] ?[t;enlist (=;okv;1b);0b;()]}[okv];
        trv:f tr; tev:f sp`test; trn:f sp`train; vav:f sp`val;
        y:tev dv; mse0:avg y*y;
        / too few reported training rows (government debt before the 1990s, say): not scored
        if[(50>count trn) or (20>count vav) or 20>count tev;
            :`variable`testRows`ownMean`ar1`linear`lambda!(v;count y;0n;0n;0n;0n)];
        sk:{[mse0;y;pr] 1-(avg (pr-y) xexp 2)%mse0}[mse0;y];
        / own mean
        om:exec avg v by gwno from ?[trv;();0b;`gwno`v!(`gwno;v)];
        gm:avg trv v;
        lvl:(gm^om tev`gwno);
        ownMean:sk lvl-tev v;
        / pooled AR(1): regress the change on the level
        b:.qs.geo.ridge[enlist each trv v;enlist each trv dv;0f];
        ar1:sk first each .qs.geo.ridgePredict[b;enlist each tev v];
        / ridge on all inputs: penalty chosen on validation, then refit on all training years
        Xs:{[sc;inCols;t] .qs.geo.mat[.qs.geo.scale[t;sc];inCols]}[sc;inCols];
        lam:0.001 0.01 0.1 1 10 100 1000;
        vls:{[Xs;trn;vav;dv;l] m:.qs.geo.ridge[Xs trn;enlist each trn dv;l]; e:(first each .qs.geo.ridgePredict[m;Xs vav])-vav dv; avg e*e}[Xs;trn;vav;dv] each lam;
        l:lam first iasc vls;
        m:.qs.geo.ridge[Xs trv;enlist each trv dv;l];
        lin:sk first each .qs.geo.ridgePredict[m;Xs tev];
        `variable`testRows`ownMean`ar1`linear`lambda!(v;count y;ownMean;ar1;lin;l)
    }[sp;tr;inCols;sc] each .qs.geo.stateVars[]
 };

/ event baselines on one split: one row per event and baseline
.gb.events:{[d;inCols;pitfCols;evn;s]
    sp:.qs.geo.split[d;s]; sp[`name]:s`name;
    tr:sp[`train],sp`val;
    sc:.qs.geo.scaler[tr;inCols;s`trainEnd];
    scp:.qs.geo.scaler[tr;pitfCols;s`trainEnd];
    raze {[sp;tr;inCols;pitfCols;sc;scp;e]
        yv:`$"y_",string e; hv:`$"h_",string e;
        f:{[yv;t] ?[t;enlist (not;(null;yv));0b;()]}[yv];
        trv:f tr; tev:f sp`test; trn:f sp`train; vav:f sp`val;
        if[(0=count tev) or 0=sum trv yv; :()];
        y:tev yv; yr:tev`ty;
        base:avg trv yv;
        h:(trv hv)>0; ty0:trv yv; rh:(avg ty0 where not h;avg ty0 where h);
        recent:rh "j"$(tev hv)>0;
        own:exec ((sum y1)+5*base)%5+count y1 by gwno from ?[trv;();0b;`gwno`y1!(`gwno;yv)];
        ownp:base^own tev`gwno;
        Xs:{[sc;c;t] .qs.geo.mat[.qs.geo.scale[t;sc];c]};
        mp:.qs.geo.fitLogistic[Xs[scp;pitfCols;trn];trn yv;Xs[scp;pitfCols;vav];vav yv;();0f;42];
        pitf:.qs.geo.predictProb[mp;Xs[scp;pitfCols;tev]];
        ml:.qs.geo.fitLogistic[Xs[sc;inCols;trn];trn yv;Xs[sc;inCols;vav];vav yv;();1e-4;42];
        lg:.qs.geo.predictProb[ml;Xs[sc;inCols;tev]];
        pr:`base`recent10`ownRate`pitf`logistic!(count[y]#base;recent;ownp;pitf;lg);
        .gb.cal,:raze {[s;e;y;b;p] update split:s, event:e, baseline:b from .qs.geo.calibration[p;y;5]}[sp`name;e;y]'[`pitf`logistic`ownRate;pr`pitf`logistic`ownRate];
        {[e;y;yr;n;b;pr] (`event`baseline`testRows`events`rate!(e;b;count y;"j"$sum y;avg y)),.qs.geo.eventScores[pr;y;yr;10]}[e;y;yr;count y]'[key pr;value pr]
    }[sp;tr;inCols;pitfCols;sc;scp] each evn
 };

.gb.cal:();
res:{[d;inCols;pitfCols;evn;s]
    .gb.out "== split ",(string s`name),": train target years ",(string .qs.geo.firstTarget),"-",(string s`trainEnd),
        " (validation ",(string s[`trainEnd]-4),"-",(string s`trainEnd),"), test ",(string s`testStart),"-",string s`testEnd;
    st:.gb.state[d;inCols;s];
    .gb.out "State variables: skill against no change (1 - MSE/MSE0; above 0 beats it):";
    .gb.show update ownMean:.gb.r[3] ownMean, ar1:.gb.r[3] ar1, linear:.gb.r[3] linear from st;
    .gb.out "variables where the linear model beats no change: ",(string sum st[`linear]>0)," of ",string count st;
    et:.gb.events[d;inCols;pitfCols;evn;s];
    .gb.out "";
    .gb.out "Events (next year): Brier, log loss, AUC, top-10 share per year:";
    .gb.show update rate:.gb.r[4] rate, brier:.gb.r[4] brier, logLoss:.gb.r[4] logLoss, auc:.gb.r[3] auc, topk:.gb.r[2] topk from et;
    .gb.out "";
    (hsym `$.qs.geo.resultsDir[],"/baselines_state_",(string s`name),".csv") 0: csv 0: st;
    (hsym `$.qs.geo.resultsDir[],"/baselines_events_",(string s`name),".csv") 0: csv 0: et;
    `split`state`events!(s`name;st;et)
 }[d;inCols;pitfCols;evn] each .qs.geo.splits;

(hsym `$.qs.geo.resultsDir[],"/baselines_calibration.csv") 0: csv 0: `split`event`baseline`band xcols .gb.cal;
(hsym `$.qs.geo.resultsDir[],"/baselines.txt") 0: .gb.lines;
-1 "wrote ",.qs.geo.resultsDir[],"/baselines.txt";
exit 0
