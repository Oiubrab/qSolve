/ P3: the world model, run on the three rolling splits.
/   P3.1 state model: an MLP from the 137 inputs (state, last two changes, reported flags, neighbour and partner
/        averages) to next year's change in all 22 state variables, so "no change" is the zero output. Targets are
/        divided by their training root-mean-square, so the loss weighs each variable by how hard "no change" finds
/        it, the same weighting as the skill score. Missing targets are skipped (loss nmse).
/   P3.2 event model: the same inputs plus the state model's predicted changes, to one sigmoid per event (nbce).
/   P3.3 what they use: each input group shuffled on the test years, 5 times, and the drop in score.
/ Each model: grid search on the validation years (the last 5 training years), then the best configuration
/ trained from 5 seeds and averaged.
/ Run from the repository root after geo_panel.q and geo_baselines.q:  q projects/geopolitics/experiments/geo_world.q -s 4
/ Writes results/world.txt, world_state_<split>.csv, world_events_<split>.csv, world_importance.csv,
/ world_calibration.csv, world_calibration_<split>.svg, and the models in models/.

.gw.root:{$[count x;x;"."]} "/" sv -4_ "/" vs string .z.f;
{system "l ",.gw.root,"/",x} each ("src/defineEquation.q";"projects/geopolitics/src/geo.q");
.qs.geo.home:.gw.root,"/projects/geopolitics";
system "c 300 250";

.gw.lines:();
.gw.out:{[s] -1 s; .gw.lines,:enlist s;};
.gw.show:{[t] .gw.out each "\n" vs .Q.s t;};
.gw.r:{[k;v] (10 xexp neg k)*`long$v*10 xexp k};
.gw.seeds:1 2 3 4 5;
.gw.reps:5;

p:.qs.geo.panel[];
evn:`$2_'string (cols p) where (cols p) like "e_*";
d:.qs.geo.design p;
ic:.qs.geo.inputCols d;
sv0:.qs.geo.stateVars[];
groups:`own`changes`reported`neighbours`partners!(
    sv0;
    (`$"l1_",/:string sv0),`$"l2_",/:string sv0;
    `$"pv_",/:string sv0;
    (`$"nb_",/:string sv0),`nbN`nbConflict`regionCoups;
    (`$"tp_",/:string sv0),`tpN`tpIMF);
groups:{x where x in y}[;ic] each groups;

/ the grids
stateSpace:`hidden`act`dropout`l2!((enlist 32;enlist 64;enlist 128;64 64;128 64);`tanh`relu;0.1 0.3 0.5;1e-4 1e-3 1e-2);
stateBase:`out`loss`optimiser`lr`epochs`batch`patience`keepBest`verbose!(`linear;`nmse;`adam;0.001;300;128;10;1b;0);
eventSpace:`hidden`act`dropout`l2!((enlist 16;enlist 32;enlist 64;32 16);`tanh`relu;0.3 0.5;1e-4 1e-3 1e-2);
eventBase:`out`loss`optimiser`lr`epochs`batch`patience`keepBest`verbose!(`sigmoid;`nbce;`adam;0.001;300;128;10;1b;0);
cfgKeys:`hidden`act`dropout`l2;
/ GW_QUICK=1: tiny grids, one seed, one shuffle, a single split; to check the script runs, not for results
.gw.quick:not ""~getenv`GW_QUICK;
if[.gw.quick;
    stateSpace:`hidden`act`dropout`l2!(enlist enlist 16;enlist`tanh;enlist 0.3;enlist 1e-3);
    eventSpace:`hidden`act`dropout`l2!(enlist enlist 8;enlist`tanh;enlist 0.3;enlist 1e-3);
    .gw.seeds:enlist 1; .gw.reps:1];

.gw.out "World model report, ",string .z.d;
.gw.out (string count d)," rows, ",(string count ic)," inputs, ",(string count sv0)," state variables, events: ",", " sv string evn;
.gw.out "state grid: ",(string count .qs.grid[stateSpace;0N])," configurations; event grid: ",(string count .qs.grid[eventSpace;0N]),
    "; best of each trained from ",(string count .gw.seeds)," seeds and averaged";
.gw.out "";

.gw.cal:();
.gw.imp:();

/ scores of every event column
.gw.evs:{[P;E;yr] {[P;E;yr;k] .qs.geo.eventScores[P[;k];E[;k];yr;10]}[P;E;yr] each til count first E}
/ one shuffle of input group ix (indices into the inputs, or past them for the state model's predicted changes)
/ returns (mean state skill; event scores)
.gw.shuffleOnce:{[cx;gn;ix;rep]
    system "S ",string 100+rep; perm:neg[n]?n:count cx`Xt;
    if[gn=`stateModel;
        Xe:.qs.geo.shuffleCols[cx[`Ex] cx`Xt;ix;perm];
        :(0n;.gw.evs[.qs.geo.ensemble[cx`me;Xe];cx`Et;cx`yr])];
    X2:.qs.geo.shuffleCols[cx`Xt;ix;perm];
    (avg .qs.geo.skill[cx[`stP] X2;cx`Yt];.gw.evs[cx[`evP] X2;cx`Et;cx`yr])
 }
/ the drop in scores when group gn is shuffled, over .gw.reps shuffles
.gw.group:{[cx;gn;ix]
    r:.gw.shuffleOnce[cx;gn;ix] each til .gw.reps;
    eb:cx`evBase;
    sd:cx[`stBase]-r[;0];
    ea:{[eb;x] avg (eb`auc)-x`auc}[eb] each r[;1];
    el:{[eb;x] avg (x`logLoss)-eb`logLoss}[eb] each r[;1];
    perEv:avg {[eb;x] (eb`auc)-x`auc}[eb] each r[;1];
    ([] split:3#cx`name; inputs:3#gn; model:`state`events`events; score:`meanSkill`meanAuc`meanLogLoss;
        drop:(avg sd;avg ea;avg el); sd:(dev sd;dev ea;dev el)),
    ([] split:cx`name; inputs:gn; model:`events; score:`$"auc_",/:string evn; drop:perEv; sd:count[evn]#0n)
 }

/ one state model: grid search on validation, then the best configuration from each seed, refit on all training
/ years. Y is the target (the change, or for the hybrid the linear model's error); L0 and L1 are the linear parts
/ fit on training and on all training years (empty for the network alone). Targets are divided by their rms.
/ Returns the models, the prediction function (raw units) and the mean validation skill of a seed-1 model.
.gw.stateNet:{[X;Y;Xv;Yv;L0;L1;nm]
    rms:{w:x where not null x; sqrt avg w*w} each flip Y;
    g:.qs.search[`X`Y`Xval`Yval!(X;Y%\:rms;Xv;Yv%\:rms);stateSpace;stateBase;0N];
    c:stateBase,cfgKeys#first g;
    .gw.out nm," state model: best of ",(string count g),": ",(.Q.s1 cfgKeys#first g),", validation loss ",
        (string .gw.r[3] first g`valLoss)," (zero output: ",(string .gw.r[3] .qs.loss.v[`nmse][Yv*0;Yv%\:rms]),")";
    lin0:$[count L0; .qs.geo.ridgeColsPredict[L0]; {[X] (count[X];count sv0)#0f}];
    lin1:$[count L1; .qs.geo.ridgeColsPredict[L1]; {[X] (count[X];count sv0)#0f}];
    m1:.qs.geo.fitNet[X;Y%\:rms;Xv;Yv%\:rms;c;1];
    Ytrue:Yv+lin0 Xv;
    vsk:avg .qs.geo.skill[(lin0 Xv)+rms*/:.qs.predict[m1;Xv];Ytrue];
    ms:.qs.geo.fitNetRefit[X;Y%\:rms;Xv;Yv%\:rms;c] each .gw.seeds;
    `models`predict`valSkill`config!(ms;{[ms;rms;lin1;X] (lin1 X)+rms*/:.qs.geo.ensemble[ms;X]}[ms;rms;lin1];vsk;c)
 }

run:{[s]
    t0:.z.p;
    .gw.out "== split ",(string s`name),": train target years ",(string .qs.geo.firstTarget),"-",(string s`trainEnd),
        " (validation ",(string s[`trainEnd]-4),"-",(string s`trainEnd),"), test ",(string s`testStart),"-",string s`testEnd;
    sp:.qs.geo.split[d;s];
    sc:.qs.geo.scaler[sp[`train],sp`val;ic;s`trainEnd];
    Xs:{[sc;t] .qs.geo.mat[.qs.geo.scale[t;sc];ic]}[sc];
    X:Xs sp`train; Xv:Xs sp`val; Xt:Xs sp`test;
    Y:.qs.geo.stateTargets sp`train; Yv:.qs.geo.stateTargets sp`val; Yt:.qs.geo.stateTargets sp`test;
    rms:{w:x where not null x; sqrt avg w*w} each flip Y;

    / P3.1 the state model, two ways: a network alone, and a hybrid (the P2 linear model, same penalties, plus a
    / network trained on what it gets wrong). Both are refit on all training years; the event model gets the one
    / with the better validation skill.
    bl:("SJFFFF";enlist ",") 0: hsym `$.qs.geo.resultsDir[],"/baselines_state_",(string s`name),".csv";
    L0:.qs.geo.ridgeCols[X;Y;bl`lambda];
    L1:.qs.geo.ridgeCols[X,Xv;Y,Yv;bl`lambda];
    R:Y-.qs.geo.ridgeColsPredict[L0;X]; Rv:Yv-.qs.geo.ridgeColsPredict[L0;Xv];
    vn:.gw.stateNet[X;Y;Xv;Yv;0#L0;0#L1;"network"];
    vh:.gw.stateNet[X;R;Xv;Rv;L0;L1;"hybrid"];
    stP:$[vh[`valSkill]>vn`valSkill; vh`predict; vn`predict];
    pick:$[vh[`valSkill]>vn`valSkill;`hybrid;`network];
    ms:$[pick=`hybrid;vh`models;vn`models];
    sk:.qs.geo.skill[stP Xt;Yt];
    st:([] variable:sv0; testRows:{sum not null x} each flip Yt; network:.qs.geo.skill[vn[`predict] Xt;Yt];
        hybrid:.qs.geo.skill[vh[`predict] Xt;Yt]; linear:bl`linear; ar1:bl`ar1);
    st:update best:{[a;b;c;d] `network`hybrid`linear`ar1 first idesc 0f^(a;b;c;d)}'[network;hybrid;linear;ar1] from st;
    .gw.show update network:.gw.r[3] network, hybrid:.gw.r[3] hybrid, linear:.gw.r[3] linear, ar1:.gw.r[3] ar1 from st;
    .gw.out "beats no change: network ",(string sum 0<st`network),", hybrid ",(string sum 0<st`hybrid)," of ",(string count st),
        "; beats the linear model: network ",(string sum st[`network]>st`linear),", hybrid ",(string sum st[`hybrid]>st`linear);
    .gw.out "the hybrid beats the linear model on: ",", " sv string exec variable from st where hybrid>linear;
    .gw.out "event model uses the ",(string pick)," state model (validation skill: network ",(string .gw.r[3] vn`valSkill),
        ", hybrid ",(string .gw.r[3] vh`valSkill),")";
    .gw.out "";

    / P3.2 the event model: inputs plus the state model's predicted changes (in rms units)
    Ex:{[stP;rms;X] X,'stP[X]%\:rms}[stP;rms];
    E:.qs.geo.eventTargets[sp`train;evn]; Ev:.qs.geo.eventTargets[sp`val;evn]; Et:.qs.geo.eventTargets[sp`test;evn];
    g2:.qs.search[`X`Y`Xval`Yval!(Ex X;E;Ex Xv;Ev);eventSpace;eventBase;0N];
    c2:eventBase,cfgKeys#first g2;
    .gw.out "event model: best of ",(string count g2),": ",(.Q.s1 cfgKeys#first g2),", validation loss ",string .gw.r[4] first g2`valLoss;
    me:.qs.geo.fitNetRefit[Ex X;E;Ex Xv;Ev;c2] each .gw.seeds;
    evP:{[me;Ex;X] .qs.geo.ensemble[me;Ex X]}[me;Ex];
    Pt:evP Xt;
    yr:sp[`test]`ty;
    et:{[Pt;Et;yr;evn;k] (enlist[`event]!enlist evn k),.qs.geo.eventScores[Pt[;k];Et[;k];yr;10]}[Pt;Et;yr;evn] each til count evn;
    be:("SSJJFFFFF";enlist ",") 0: hsym `$.qs.geo.resultsDir[],"/baselines_events_",(string s`name),".csv";
    best:select bestBrier:min brier, bestLogLoss:min logLoss, bestAuc:max auc, bestTopk:max topk by event from be where baseline<>`base;
    et:et lj best;
    et:et lj select aucFrom:first baseline by event from `auc xdesc select from be where baseline<>`base;
    et:et lj select brierFrom:first baseline by event from `brier xasc select from be where baseline<>`base;
    .gw.out "events, network against the best baseline (other than the base rate) on each score:";
    .gw.show update brier:.gw.r[4] brier, bestBrier:.gw.r[4] bestBrier, logLoss:.gw.r[4] logLoss, bestLogLoss:.gw.r[4] bestLogLoss,
        auc:.gw.r[3] auc, bestAuc:.gw.r[3] bestAuc, topk:.gw.r[2] topk, bestTopk:.gw.r[2] bestTopk from
        `event`brier`bestBrier`brierFrom`logLoss`bestLogLoss`auc`bestAuc`aucFrom`topk`bestTopk#et;
    .gw.out "";

    / calibration: the network against each country's own rate (from the baselines)
    bc:("SSSJFFJ";enlist ",") 0: hsym `$.qs.geo.resultsDir[],"/baselines_calibration.csv";
    nc:raze {[Pt;Et;evn;k] update event:evn k, model:`network from .qs.geo.calibration[Pt[;k];Et[;k];5]}[Pt;Et;evn] each til count evn;
    oc:select event, model:`$"own rate", band, predicted, observed, rows from bc where split=s`name, baseline=`ownRate;
    cal:(`event`model`band`predicted`observed`rows#nc),oc;
    .gw.cal,:update split:s`name from cal;
    (hsym `$.qs.geo.resultsDir[],"/world_calibration_",(string s`name),".svg") 0:
        .qs.geo.calSvg[cal;"Calibration, test years ",(string s`testStart),"-",(string s`testEnd),": the event network and each country's own rate"];

    / P3.3 what they use: shuffle each input group on the test rows; the state model's predictions are recomputed
    / from the shuffled inputs, so the event model feels a group through both paths. "state model" shuffles only
    / the predicted changes the event model receives.
    cx:`name`Xt`Yt`Et`yr`stP`evP`me`Ex!(s`name;Xt;Yt;Et;yr;stP;evP;me;Ex);
    cx[`stBase`evBase]:(avg sk;.gw.evs[Pt;Et;yr]);
    ne:count ic;
    imp:raze .gw.group[cx]'[(key groups),`stateModel;(ic?/:value groups),enlist ne+til count sv0];
    imp:select from imp where not (inputs=`stateModel) and model=`state;
    .gw.imp,:imp;
    .gw.out "what they use: drop in score when a group is shuffled on the test years (mean of ",(string .gw.reps),"; above 0 means it's used):";
    .gw.show `drop xdesc update drop:.gw.r[4] drop, sd:.gw.r[4] sd from select from imp where score in `meanSkill`meanAuc`meanLogLoss;
    .gw.out "";

    / files
    (hsym `$.qs.geo.resultsDir[],"/world_state_",(string s`name),".csv") 0: csv 0: st;
    (hsym `$.qs.geo.resultsDir[],"/world_events_",(string s`name),".csv") 0: csv 0: et;
    md:.qs.geo.modelsDir[]; system "mkdir -p ",md;
    {[md;nm;k;m] .qs.save[`$md,"/world_",nm,"_",string k;m]}[md;"state_",string s`name]'[.gw.seeds;ms];
    {[md;nm;k;m] .qs.save[`$md,"/world_",nm,"_",string k;m]}[md;"events_",string s`name]'[.gw.seeds;me];
    (hsym `$md,"/world_scaling_",string s`name) set `inputs`scaler`stateKind`linear`events!(ic;sc;pick;$[pick=`hybrid;L1;()];c2);
    .gw.out "split took ",(string `int$1e-9*.z.p-t0)," s";
    .gw.out "";
    `split`state`events!(s`name;st;et)
 };

res:run each $[.gw.quick;-1#;::] .qs.geo.splits;

(hsym `$.qs.geo.resultsDir[],"/world_importance.csv") 0: csv 0: .gw.imp;
(hsym `$.qs.geo.resultsDir[],"/world_calibration.csv") 0: csv 0: `split`event`model`band xcols .gw.cal;
(hsym `$.qs.geo.resultsDir[],"/world.txt") 0: .gw.lines;
-1 "wrote ",.qs.geo.resultsDir[],"/world.txt";
exit 0
