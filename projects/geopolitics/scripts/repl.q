/ A q prompt with the project loaded (started by `geo repl`; run from the repository root).
\l projects/geopolitics/src/geo.q
.qs.geo.home:"projects/geopolitics";
st:.qs.geo.states[]; cw:.qs.geo.codes[]; sy:.qs.geo.stateYears[st;1946;.qs.geo.lastYear];
-1 "loaded: st (states), cw (crosswalk), sy (state-years); readers are .qs.geo.read.<source>[]";
-1 "try:  .qs.geo.match[cw;sy;`iso3;`SUN`RUS`SRB`SRB`DEU;1985 1995 2000 2010 1980]";
