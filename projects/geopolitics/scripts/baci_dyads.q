/ Reduce CEPII BACI (product level, about 8.8 GB unzipped) to one row per exporter, importer and year:
/ data/derived/baci_dyads.csv with columns year, exporter, importer (BACI's own numeric codes) and usd (thousands of
/ US$ in BACI; written here in US$). One year at a time, so memory stays near one year's file.
/   q projects/geopolitics/scripts/baci_dyads.q          (run from the repository root; about 10 minutes)
/ Years already in the output are skipped, so an interrupted run resumes.

\l projects/geopolitics/src/geo.q
.qs.geo.home:"projects/geopolitics";

zip:1_string .qs.geo.raw "baci/BACI_HS92_V202601.zip";
names:{x where x like "BACI_HS92_Y*.csv"} last each " " vs' trim system "unzip -Z1 '",zip,"'";
out:hsym `$.qs.geo.dir[],"/data/derived/baci_dyads.csv";
system "mkdir -p '",.qs.geo.dir[],"/data/derived'";
done:$[()~key out; `long$(); exec distinct year from ("JJJF";enlist ",") 0: out];
if[()~key out; out 0: enlist "year,exporter,importer,usd"];

{[zip;out;done;f]
    y:"J"$4#(2+first ss[f;"_Y"])_f;
    if[y in done; -1 "have ",string y; :()];
    t0:.z.p;
    / q's system does no shell redirection, so extract the year's file and read it back
    dir:.qs.geo.dir[],"/data/derived";
    system "unzip -o -q '",zip,"' ",f," -d '",dir,"'";
    tmp:dir,"/",f;
    / BACI names its columns t, i, j: renamed, since i is q's row index inside a select
    t:flip `yr`ex`im`v!("JJJ F ";",") 0: 1_read0 hsym `$tmp;
    hdel hsym `$tmp;
    d:0!select usd:1000*sum v by year:yr, exporter:ex, importer:im from t;
    h:hopen out; neg[h] 1_csv 0: d; hclose h;
    -1 (string y),": ",(string count t)," product rows -> ",(string count d)," pairs, ",
        (string `int$(.z.p-t0)%1e9)," s";
 }[zip;out;done] each names;
exit 0
