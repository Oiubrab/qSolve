#!/usr/bin/env bash
# Download the psychohistory project's data into projects/geopolitics/data/raw/.
# The sources, versions and licences are in projects/geopolitics/README.md (Data).
set -euo pipefail

project="$(cd "$(dirname "$0")/.." && pwd)"   # projects/geopolitics
root="$(cd "$project/../.." && pwd)"
raw="$project/data/raw"
manifest="$project/scripts/geo_sources.sha256"
python="$root/.venv/bin/python"
ua="qSolve-psychohistory (research; github.com/Oiubrab/qSolve)"
dry_run=0
record=0
declare -a requested=()
declare -a extra=()   # extra curl arguments for one source (the IMF answers CSV only when asked)

# every source, in fetch order; the big ones (baci 2.4 GB, unvotes 370 MB) are last
sources=(gw cow ucdp coups milex arms owid wdi imf voeten atop crises gsdb unvotes baci)

# World Bank WDI indicators (P1.2 picks from these)
wdi_indicators=(
    NY.GDP.PCAP.KD      # GDP per head, constant 2015 US$
    NY.GDP.MKTP.KD.ZG   # GDP growth, %
    NY.GDP.MKTP.CD      # GDP, current US$ (weights)
    FP.CPI.TOTL.ZG      # inflation, consumer prices, %
    NY.GDP.DEFL.KD.ZG   # inflation, GDP deflator, % (wider coverage than CPI)
    NE.TRD.GNFS.ZS      # trade, % of GDP
    GC.DOD.TOTL.GD.ZS   # central government debt, % of GDP (sparse)
    DT.DOD.DECT.GN.ZS   # external debt stocks, % of GNI (developing countries)
    SP.POP.TOTL         # population
    SP.POP.GROW         # population growth, %
    SP.URB.TOTL.IN.ZS   # urban population, %
    SP.DYN.IMRT.IN      # infant mortality per 1,000 live births
    SP.DYN.LE00.IN      # life expectancy at birth
    MS.MIL.XPND.GD.ZS   # military expenditure, % of GDP (SIPRI, under WDI terms)
)

# Our World in Data grapher series built from V-Dem
owid_series=(political-regime electoral-democracy-index liberal-democracy-index)

usage() {
    cat <<'EOF'
Usage:
  projects/geopolitics/scripts/fetch_geo.sh [--dry-run] [--record] [SOURCE ...]

No SOURCE fetches everything (about 3 GB, mostly BACI). Sources:
  gw       Gleditsch & Ward state lists (the master country list)
  cow      Correlates of War: states, country codes, contiguity, material capabilities, alliances
  ucdp     UCDP/PRIO Armed Conflict Dataset
  coups    Powell & Thyne coup attempts
  milex    SIPRI Military Expenditure (xlsx, converted to CSV with the venv's openpyxl)
  arms     SIPRI Arms Transfers trade register
  owid     V-Dem regime type and democracy indices, through Our World in Data
  wdi      World Bank WDI indicators (one JSON file each)
  imf      IMF IMTS bilateral goods trade, exports and imports, 1948 on
  voeten   Voeten et al. UN ideal points
  atop     ATOP alliance memberships
  crises   Laeven & Valencia banking, currency and debt crises (xlsx, converted)
  gsdb     Global Sanctions Data Base: manual, prints how to request it
  unvotes  UN Digital Library General Assembly votes (about 370 MB)
  baci     CEPII BACI trade, HS92 (about 2.4 GB zipped)

Files that exist are kept; incomplete downloads resume. After fetching, each file's SHA-256 is compared with
scripts/geo_sources.sha256, and a source that changed upstream is reported. --record rewrites that manifest
from the files on disk (do this when moving to a new data version, and commit it).

Needs curl, unzip, python3 and, for milex and crises, openpyxl in the repository's .venv:
  .venv/bin/pip install openpyxl
EOF
}

while (($#)); do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --record) record=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
        *) requested+=("$1"); shift ;;
    esac
done
((${#requested[@]})) || requested=("${sources[@]}")
for s in "${requested[@]}"; do
    [[ " ${sources[*]} " == *" $s "* ]] || { echo "unknown source: $s" >&2; usage >&2; exit 2; }
done

# get URL DEST: download unless DEST exists; resumes a .part file
get() {
    local url="$1" dest="$2"
    if [[ -s "$dest" ]]; then echo "have $dest"; return; fi
    if ((dry_run)); then printf 'would get %s\n  %s\n' "$dest" "$url"; return; fi
    mkdir -p "$(dirname "$dest")"
    echo "get  $url"
    curl -fsSL --retry 3 --retry-all-errors -A "$ua" ${extra[@]+"${extra[@]}"} -C - -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
    echo "     $(du -h "$dest" | cut -f1) $dest"
}

# unpack ZIP DIR: unzip once into DIR, skipping macOS resource forks
unpack() {
    local zip="$1" dir="$2"
    ((dry_run)) && return
    [[ -d "$dir" ]] && return
    unzip -q -o "$zip" -x '__MACOSX/*' -d "$dir.part" 2>/dev/null
    mv "$dir.part" "$dir"
}

# xlsx2csv XLSX DIR: every sheet as CSV, once
xlsx2csv() {
    local xlsx="$1" dir="$2"
    ((dry_run)) && return
    [[ -d "$dir" ]] && return
    [[ -x "$python" ]] && "$python" -c 'import openpyxl' 2>/dev/null || {
        echo "need openpyxl in .venv to convert $xlsx: .venv/bin/pip install openpyxl" >&2; return 1; }
    "$python" "$project/scripts/xlsx_csv.py" "$xlsx" "$dir.part" && mv "$dir.part" "$dir"
}

fetch_gw() {
    get http://ksgleditsch.com/data/iisystem.dat "$raw/gw/iisystem.dat"
    get http://ksgleditsch.com/data/microstatessystem.dat "$raw/gw/microstatessystem.dat"
}

fetch_cow() {
    local u=https://correlatesofwar.org/wp-content/uploads
    get "$u/COW-country-codes.csv" "$raw/cow/COW-country-codes.csv"
    get "$u/States2024.zip" "$raw/cow/States2024.zip";               unpack "$raw/cow/States2024.zip" "$raw/cow/states"
    get "$u/DirectContiguity320.zip" "$raw/cow/DirectContiguity320.zip"; unpack "$raw/cow/DirectContiguity320.zip" "$raw/cow/contiguity"
    get "$u/NMCv7.zip" "$raw/cow/NMCv7.zip";                         unpack "$raw/cow/NMCv7.zip" "$raw/cow/nmc"
    unpack "$raw/cow/nmc/NMCv7/NMC-v7-supplemental.zip" "$raw/cow/nmc/supplemental"   # the data is a zip inside the zip
    get "$u/version4.1_csv.zip" "$raw/cow/alliances4.1.zip";          unpack "$raw/cow/alliances4.1.zip" "$raw/cow/alliances"
}

fetch_ucdp() {
    get https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-261-csv.zip "$raw/ucdp/ucdp-prio-acd-261-csv.zip"
    unpack "$raw/ucdp/ucdp-prio-acd-261-csv.zip" "$raw/ucdp/acd"
}

fetch_coups() {
    get https://jonathanmpowell.com/wp-content/uploads/2026/08/pt_20260829.csv "$raw/coups/pt_20260829.csv"
}

fetch_milex() {
    get https://www.sipri.org/sites/default/files/SIPRI-Milex-data-1949-2025_v1.2.xlsx \
        "$raw/milex/SIPRI-Milex-data-1949-2025_v1.2.xlsx"
    xlsx2csv "$raw/milex/SIPRI-Milex-data-1949-2025_v1.2.xlsx" "$raw/milex/sheets"
}

# the arms trade register: the site's backend returns the CSV base64-encoded in a JSON object
fetch_arms() {
    local dest="$raw/arms/trade-register.csv"
    if [[ -s "$dest" ]]; then echo "have $dest"; return; fi
    if ((dry_run)); then printf 'would get %s\n  POST https://atbackend.sipri.org/api/p/trades/trade-register-csv\n' "$dest"; return; fi
    mkdir -p "$raw/arms"
    echo "get  SIPRI arms trade register, 1950-2025"
    curl -fsS --retry 3 --retry-all-errors -A "$ua" -X POST -H 'Content-Type: application/json' \
        -d '{"filters":[{"field":"Year range 1","oldField":"","condition":"contains","value1":1950,"value2":2025,"listData":[]}],"logic":"AND"}' \
        -o "$dest.json" https://atbackend.sipri.org/api/p/trades/trade-register-csv
    python3 -c 'import json,base64,sys; open(sys.argv[2],"wb").write(base64.b64decode(json.load(open(sys.argv[1]))["bytes"]))' \
        "$dest.json" "$dest.part"
    rm -f "$dest.json"
    mv "$dest.part" "$dest"
}

fetch_owid() {
    local s
    for s in "${owid_series[@]}"; do
        get "https://ourworldindata.org/grapher/$s.csv?v=1&csvType=full&useColumnShortNames=true" "$raw/owid/$s.csv"
    done
}

# one JSON file per indicator; every country and aggregate, 1960 on, in one page
fetch_wdi() {
    local i f
    for i in "${wdi_indicators[@]}"; do
        f="$raw/wdi/$i.json"
        get "https://api.worldbank.org/v2/country/all/indicator/$i?format=json&per_page=30000&date=1960:2025" "$f"
        if ((!dry_run)) && ! grep -q '"pages":1,' "$f"; then
            echo "WDI $i came in more than one page; raise per_page" >&2; rm -f "$f"; return 1
        fi
    done
}

fetch_imf() {
    local flow
    extra=(-H 'Accept: application/vnd.sdmx.data+csv;version=2.0.0')
    for flow in XG_FOB_USD MG_CIF_USD; do
        get "https://api.imf.org/external/sdmx/3.0/data/dataflow/IMF.STA/IMTS/+/*.$flow.*.A" "$raw/imf/imts_$flow.csv"
    done
    extra=()
}

fetch_voeten() {
    get https://dataverse.harvard.edu/api/access/datafile/14098429 "$raw/voeten/IdealpointestimatesFP_2026FP.csv"
    get https://dataverse.harvard.edu/api/access/datafile/13642024 "$raw/voeten/Codebook_IdealPointEstimates1946-2025.txt"
}

fetch_atop() {
    get http://www.atopdata.org/uploads/6/9/1/3/69134503/atop_5.1__.csv_.zip "$raw/atop/atop_5.1_csv.zip"
    unpack "$raw/atop/atop_5.1_csv.zip" "$raw/atop/csv"
}

fetch_crises() {
    get 'https://static-content.springer.com/esm/art%3A10.1057%2Fs41308-020-00107-3/MediaObjects/41308_2020_107_MOESM1_ESM.xlsx' \
        "$raw/crises/laeven_valencia_2020.xlsx"
    xlsx2csv "$raw/crises/laeven_valencia_2020.xlsx" "$raw/crises/sheets"
}

fetch_gsdb() {
    if compgen -G "$raw/gsdb/*" >/dev/null; then echo "have $raw/gsdb/ ($(ls "$raw/gsdb" | wc -l) files)"; return; fi
    cat <<EOF
gsdb is manual. The Global Sanctions Data Base is only released on request, to a named person, and may not be
passed on. To add it:
  1. Request GSDB R5 at https://www.globalsanctionsdatabase.com/data ("Request the GSDB Data").
  2. Put the files they send (the case-level and dyadic R5 files, as CSV or xlsx) in
     $raw/gsdb/
  3. Rerun: projects/geopolitics/scripts/fetch_geo.sh gsdb
Everything except the sanctions event type works without it.
EOF
}

fetch_unvotes() {
    get https://digitallibrary.un.org/record/4060887/files/2026_10_15_votes_ga.csv "$raw/unvotes/2026_10_15_votes_ga.csv"
    get https://digitallibrary.un.org/record/4060887/files/2026_10_15_votes_ga_1.md "$raw/unvotes/2026_10_15_votes_ga_1.md"
}

fetch_baci() {
    get https://www.cepii.fr/DATA_DOWNLOAD/baci/data/BACI_HS92_V202601.zip "$raw/baci/BACI_HS92_V202601.zip"
}

for s in "${requested[@]}"; do
    echo "== $s"
    "fetch_$s"
done

((dry_run)) && exit 0

# hashes of the downloaded files (not what was unpacked or converted from them), against the committed manifest
cd "$raw"
files=$(find . -maxdepth 2 -type f ! -name '*.part' | sed 's|^\./||' | LC_ALL=C sort)
if ((record)); then
    # shellcheck disable=SC2086
    sha256sum $files > "$manifest"
    echo "recorded $(wc -l < "$manifest") hashes in $manifest"
    exit 0
fi
[[ -s "$manifest" ]] || { echo "no manifest yet: run with --record and commit $manifest"; exit 0; }
changed=0
while read -r f; do
    want=$(awk -v f="$f" '$2==f{print $1}' "$manifest")
    [[ -n "$want" ]] || { echo "not in manifest: $f"; continue; }
    [[ "$(sha256sum "$f" | cut -d' ' -f1)" == "$want" ]] || { echo "CHANGED since the manifest: $f"; changed=1; }
done <<< "$files"
((changed)) && echo "Some sources changed upstream. Check them, then --record and commit." || echo "all hashes match the manifest"
