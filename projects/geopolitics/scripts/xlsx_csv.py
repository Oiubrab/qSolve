#!/usr/bin/env python3
"""Convert every sheet of an xlsx workbook to CSV, so q can read it.

Writes <outdir>/<sheet name>.csv for each sheet, with cell values as they are stored (numbers unformatted, dates as
ISO text, empty cells empty). Sheet names are made file-safe: anything but letters, digits, '-' and '_' becomes '_'.

Usage (run with the project's venv, which has openpyxl):
  .venv/bin/python projects/geopolitics/scripts/xlsx_csv.py WORKBOOK.xlsx OUTDIR
"""
import csv
import datetime
import os
import re
import sys

import openpyxl


def cell(v):
    if v is None:
        return ""
    if isinstance(v, (datetime.date, datetime.datetime)):
        return v.isoformat()
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def main(path, outdir):
    os.makedirs(outdir, exist_ok=True)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", ws.title).strip("_") or "sheet"
        out = os.path.join(outdir, name + ".csv")
        with open(out + ".part", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            n = 0
            for row in ws.iter_rows(values_only=True):
                w.writerow([cell(v) for v in row])
                n += 1
        os.replace(out + ".part", out)
        print(f"  {out} ({n} rows)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
