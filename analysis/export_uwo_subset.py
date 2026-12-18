"""Export selected UWO Venturi, utility flow and rain channels from a local yearly SQLite database.

Usage: python analysis/export_uwo_subset.py existing.sqlite selection.csv.gz
The database is opened read-only. Source time strings and measurement units are retained.
"""
import argparse
import csv
import gzip
import os
import sqlite3
import tempfile
from pathlib import Path

GAUGES = ["bn_r02_school_chatzenrainstr","bn_r03_rub_morg","bn_r04_airport_speck",
          "bn_r05_schutzenhaus_burgweg"]
CHANNELS = [("bl_ceb60_138a_venturi","water_level"),("bf_plsRKBU1101_rub128basin_usterstr","flow_rate")]
CHANNELS += [(g,v) for g in GAUGES for v in ("rainfall_intensity","rainfall_cumsum")]


def main(path, dest):
    if dest.exists():
        raise FileExistsError(dest)
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)
    sql = """SELECT timestamp, value, site_id FROM signal
             WHERE source_id=? AND variable_id=? ORDER BY timestamp"""
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".csv.gz")
    os.close(fd)
    try:
        with gzip.open(tmp,"wt",newline="",encoding="utf8") as f:
            out = csv.writer(f)
            out.writerow(["source","variable","time_as_stored","value","unit","site_id"])
            for source, variable in CHANNELS:
                keys = db.execute("SELECT s.source_id,v.variable_id,v.unit FROM source s,variable v "
                                  "WHERE s.name=? AND v.name=?", (source,variable)).fetchall()
                count = 0
                for sid,vid,unit in keys:
                    for timestamp,value,site in db.execute(sql,(sid,vid)):
                        out.writerow([source,variable,timestamp,value,unit,site])
                        count += 1
                print(source,variable,count)
        os.replace(tmp, dest)
    finally:
        db.close()
        Path(tmp).unlink(missing_ok=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("local_year_db",type=Path)
    p.add_argument("output_csv_gz",type=Path)
    args=p.parse_args()
    main(args.local_year_db,args.output_csv_gz)
