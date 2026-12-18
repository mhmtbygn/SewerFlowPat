"""Check the distributed numeric transcription against the official field PDF.

Usage: python analysis/check_quebec_source.py path/to/09_vr_ads3600_field.pdf
Requires Poppler's pdftotext command. The PDF is available from the link in
external_quebec/EXTRACTION.md. It is not bundled.
"""
import argparse
import csv
import hashlib
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def table(pages, number, flow):
    title = f"Table 4-{number}."
    page = next(p for p in pages if title in p and "Start time" in p and p.index(title)<p.index("Start time"))
    labels = ["Mean reference flow rate (L/sec)"] if flow else ["Mean reference level (mm)", "Mean difference (mm)"]
    entries = []
    for line in page[page.index(title):].splitlines():
        if "Start time" in line or "End time" in line:
            times = re.findall(r"\b\d{1,2}:\d{1,2}\b",line)
            if len(times)==3:
                entries.append(times)
        for label in labels:
            if label in line:
                values = re.findall(r"-?[\d,]+\.\d+",line.split(label)[1])
                if len(values)>=3:
                    entries.append(values[:3])
    return entries


def check(pdf):
    output = subprocess.run(["pdftotext","-layout",str(pdf),"-"],capture_output=True,check=True).stdout
    pages = output.decode("utf-8").split("\f")
    with (ROOT/"external_quebec/quebec_plateaus.csv").open() as f:
        records={r["id"]:r for r in csv.DictReader(f)}
    with (ROOT/"external_quebec/pooled_depths.csv").open() as f:
        pooled={r["replicate"]:r for r in csv.DictReader(f)}
    settings={"B":[75,75,75],"C":[75,750,375,1300,375,75],"D":[75,375,375,750,1300,75]}
    for site,qtab,htab in [("B",4,5),("C",6,7),("D",8,9)]:
        q,h=table(pages,qtab,True),table(pages,htab,False)
        assert len(q)==3*len(settings[site])
        assert len(h)==4*(4 if site=="D" else len(settings[site]))
        for i,nominal in enumerate(settings[site]):
            for j in range(3):
                rep=f"{site}{j+1}"
                r=records[f"{rep}-{i+1}"]
                assert int(r["nominal_Ls"])==nominal
                assert [r[k] for k in ["flow_start","flow_end","reference_Q_Ls"]]==[v[j] for v in q[3*i:3*i+3]]
                pooled_row=site=="D" and i in (2,3,4)
                block=(min(i,2) if i<5 else 3) if site=="D" else i
                fields=["level_start","level_end","reference_level_mm","reference_minus_ADS_mm"]
                if pooled_row:
                    assert r["status"]=="pooled_surcharge" and all(r[k]=="" for k in fields)
                    record=pooled[rep]
                    actual=[record[k] for k in ["start","end","ref_stage_mm","ref_minus_ads_mm"]]
                else:
                    actual=[r[k] for k in fields]
                assert actual==[v[j] for v in h[4*block:4*block+4]]
    assert len(records)==45 and len(pooled)==3
    print("Checked 45 flow means, 36 individual level summaries and 3 pooled level summaries in six source tables.")
    print("PDF SHA-256", hashlib.sha256(pdf.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    check(parser.parse_args().pdf)
