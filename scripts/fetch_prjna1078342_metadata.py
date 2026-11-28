#!/usr/bin/env python3
"""Download PRJNA1078342 run + BioSample metadata and map SRR → attributes.

Writes:
  PRJNA1078342_results/sample_metadata.tsv
"""
from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "PRJNA1078342_results"
OUT = ROOT / "sample_metadata.tsv"
BIOPROJECT = "PRJNA1078342"


def get(url: str, retries: int = 4) -> bytes:
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "PLMLoF-metadata/1.0 (research)"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 ** i)
    raise RuntimeError(f"GET failed {url}: {last}")


def fetch_runinfo() -> list[dict[str, str]]:
    url = (
        "https://trace.ncbi.nlm.nih.gov/Traces/sra-db-be/runinfo"
        f"?acc={BIOPROJECT}"
    )
    text = get(url).decode("utf-8", errors="replace")
    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        raise RuntimeError("empty SRA RunInfo for " + BIOPROJECT)
    return rows


def fetch_biosample_attrs(biosample_acc: str) -> dict[str, str]:
    """ESummary BioSample → attribute map."""
    # Resolve UID
    q = urllib.parse.quote(f"{biosample_acc}[Accession]")
    esearch = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        f"?db=biosample&term={q}&retmode=json"
    )
    data = json.loads(get(esearch))
    ids = data.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return {}
    uid = ids[0]
    time.sleep(0.34)  # be polite to NCBI
    esum = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        f"?db=biosample&id={uid}&retmode=json"
    )
    summary = json.loads(get(esum))
    doc = summary.get("result", {}).get(uid, {})
    attrs: dict[str, str] = {}
    # sampledata is XML-ish string in many summaries; also try Attributes list
    sampledata = doc.get("sampledata") or ""
    for m in re.finditer(
        r'<Attribute[^>]*attribute_name="([^"]+)"[^>]*>([^<]*)<',
        sampledata,
    ):
        attrs[m.group(1).strip().lower()] = m.group(2).strip()
    # fallback keys sometimes present flat
    for k in ("organism", "title", "taxonomy"):
        if doc.get(k):
            attrs.setdefault(k, str(doc[k]))
    return attrs


def year_from_strain(strain: str) -> str:
    # KP1903357 → 2019; KP2302257 → 2023
    m = re.match(r"KP(\d{2})", strain or "")
    if not m:
        return ""
    yy = int(m.group(1))
    return str(2000 + yy if yy < 80 else 1900 + yy)


def classify_source(isolation_source: str) -> str:
    s = (isolation_source or "").lower()
    if not s:
        return "unknown"
    if "drain" in s or "environ" in s:
        return "environment"
    if any(
        x in s
        for x in ("screen", "rectal", "feces", "faeces", "stool", "carriage", "coloniz")
    ):
        return "screening/carriage"
    if any(
        x in s
        for x in ("blood", "csf", "abscess", "liver", "invasive", "tissue", "wound", "gall")
    ):
        return "invasive"
    if any(x in s for x in ("urine", "sputum", "respiratory", "catheter", "peg", "stoma", "foot")):
        return "non-invasive"
    return "other"


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    print("fetching SRA RunInfo …", flush=True)
    runs = fetch_runinfo()
    print(f"  {len(runs)} runs", flush=True)

    # Cache BioSample attrs
    bio_cache: dict[str, dict[str, str]] = {}
    out_rows = []
    for i, row in enumerate(runs, 1):
        run = (row.get("Run") or "").strip()
        biosample = (row.get("BioSample") or "").strip()
        sample_name = (row.get("SampleName") or row.get("Sample") or "").strip()
        strain = sample_name
        if biosample and biosample not in bio_cache:
            print(f"  [{i}/{len(runs)}] BioSample {biosample} …", flush=True)
            bio_cache[biosample] = fetch_biosample_attrs(biosample)
            time.sleep(0.34)
        attrs = bio_cache.get(biosample, {})
        isolation = attrs.get("isolation source") or attrs.get("isolation_source") or ""
        host = attrs.get("host") or ""
        geo = attrs.get("geographic location") or attrs.get("geo_loc_name") or ""
        coll = attrs.get("collection date") or attrs.get("collection_date") or ""
        if not coll:
            coll = year_from_strain(strain)
        year = coll[:4] if re.match(r"^\d{4}", coll) else year_from_strain(strain)
        out_rows.append(
            {
                "Run": run,
                "BioSample": biosample,
                "Strain": strain,
                "isolation_source": isolation,
                "source_class": classify_source(isolation),
                "collection_year": year,
                "host": host,
                "geographic_location": geo,
                "LibraryStrategy": row.get("LibraryStrategy", ""),
                "Assay_Type": row.get("Assay_Type", ""),
            }
        )

    fields = [
        "Run",
        "BioSample",
        "Strain",
        "isolation_source",
        "source_class",
        "collection_year",
        "host",
        "geographic_location",
        "LibraryStrategy",
        "Assay_Type",
    ]
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {OUT} ({len(out_rows)} rows)", flush=True)

    # quick tallies
    from collections import Counter

    print("source_class:", Counter(r["source_class"] for r in out_rows))
    print("collection_year:", Counter(r["collection_year"] for r in out_rows))


if __name__ == "__main__":
    main()
