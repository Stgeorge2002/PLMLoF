#!/usr/bin/env python3
"""Build sample_metadata.tsv from local RunInfo + bulk BioSample ESummary."""
from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "PRJNA1078342_results"
RUNINFO = ROOT / "_runinfo.csv"
OUT = ROOT / "sample_metadata.tsv"


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "PLMLoF/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def year_from_strain(strain: str) -> str:
    m = re.match(r"KP(\d{2})", strain or "")
    if not m:
        return ""
    yy = int(m.group(1))
    return str(2000 + yy if yy < 80 else 1900 + yy)


def classify_source(isolation_source: str) -> str:
    s = (isolation_source or "").lower()
    if not s:
        return "unknown"
    if any(
        x in s
        for x in (
            "screen",
            "rectal",
            "swab",
            "feces",
            "faeces",
            "stool",
            "carriage",
            "coloniz",
        )
    ):
        return "screening/carriage"
    if any(
        x in s
        for x in ("blood", "csf", "abscess", "invasive", "tissue", "wound", "liver")
    ):
        return "invasive"
    if "environ" in s:
        return "environment"
    if any(x in s for x in ("urine", "sputum", "respiratory", "catheter", "drain")):
        return "non-invasive"
    return "other"


def parse_attrs(sampledata: str) -> dict[str, str]:
    attrs = {}
    for m in re.finditer(
        r'<Attribute[^>]*attribute_name="([^"]+)"[^>]*>([^<]*)<',
        sampledata or "",
    ):
        attrs[m.group(1).strip().lower()] = m.group(2).strip()
    return attrs


def fetch_attrs_bulk(accessions: list[str]) -> dict[str, dict[str, str]]:
    """Map BioSample accession → attrs via esearch+esummary batches."""
    # Resolve all UIDs
    term = " OR ".join(f"{a}[Accession]" for a in accessions)
    # esearch has URL length limits — batch accessions
    uid_of: dict[str, str] = {}
    batch_size = 15
    for i in range(0, len(accessions), batch_size):
        chunk = accessions[i : i + batch_size]
        term = " OR ".join(f"{a}[Accession]" for a in chunk)
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            f"?db=biosample&term={urllib.parse.quote(term)}&retmax={batch_size}&retmode=json"
        )
        data = json.loads(get(url))
        ids = data.get("esearchresult", {}).get("idlist", [])
        if not ids:
            time.sleep(0.4)
            continue
        # map via esummary accession field
        time.sleep(0.35)
        sum_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=biosample&id={','.join(ids)}&retmode=json"
        )
        summary = json.loads(get(sum_url))
        result = summary.get("result", {})
        for uid in ids:
            doc = result.get(uid, {})
            acc = (doc.get("accession") or "").strip()
            if not acc:
                continue
            uid_of[acc] = uid
            # stash attrs on a side dict keyed by accession
        time.sleep(0.35)

    # Re-fetch summaries in UID batches and key by accession
    out: dict[str, dict[str, str]] = {}
    uids = list(uid_of.values())
    # rebuild accession from docs instead
    for i in range(0, len(accessions), batch_size):
        chunk = accessions[i : i + batch_size]
        term = " OR ".join(f"{a}[Accession]" for a in chunk)
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            f"?db=biosample&term={urllib.parse.quote(term)}&retmax={batch_size}&retmode=json"
        )
        data = json.loads(get(url))
        ids = data.get("esearchresult", {}).get("idlist", [])
        time.sleep(0.35)
        if not ids:
            continue
        sum_url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
            f"?db=biosample&id={','.join(ids)}&retmode=json"
        )
        summary = json.loads(get(sum_url))
        result = summary.get("result", {})
        for uid in ids:
            doc = result.get(uid, {})
            acc = (doc.get("accession") or "").strip()
            attrs = parse_attrs(doc.get("sampledata") or "")
            if acc:
                out[acc] = attrs
        print(f"  biosamples {min(i+batch_size,len(accessions))}/{len(accessions)}", flush=True)
        time.sleep(0.35)
    return out


def main():
    runs = list(csv.DictReader(RUNINFO.open()))
    biosamples = sorted({(r.get("BioSample") or "").strip() for r in runs if r.get("BioSample")})
    print(f"runs={len(runs)} biosamples={len(biosamples)}", flush=True)
    print("fetching BioSample attributes …", flush=True)
    attrs_by = fetch_attrs_bulk(biosamples)

    rows = []
    for r in runs:
        run = (r.get("Run") or "").strip()
        biosample = (r.get("BioSample") or "").strip()
        strain = (r.get("SampleName") or r.get("LibraryName") or "").strip()
        attrs = attrs_by.get(biosample, {})
        isolation = attrs.get("isolation source") or attrs.get("isolation_source") or ""
        host = attrs.get("host") or ""
        geo = attrs.get("geographic location") or attrs.get("geo_loc_name") or ""
        coll = attrs.get("collection date") or attrs.get("collection_date") or ""
        year = coll[:4] if re.match(r"^\d{4}", coll or "") else year_from_strain(strain)
        rows.append(
            {
                "Run": run,
                "BioSample": biosample,
                "Strain": strain,
                "isolation_source": isolation,
                "source_class": classify_source(isolation),
                "collection_year": year,
                "host": host,
                "geographic_location": geo,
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
    ]
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT}", flush=True)
    print("source_class", Counter(r["source_class"] for r in rows))
    print("year", Counter(r["collection_year"] for r in rows))
    print("isolation_source", Counter(r["isolation_source"] for r in rows).most_common(10))


if __name__ == "__main__":
    main()
