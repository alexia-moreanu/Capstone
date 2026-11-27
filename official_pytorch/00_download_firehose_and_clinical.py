"""Fast single-archive downloader for TCGA multi-omics from Broad GDAC Firehose + GDC clinical/slide manifest.

Matches the data sources cited in Hu et al. (2025) (Broad Firehose for all 5 omics modalities +
NIH GDC for TCGA-CDR survival labels and diagnostic slide manifest).
Downloading 5 single Firehose `.tar.gz` archives takes ~1-2 minutes instead of ~2+ hours for
4,300+ individual GDC per-file HTTP requests!
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd
import requests

GDC = "https://api.gdc.cancer.gov"
CDR_URL = f"{GDC}/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81"
FIREHOSE_STDDATA = "https://gdac.broadinstitute.org/runs/stddata__2016_01_28/data/{code}/20160128"
FIREHOSE_ANALYSES = "https://gdac.broadinstitute.org/runs/analyses__2016_01_28/data/{code}-TP/20160128"

FIREHOSE_FILES = {
    "rna_seq": (
        FIREHOSE_STDDATA,
        "gdac.broadinstitute.org_{code}.Merge_rnaseqv2__illuminahiseq_rnaseqv2__unc_edu__Level_3__RSEM_genes_normalized__data.Level_3.2016012800.0.0.tar.gz",
    ),
    "mirna_seq": (
        FIREHOSE_STDDATA,
        "gdac.broadinstitute.org_{code}.Merge_mirnaseq__illuminahiseq_mirnaseq__bcgsc_ca__Level_3__miR_gene_expression__data.Level_3.2016012800.0.0.tar.gz",
    ),
    "methylation450": (
        FIREHOSE_STDDATA,
        "gdac.broadinstitute.org_{code}.Merge_methylation__humanmethylation450__jhu_usc_edu__Level_3__within_bioassay_data_set_function__data.Level_3.2016012800.0.0.tar.gz",
    ),
    "snp": (
        FIREHOSE_STDDATA,
        "gdac.broadinstitute.org_{code}.Mutation_Packager_Calls.Level_3.2016012800.0.0.tar.gz",
    ),
}


def download(url: str, path: str, chunk: int = 1 << 20):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(f"  [skip] already exists: {path} ({os.path.getsize(path)/1e6:.1f} MB)")
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    print(f"  [get]  {url}")
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk):
                if block:
                    f.write(block)
    os.replace(tmp, path)
    print(f"  [done] {path} ({os.path.getsize(path)/1e6:.1f} MB)")
    return path


def fetch_slide_manifest(project: str, out_path: str):
    fields = ["file_id", "file_name", "file_size", "md5sum", "data_type",
              "cases.submitter_id", "cases.samples.submitter_id", "cases.samples.sample_type"]
    body = {
        "filters": {
            "op": "and",
            "content": [
                {"op": "in", "content": {"field": "cases.project.project_id", "value": [project]}},
                {"op": "in", "content": {"field": "access", "value": ["open"]}},
                {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
                {"op": "in", "content": {"field": "experimental_strategy", "value": ["Diagnostic Slide"]}},
            ],
        },
        "fields": ",".join(fields),
        "format": "JSON",
        "size": 20000,
    }
    hits = requests.post(f"{GDC}/files", json=body, timeout=120).json()["data"]["hits"]
    rows = []
    for h in hits:
        case = h["cases"][0]
        samples = case.get("samples") or [{}]
        rows.append({
            "file_id": h["file_id"],
            "file_name": h["file_name"],
            "file_size": h["file_size"],
            "md5sum": h["md5sum"],
            "patient_id": case["submitter_id"],
            "sample_id": samples[0].get("submitter_id", ""),
            "sample_type": samples[0].get("sample_type", ""),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_path, sep="\t", index=False)
    print(f"  [slides manifest] {len(df)} DX slides ({df['file_size'].sum()/1e9:.1f} GB) -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", default="TCGA-BRCA")
    ap.add_argument("--out", required=True, help="e.g. data/raw/TCGA-BRCA")
    args = ap.parse_args()

    code = args.project.split("-")[1]
    os.makedirs(args.out, exist_ok=True)
    fh_dir = os.path.join(args.out, "firehose")
    os.makedirs(fh_dir, exist_ok=True)

    print(f"=== Downloading {args.project} clinical + Firehose 5-omics + GDC slide manifest ===")
    download(CDR_URL, os.path.join(args.out, "TCGA-CDR-SupplementalTableS1.xlsx"))
    gistic_url = f"{FIREHOSE_ANALYSES.format(code=code)}/gdac.broadinstitute.org_{code}-TP.CopyNumber_Gistic2.Level_4.2016012800.0.0.tar.gz"
    download(gistic_url, os.path.join(args.out, f"{code}_gistic2.tar.gz"))

    for key, (base_tmpl, fname_tmpl) in FIREHOSE_FILES.items():
        url = f"{base_tmpl.format(code=code)}/{fname_tmpl.format(code=code)}"
        download(url, os.path.join(fh_dir, f"{key}.tar.gz"))

    fetch_slide_manifest(args.project, os.path.join(args.out, "manifest_slides.tsv"))
    print("=== All Firehose + clinical + slide manifest downloads complete ===")


if __name__ == "__main__":
    sys.exit(main())
