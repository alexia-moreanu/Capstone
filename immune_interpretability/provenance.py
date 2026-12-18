"""Central provenance registry for all external datasets, TIL maps, gene sets, and thresholds.

Every external resource consumed by Analyses 1-3 is registered here alongside its
inline citation at the point of use, then exported as JSON, TSV, and Markdown from
the orchestration notebook.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


@dataclass(frozen=True)
class ProvenanceRecord:
    """One verifiable external resource, citation, identifier, and licence entry."""

    resource_id: str
    category: str
    name: str
    citation: str
    identifier: str
    licence: str
    used_in: str
    notes: str = ""


class ProvenanceRegistry:
    """Ordered collection of ProvenanceRecord entries with machine-readable export."""

    def __init__(self, records: Iterable[ProvenanceRecord] = ()) -> None:
        self._records: dict[str, ProvenanceRecord] = {}
        for rec in records:
            self.register(rec)

    def register(self, record: ProvenanceRecord) -> None:
        """Add or update a provenance entry keyed by resource_id."""
        self._records[record.resource_id] = record

    def records(self) -> list[ProvenanceRecord]:
        """Return registered records in insertion order."""
        return list(self._records.values())

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy DataFrame suitable for display or TSV export."""
        return pd.DataFrame([dataclasses.asdict(r) for r in self.records()])

    def to_markdown(self) -> str:
        """Format the registry as a GitHub-flavoured Markdown table."""
        df = self.to_dataframe()
        if df.empty:
            return "_No provenance records registered._"
        cols = ["resource_id", "category", "used_in", "name", "citation", "identifier", "licence"]
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        rows = [
            "| " + " | ".join(str(row[c]).replace("|", "\\|") for c in cols) + " |"
            for _, row in df[cols].iterrows()
        ]
        return "\n".join([header, sep, *rows])

    def save(self, out_dir: str | Path) -> tuple[Path, Path]:
        """Write provenance.json and provenance.tsv to out_dir."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_path = out_path / "provenance.json"
        tsv_path = out_path / "provenance.tsv"
        payload = [dataclasses.asdict(r) for r in self.records()]
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        self.to_dataframe().to_csv(tsv_path, sep="\t", index=False)
        return json_path, tsv_path


def default_core_records() -> list[ProvenanceRecord]:
    """Core datasets, model checkpoints, TIL maps, and published methods used across analyses."""
    return [
        ProvenanceRecord(
            resource_id="catfusion_paper_and_weights",
            category="checkpoint",
            name="CATfusion 5-fold pan-cancer checkpoints (31 TCGA cancers, 386 LUAD OOF)",
            citation=(
                "Hu, Y., Li, X., Yi, Y., Huang, Y., Wang, G., & Wang, D. (2025). "
                "Deep learning-driven survival prediction in pan-cancer studies by integrating "
                "multimodal histology-genomic data. Briefings in Bioinformatics, 26(2), bbaf121."
            ),
            identifier="doi:10.1093/bib/bbaf121 | Drive: catfusion_pancan_31/results_coxloss2_official/{0..4}_fold",
            licence="MIT / research checkpoint (student capstone replication)",
            used_in="All",
            notes=(
                "5-fold StratifiedKFold(random_state=24) trained on 7,111 patients across 31 TCGA "
                "cancers (PFI, CoxLoss2, 50 epochs, lr=1e-5, wd=0.7); each LUAD patient evaluated "
                "strictly with its held-out fold checkpoint (see REPLICATION.md F2 for val-loss selection)."
            ),
        ),
        ProvenanceRecord(
            resource_id="trace_ctranspath_5x",
            category="dataset",
            name="IUCompPath/TRACE TCGA-LUAD CTransPath 5x patch embeddings & coordinates",
            citation=(
                "Wang, X., Yang, S., Zhang, J., Wang, M., Zhang, J., Yang, W., Huang, J., & Han, X. (2022). "
                "Transformer-based unsupervised contrastive learning for histopathological image classification "
                "(CTransPath). Medical Image Analysis, 81, 102559; packaged in IUCompPath/TRACE."
            ),
            identifier="https://huggingface.co/datasets/IUCompPath/TRACE (data/TCGA-LUAD/ctranspath/5x)",
            licence="Dataset card / TCGA open-access derived features",
            used_in="Analysis 1, Analysis 3",
            notes="768-d CTransPath features and level-0 pixel coords; 256 px at 5x (~2048 px at 40x), <=200 patches/slide.",
        ),
        ProvenanceRecord(
            resource_id="tcga_cdr_clinical",
            category="dataset",
            name="TCGA Pan-Cancer Clinical Data Resource (TCGA-CDR)",
            citation=(
                "Liu, J., Lichtenberg, T., Hoadley, K. A., Poisson, L. M., Lazar, A. J., Cherniack, A. D., "
                "et al. (2018). An Integrated TCGA Pan-Cancer Clinical Data Resource to Drive High-Quality "
                "Survival Outcome Analytics. Cell, 173(2), 400-416.e11."
            ),
            identifier="doi:10.1016/j.cell.2018.02.052 | GDC: 1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
            licence="TCGA Open Access",
            used_in="Analysis 3",
            notes="Supplies PFI, PFI.time (CATfusion endpoint), OS, OS.time, age, gender, and AJCC pathologic stage.",
        ),
        ProvenanceRecord(
            resource_id="pancan_rna_ebplusplus",
            category="dataset",
            name="TCGA PanCanAtlas batch-adjusted RNA-seq (EBPlusPlusAdjustPANCAN)",
            citation=(
                "Hoadley, K. A., Yau, C., Hinoue, T., Wolf, D. M., Lazar, A. J., Drill, E., et al. (2018). "
                "Cell-of-Origin Patterns Dominate the Molecular Classification of 10,000 Tumors from 33 Types of Cancer. "
                "Cell, 173(2), 291-304.e6."
            ),
            identifier="doi:10.1016/j.cell.2018.03.022 | GDC: 3586c0da-64d0-4b74-a449-5ff4d9136611",
            licence="TCGA Open Access",
            used_in="Analysis 2",
            notes="Input matrix for TabAE RNA-seq 10x1024 CV-ranked gene windows (catfusion_pancan_31/data/windows/rna_seq.npz).",
        ),
        ProvenanceRecord(
            resource_id="xena_luad_star_tpm",
            category="dataset",
            name="GDC TCGA-LUAD STAR-TPM expression & GENCODE v36 probemap (UCSC Xena)",
            citation=(
                "Goldman, M. J., Craft, B., Hastie, M., Repečka, K., McDade, F., Kamath, A., et al. (2020). "
                "Visualizing and interpreting cancer genomics data via the Xena platform. "
                "Nature Biotechnology, 38(6), 675-678."
            ),
            identifier="doi:10.1038/s41587-020-0546-8 | https://gdc.xenahubs.net/download/TCGA-LUAD.star_tpm.tsv.gz",
            licence="TCGA Open Access / UCSC Xena",
            used_in="Analysis 2, Analysis 3",
            notes=(
                "Raw log2(TPM+1) LUAD expression used for (1) expression-mean and variance-matched "
                "background sampling in Analysis 2, and (2) fold-strict immune signature scoring in Analysis 3."
            ),
        ),
        ProvenanceRecord(
            resource_id="idc_sbu_til_maps_abousamra2022",
            category="til_map",
            name="TCGA-SBU-TIL-Maps (Abousamra et al. 2022 Inception-V4 Fractional & Binary TIL maps)",
            citation=(
                "Abousamra, S., Gupta, R., Hou, L., Batiste, R., Zhao, T., Shankar, A., Rao, A., Chen, C., "
                "Samaras, D., Kurc, T., & Saltz, J. (2022). Deep Learning-Based Mapping of Tumor Infiltrating "
                "Lymphocytes in Whole Slide Images of 23 Types of Cancer. Frontiers in Oncology, 11, 806603."
            ),
            identifier="doi:10.3389/fonc.2021.806603 | IDC Zenodo doi:10.5281/zenodo.16966286",
            licence="CC BY 4.0",
            used_in="Analysis 1, Analysis 3",
            notes=(
                "Primary continuous TIL probability maps (50x50 um grid, DICOM SEG PixelSpacing=[0.05,0.05] mm/px); "
                "covers 386/386 CATfusion LUAD patients. Note: Inception-V4 CNN training included ~19 manually "
                "annotated LUAD WSIs (Section 2.1 of paper)."
            ),
        ),
        ProvenanceRecord(
            resource_id="tcia_sbu_til_maps_saltz2018",
            category="til_map",
            name="TIL-WSI-TCGA (Saltz et al. 2018 Custom CNN Binary TIL maps, sensitivity check)",
            citation=(
                "Saltz, J., Gupta, R., Hou, L., Kurc, T., Singh, P., Nguyen, V., et al. (2018). "
                "Spatial Organization and Molecular Correlation of Tumor-Infiltrating Lymphocytes Using "
                "Deep Learning on Pathology Images. Cell Reports, 23(1), 181-193.e7."
            ),
            identifier="doi:10.1016/j.celrep.2018.03.086 | TCIA doi:10.7937/K9/TCIA.2018.Y75F9W1",
            licence="CC BY 3.0 (original TCIA) / CC BY 4.0 (IDC DICOM harmonization)",
            used_in="Analysis 1",
            notes="Secondary binary TIL map (50x50 um) used as sensitivity check alongside Abousamra 2022 probability maps.",
        ),
        ProvenanceRecord(
            resource_id="idc_tcga_luad_wsi_headers",
            category="dataset",
            name="NCI Imaging Data Commons TCGA-LUAD DICOM Slide Microscopy headers & thumbnails",
            citation=(
                "Fedorov, A., Longabaugh, W. J. R., Pot, D., Clunie, D. A., Pieper, S. D., Gibbs, D. L., "
                "et al. (2023). National Cancer Institute Imaging Data Commons: Toward Transparency, "
                "Reproducibility, and Scalability in Imaging Artificial Intelligence. RadioGraphics, 43(12), e230180."
            ),
            identifier="doi:10.1148/rg.230180 | https://portal.imaging.datacommons.cancer.gov/",
            licence="TCGA Open Access / CC BY 3.0",
            used_in="Analysis 1",
            notes="Supplies exact level-0 PixelSpacing (mm/px), WSI dimensions, and low-res H&E thumbnails for alignment verification.",
        ),
        ProvenanceRecord(
            resource_id="attention_rollout_method",
            category="method",
            name="Attention Rollout for Transformer token importance",
            citation=(
                "Abnar, S., & Zuidema, W. (2020). Quantifying Attention Flow in Transformers. "
                "Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL), 4190-4197."
            ),
            identifier="doi:10.18653/v1/2020.acl-main.385",
            licence="CC BY 4.0",
            used_in="Analysis 1, Analysis 2",
            notes="Used to aggregate multi-layer residual attention from [CLS] to slide patches and genomic tokens.",
        ),
        ProvenanceRecord(
            resource_id="integrated_gradients_method",
            category="method",
            name="Integrated Gradients for end-to-end gene attribution through frozen TabAE -> CATfusion",
            citation=(
                "Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic Attribution for Deep Networks. "
                "Proceedings of the 34th International Conference on Machine Learning (ICML), PMLR 70:3319-3328."
            ),
            identifier="https://proceedings.mlr.press/v70/sundararajan17a.html",
            licence="Open Access",
            used_in="Analysis 2",
            notes="Resolves gene-level sensitivity across the 10,240 input RNA genes despite TabAE's 1,024-gene window bottleneck.",
        ),
        ProvenanceRecord(
            resource_id="prior_immune_cox_baseline",
            category="method",
            name="Prior TCGA-LUAD immune-signature Cox baseline (IL18106 Assignment 1)",
            citation=(
                "Moreanu, A. (2026). Immune signatures as an interpretable survival baseline in TCGA-LUAD "
                "(cDC1, Cytolytic, TLS, MHC-I, Treg). Repository: alexia-moreanu/Capstone (immune_baseline/)."
            ),
            identifier="immune_baseline/immune_signatures.py | immune_baseline/results/luad_immune_scores.tsv",
            licence="MIT (Capstone repository)",
            used_in="Analysis 3",
            notes="Refit on CATfusion's exact 5-fold CV splits (primary on PFI; OS reported as sensitivity check).",
        ),
        ProvenanceRecord(
            resource_id="threshold_top_decile_and_fdr",
            category="threshold",
            name="Within-slide top-decile (90th percentile) attention cutoff & Benjamini-Hochberg FDR",
            citation=(
                "Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical "
                "and Powerful Approach to Multiple Testing. Journal of the Royal Statistical Society: Series B, 57(1), 289-300."
            ),
            identifier="doi:10.1111/j.2517-6161.1995.tb02031.x",
            licence="Standard statistical method",
            used_in="All",
            notes="Top decile = top 10 of 100 patches per slide (pre-specified in assignment design); BH-FDR q < 0.05 across gene sets.",
        ),
    ]
