"""Curated immune and non-immune control gene sets with verifiable provenance.

Every gene set used in Analysis 2 is defined from a cited primary publication or
official MSigDB JSON download (cached under `data/immune_interpretability/cache/msigdb/`),
audited for exact overlap with CATfusion's 10,240 CV-selected RNA-seq genes, and
registered in `ProvenanceRegistry`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from immune_interpretability.data_fetch import DEFAULT_CACHE_DIR
from immune_interpretability.provenance import ProvenanceRecord, ProvenanceRegistry

MSIGDB_DOWNLOAD_URL = (
    "https://www.gsea-msigdb.org/gsea/msigdb/human/download_geneset.jsp"
    "?geneSetName={name}&fileType=json"
)


@dataclass(frozen=True)
class GeneSetSpec:
    """One curated gene set with biological group and full bibliographic provenance."""

    set_id: str
    display_name: str
    group: str  # "immune" or "control"
    genes: tuple[str, ...]
    citation: str
    identifier: str
    licence: str
    notes: str = ""


def _load_or_fetch_msigdb(set_name: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> tuple[str, ...]:
    """Read official MSigDB JSON gene symbols from disk cache (or download once)."""
    msig_dir = cache_dir / "msigdb"
    msig_dir.mkdir(parents=True, exist_ok=True)
    json_path = msig_dir / f"{set_name}.json"
    if not json_path.exists():
        resp = requests.get(MSIGDB_DOWNLOAD_URL.format(name=set_name), timeout=30)
        resp.raise_for_status()
        json_path.write_text(json.dumps(resp.json(), indent=2), encoding="utf-8")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    return tuple(sorted(set(str(g) for g in payload[set_name]["geneSymbols"])))


def get_curated_gene_sets(cache_dir: Path = DEFAULT_CACHE_DIR) -> list[GeneSetSpec]:
    """Return the 5 immune gene sets and 3 non-immune discriminating control gene sets.

    All symbols are verified verbatim against their cited primary papers or official
    MSigDB JSON files.
    """
    # --- 1. Cytotoxicity / effector (Danaher et al., 2017, JITC 5:18, Table 1, PMC5319024;
    #        subsumes Rooney et al., 2015, Cell 160:48-61 cytolytic pair GZMA + PRF1) ---
    cytotoxic_genes = (
        "CTSW", "GNLY", "GZMA", "GZMB", "GZMH",
        "KLRB1", "KLRD1", "KLRK1", "NKG7", "PRF1",
    )

    # --- 2. T-cell exhaustion / terminal differentiation:
    #        Core NSCLC/HCC CD8 exhaustion markers (Guo et al., 2018, Nat Med 24:978, PMID 29942094;
    #        Zheng et al., 2017, Cell 169:1342, PMID 28622514) union Danaher et al. (2017)
    #        Table 1 Exhausted CD8 (LAG3, CD244, EOMES, PTGER4). ---
    exhaustion_genes = tuple(
        sorted(
            {
                "PDCD1", "CTLA4", "LAG3", "HAVCR2", "TIGIT", "LAYN", "ENTPD1", "TOX",
                "CD244", "EOMES", "PTGER4",
            }
        )
    )

    # --- 3. Antigen processing & presentation (MSigDB KEGG M16004) ---
    app_genes = _load_or_fetch_msigdb("KEGG_ANTIGEN_PROCESSING_AND_PRESENTATION", cache_dir)

    # --- 4. Tertiary lymphoid structure (TLS) + cDC1-TLS maintenance axis:
    #        Coppola et al. (2011) Am J Pathol 179:37 (PMC3123872, 12-chemokine TLS signature)
    #        union Cabrita et al. (2020) Nature 577:561 (PMID 31942071, 9-gene TLS signature)
    #        union Mattiuz et al. (2024) bioRxiv 10.1101/2024.12.27.628014 cDC1-TLS axis
    #        (CLEC9A, XCR1, BATF3, LAMP3, MS4A1, CCR7, CD40, CD86). ---
    tls_genes = tuple(
        sorted(
            {
                # Coppola et al. (2011) 12-chemokine TLS signature
                "CCL2", "CCL3", "CCL4", "CCL5", "CCL8", "CCL18",
                "CCL19", "CCL21", "CXCL9", "CXCL10", "CXCL11", "CXCL13",
                # Cabrita et al. (2020) 9-gene TLS signature
                "CD79B", "CD1D", "CCR6", "LAT", "SKAP1", "CETP", "EIF1AY", "RBP5", "PTGDS",
                # Mattiuz et al. (2024) mature cDC1 / TLS stromal-hub maintenance markers
                "CLEC9A", "XCR1", "BATF3", "LAMP3", "MS4A1", "CCR7", "CD40", "CD86",
            }
        )
    )

    # --- 5. Myeloid / macrophage (MSigDB GOBP M13410) ---
    myeloid_genes = _load_or_fetch_msigdb("GOBP_MACROPHAGE_ACTIVATION", cache_dir)

    # --- 6. Control 1: Proliferation / cell cycle (MSigDB Hallmark M5901) ---
    prolif_genes = _load_or_fetch_msigdb("HALLMARK_G2M_CHECKPOINT", cache_dir)

    # --- 7. Control 2: Hypoxia (MSigDB Hallmark M5891) ---
    hypoxia_genes = _load_or_fetch_msigdb("HALLMARK_HYPOXIA", cache_dir)

    # --- 8. Control 3: Stromal / ECM (MSigDB Naba Core Matrisome M5884) ---
    stromal_genes = _load_or_fetch_msigdb("NABA_CORE_MATRISOME", cache_dir)

    return [
        GeneSetSpec(
            set_id="immune_cytotoxicity",
            display_name="Cytotoxicity / Effector",
            group="immune",
            genes=cytotoxic_genes,
            citation=(
                "Danaher, P., Warren, S., Dennis, L., D'Amico, L., White, A., Disis, M. L., et al. (2017). "
                "Gene expression markers of Tumor Infiltrating Leukocytes. J Immunother Cancer, 5, 18 "
                "(Table 1 Cytotoxic cells; subsumes Rooney et al., 2015, Cell, 160:48-61 GZMA/PRF1)."
            ),
            identifier="doi:10.1186/s40425-017-0215-8 | PMC5319024",
            licence="CC BY 4.0",
            notes="10 canonical NK/CD8 cytolytic effector genes.",
        ),
        GeneSetSpec(
            set_id="immune_exhaustion",
            display_name="T-cell Exhaustion",
            group="immune",
            genes=exhaustion_genes,
            citation=(
                "Guo, X., Zhang, Y., Zheng, L., Zheng, C., Song, J., Zhang, Q., et al. (2018). Global "
                "characterization of T cells in non-small-cell lung cancer by single-cell sequencing. "
                "Nature Medicine, 24(7), 978-985; Zheng, C., et al. (2017). Cell, 169(7), 1342-1356; "
                "Danaher, P., et al. (2017). J Immunother Cancer, 5, 18 (Table 1 Exhausted CD8)."
            ),
            identifier="PMID:29942094 | PMID:28622514 | PMC5319024",
            licence="Published literature marker set",
            notes="11 coinhibitory receptor and terminal-differentiation markers.",
        ),
        GeneSetSpec(
            set_id="immune_app",
            display_name="Antigen Processing & Pres.",
            group="immune",
            genes=app_genes,
            citation=(
                "Kanehisa, M., & Goto, S. (2000). KEGG: Kyoto Encyclopedia of Genes and Genomes. "
                "Nucleic Acids Research, 28(1), 27-30; MSigDB C2:CP:KEGG_LEGACY."
            ),
            identifier="MSigDB:M16004 (KEGG_ANTIGEN_PROCESSING_AND_PRESENTATION)",
            licence="MSigDB / KEGG Legacy (CC BY 4.0 via MSigDB)",
            notes="Note: core MHC-I genes (HLA-A/B/C, B2M, TAP1) are absent from CATfusion's 10,240 high-CV RNA genes.",
        ),
        GeneSetSpec(
            set_id="immune_tls",
            display_name="Tertiary Lymphoid Structure",
            group="immune",
            genes=tls_genes,
            citation=(
                "Coppola, D., Nebozhyn, M., Khalil, F., Dai, H., Yeatman, T., Loboda, A., & Mulé, J. J. (2011). "
                "Am J Pathol, 179(1), 37-45 (12-chemokine TLS); Cabrita, R., et al. (2020). Nature, 577, 561-565 "
                "(9-gene TLS); Mattiuz, R., et al. (2024). Dendritic cells type 1 control the formation, "
                "maintenance, and function of tertiary lymphoid structures in cancer. bioRxiv."
            ),
            identifier="PMC3123872 | PMID:31942071 | bioRxiv:10.1101/2024.12.27.628014",
            licence="Published literature marker set / bioRxiv preprint",
            notes="29-gene union of 12-chemokine TLS, 9-gene TLS, and cDC1-TLS maintenance axis (Session 12).",
        ),
        GeneSetSpec(
            set_id="immune_myeloid",
            display_name="Myeloid / Macrophage",
            group="immune",
            genes=myeloid_genes,
            citation=(
                "Ashburner, M., et al. (2000). Gene Ontology: tool for the unification of biology. "
                "Nature Genetics, 25(1), 25-29; MSigDB C5:GO:BP (GO:0042116)."
            ),
            identifier="MSigDB:M13410 (GOBP_MACROPHAGE_ACTIVATION)",
            licence="CC BY 4.0 (Gene Ontology / MSigDB)",
            notes="103 macrophage activation and myeloid innate immunity genes.",
        ),
        GeneSetSpec(
            set_id="control_proliferation",
            display_name="Proliferation / Cell Cycle",
            group="control",
            genes=prolif_genes,
            citation=(
                "Liberzon, A., Birger, C., Thorvaldsdóttir, H., Ghandi, M., Mesirov, J. P., & Tamayo, P. (2015). "
                "The Molecular Signatures Database Hallmark Gene Set Collection. Cell Systems, 1(6), 417-425."
            ),
            identifier="MSigDB:M5901 (HALLMARK_G2M_CHECKPOINT) | PMID:26771021",
            licence="CC BY 4.0 (MSigDB Hallmark)",
            notes="Non-immune discriminating control; only 26/200 survive CATfusion's top-10,240 CV filter.",
        ),
        GeneSetSpec(
            set_id="control_hypoxia",
            display_name="Hypoxia",
            group="control",
            genes=hypoxia_genes,
            citation=(
                "Liberzon, A., Birger, C., Thorvaldsdóttir, H., Ghandi, M., Mesirov, J. P., & Tamayo, P. (2015). "
                "The Molecular Signatures Database Hallmark Gene Set Collection. Cell Systems, 1(6), 417-425."
            ),
            identifier="MSigDB:M5891 (HALLMARK_HYPOXIA) | PMID:26771021",
            licence="CC BY 4.0 (MSigDB Hallmark)",
            notes="Non-immune discriminating control (tumour-intrinsic metabolic/hypoxic stress).",
        ),
        GeneSetSpec(
            set_id="control_stromal",
            display_name="Stromal / ECM",
            group="control",
            genes=stromal_genes,
            citation=(
                "Naba, A., Clauser, K. R., Hoersch, S., Liu, H., Carr, S. A., & Hynes, R. O. (2012). "
                "The Matrisome: In Silico Definition and In Vivo Characterization by Proteomics of Normal "
                "and Tumor Extracellular Matrices. Mol Cell Proteomics, 11(4), M111.014647."
            ),
            identifier="MSigDB:M5884 (NABA_CORE_MATRISOME) | PMID:22159717",
            licence="CC BY 4.0 (MSigDB C2:CP)",
            notes="Non-immune discriminating control (core extracellular matrix / stromal remodelling).",
        ),
    ]


def register_gene_set_provenance(
    registry: ProvenanceRegistry,
    gene_sets: list[GeneSetSpec],
) -> None:
    """Register every curated gene set into the central ProvenanceRegistry."""
    for gs in gene_sets:
        registry.register(
            ProvenanceRecord(
                resource_id=f"geneset_{gs.set_id}",
                category="gene_set",
                name=f"{gs.display_name} ({gs.group}, n={len(gs.genes)} genes)",
                citation=gs.citation,
                identifier=gs.identifier,
                licence=gs.licence,
                used_in="Analysis 2, Analysis 3",
                notes=gs.notes,
            )
        )


def audit_gene_set_coverage(
    gene_sets: list[GeneSetSpec],
    rna_genes: list[str],
    xena_stats_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Report exact overlap of each gene set with CATfusion's 10,240 RNA genes & Xena stats."""
    gene_to_idx = {g: i for i, g in enumerate(rna_genes)}
    xena_set = set(xena_stats_df["gene"].astype(str)) if xena_stats_df is not None else None

    rows = []
    for gs in gene_sets:
        present = [g for g in gs.genes if g in gene_to_idx]
        missing = [g for g in gs.genes if g not in gene_to_idx]
        if xena_set is not None:
            present_both = [g for g in present if g in xena_set]
        else:
            present_both = present
        windows_hit = sorted({gene_to_idx[g] // 1024 for g in present_both})
        rows.append(
            {
                "set_id": gs.set_id,
                "display_name": gs.display_name,
                "group": gs.group,
                "n_curated": len(gs.genes),
                "n_in_catfusion_10240": len(present),
                "n_matched_for_bg": len(present_both),
                "coverage_pct": round(100.0 * len(present) / max(1, len(gs.genes)), 1),
                "n_rna_windows_spanned": len(windows_hit),
                "rna_windows": ",".join(str(w) for w in windows_hit),
                "sample_missing": ",".join(missing[:8]),
            }
        )
    return pd.DataFrame(rows)
