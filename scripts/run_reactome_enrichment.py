"""Run Reactome Pathway Knowledgebase over-representation analysis (Table 6).

Queries the official Reactome Analysis Service REST API on the 32 catalogued
oncogenic and tumor-suppressor target genes regulated by the 28 key discriminatory
circulating microRNAs (``configs/target_genes_32.json``) and exports both full
JSON results and a curated Table 6 CSV summary.

License/citation: https://reactome.org/license | https://reactome.org/cite
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import pandas as pd

DEFAULT_UA = "highway-bilstm-mced/1.1 (Reactome-ORA-Reproducibility)"


def _get_json(url: str, headers: dict[str, str], data: bytes | None = None, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Reactome ORA pathway enrichment for Table 6.")
    parser.add_argument("--genes-json", default="configs/target_genes_32.json", help="Path to target genes config JSON.")
    parser.add_argument("--output-dir", default="outputs/reactome", help="Output directory.")
    parser.add_argument("--fdr", type=float, default=0.05, help="FDR threshold for enriched pathways.")
    parser.add_argument("--page-size", type=int, default=120, help="Number of top pathways to fetch.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.genes_json, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    genes: list[str] = list(cfg["genes"])
    gene_set = set(genes)
    curated_spec: list[dict[str, str]] = list(cfg.get("curated_pathways", []))

    base_hdr = {"Accept": "application/json", "User-Agent": DEFAULT_UA}
    ver_req = urllib.request.Request(
        "https://reactome.org/ContentService/data/database/version",
        headers={"User-Agent": DEFAULT_UA},
    )
    with urllib.request.urlopen(ver_req, timeout=15) as resp:
        db_version = resp.read().decode("utf-8").strip()

    ora_url = (
        "https://reactome.org/AnalysisService/identifiers/projection"
        f"?pageSize={args.page_size}&page=1&sortBy=ENTITIES_FDR&order=ASC"
        f"&resource=TOTAL&pValue={args.fdr}&includeDisease=true"
    )
    ora_hdr = {**base_hdr, "Content-Type": "text/plain"}
    ora_resp = _get_json(ora_url, headers=ora_hdr, data="\n".join(genes).encode("utf-8"))
    token = ora_resp["summary"]["token"]

    all_pathways = []
    stats_map: dict[str, dict] = {}
    for pw in ora_resp.get("pathways", []):
        ent = pw["entities"]
        rec = {
            "stId": pw["stId"],
            "name": pw["name"],
            "found": ent["found"],
            "total": ent["total"],
            "ratio": ent["ratio"],
            "pValue": ent["pValue"],
            "fdr": ent["fdr"],
            "inDisease": bool(pw.get("inDisease", False)),
        }
        all_pathways.append(rec)
        stats_map[rec["stId"]] = rec

    curated_rows = []
    for item in curated_spec:
        st_id = item["stId"]
        axis = item["axis"]
        if st_id not in stats_map:
            continue
        found_url = f"https://reactome.org/AnalysisService/token/{token}/found/entities/{st_id}?resource=TOTAL"
        found_resp = _get_json(found_url, headers=base_hdr)
        mapped = sorted(
            {
                entry.get("id") or entry.get("identifier") or ""
                for entry in found_resp.get("identifiers", [])
                if (entry.get("id") or entry.get("identifier") or "") in gene_set
            }
        )
        rec = {**stats_map[st_id], "axis": axis, "mapped_genes": mapped}
        curated_rows.append(rec)

    payload = {
        "db_version": db_version,
        "token": token,
        "input_genes": genes,
        "identifiers_not_found": int(ora_resp.get("identifiersNotFound", 0)),
        "pathways_found_total": int(ora_resp.get("pathwaysFound", 0)),
        "top_pathways": all_pathways,
        "curated_table6_pathways": curated_rows,
    }
    json_out = out_dir / "reactome_enrichment.json"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    csv_rows = [
        {
            "Mechanistic_Axis": r["axis"],
            "Reactome_ID": r["stId"],
            "Pathway_Name": r["name"],
            "Entities_Found": r["found"],
            "Entities_Total": r["total"],
            "P_Value": r["pValue"],
            "BH_FDR": r["fdr"],
            "Mapped_Genes_Count": len(r["mapped_genes"]),
            "Mapped_Genes": ", ".join(r["mapped_genes"]),
        }
        for r in curated_rows
    ]
    csv_out = out_dir / "table6_reactome_pathways.csv"
    pd.DataFrame(csv_rows).to_csv(csv_out, index=False)

    print(
        f"Reactome DB v{db_version} | unmapped={payload['identifiers_not_found']} | "
        f"total enriched={payload['pathways_found_total']} | curated saved={len(curated_rows)}"
    )
    print(f"Saved {json_out} and {csv_out}")


if __name__ == "__main__":
    main()
