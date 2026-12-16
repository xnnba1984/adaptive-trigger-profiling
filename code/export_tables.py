"""Write every result table of the article, its Supplementary Information and the extended methods and results as a
CSV file.

Reads results/numbers/NUMBERS.json (written by make_numbers.py) and writes results/tables/<table>.csv, with a Panel
column for the data set, and results/tables/INDEX.csv, which lists where each table appears.
Usage: python code/export_tables.py
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = f"{ROOT}/results/numbers/NUMBERS.json"
OUT = f"{ROOT}/results/tables"

# table id: (article, Supplementary Information, extended methods and results, title)
INDEX = {
    "T1": ("Table 1", "", "", "Characteristics of the Three Data Sets"),
    "T2": ("Table 2", "", "", "Performance of the Adaptive Test and Comparison Strategies With Eight Sounds"),
    "T3": ("Table 3", "", "", "Performance at Different Miss Costs With Eight Sounds"),
    "S_KW": ("", "", "Table E1", "Keyword Dictionary for the Free-Text Trigger Lists in the Enzler Data"),
    "S_PRIMARY": ("", "Table S1", "Table E2", "Primary Comparison of the Adaptive Test With the Accuracy-Optimized Fixed Form"),
    "S_PERSON": ("", "", "Table E3", "Distribution of High-Distress Plays Over People"),
    "S_UNPL": ("", "Table S2", "Table E4", "Sensitivity, Accuracy, and Misclassifications on Unplayed Sounds"),
    "S_BASIC": ("", "Table S3", "Table E5", "Percentile and Basic Bootstrap Intervals for the Primary Comparison"),
    "S_BASIC_ALL_FGV": ("", "", "Table E6", "Percentile and Basic Bootstrap Intervals for the Expanded Set of Comparisons in the Andermane Data"),
    "S_BASIC_ALL_ENZLER": ("", "", "Table E7", "Percentile and Basic Bootstrap Intervals for the Expanded Set of Comparisons in the Enzler Data"),
    "S_BASIC_ALL_IADS": ("", "", "Table E8", "Percentile and Basic Bootstrap Intervals for the Expanded Set of Comparisons in the Trumbull Data"),
    "S_K": ("", "", "Table E9", "Adaptive Test and Accuracy-Optimized Fixed Form at Each Test Length"),
    "S_T12": ("", "", "Table E10", "Performance of the Adaptive Test and Comparison Strategies With 12 Sounds"),
    "S_LAM": ("", "", "Table E11", "Exposure Penalty, Misclassifications, and High-Distress Plays With Eight Sounds"),
    "S_MISS_COST": ("", "", "Table E12", "Performance at All Miss Costs With Eight Sounds"),
    "S_MATCH": ("", "Table S4", "Table E13", "Comparisons at Matched False Alarms, at Matched Sensitivity, and With the Full Set"),
    "S_CAL": ("", "Table S5", "Table E14", "Calibration of the Posterior Trigger Probabilities"),
    "S_RECAL": ("", "Table S6", "Table E15", "Adaptive Test Before and After Recalibration With Eight Sounds"),
    "S_RECAL_LOSS": ("", "", "Table E16", "Change in the Adaptive Test's Weighted Loss After Recalibration With Eight Sounds"),
    "S_ROB": ("", "Table S7", "Table E17", "Sensitivity Analyses for the Comparison With the Accuracy-Optimized Fixed Form"),
    "S_GRID": ("", "", "Table E18", "Reductions in Misclassifications and High-Distress Plays Across Thresholds and Penalties in the Andermane Data"),
    "S_FACTOR": ("", "", "Table E19", "Comparison With the Accuracy-Optimized Fixed Form Under the Main and Factor-Model Covariances With Eight Sounds"),
    "S_DAILY": ("", "Table S8", "Table E20", "Cross-Validated Variance Explained in the Sussex Misophonia Scale, Andermane Data"),
    "S_RT": ("", "", "Table E21", "Computation Time of the Adaptive Test"),
}


def main():
    tables = json.load(open(SRC, encoding="utf-8"))["tables"]
    missing = sorted(set(INDEX) - set(tables))
    if missing:
        raise SystemExit(f"tables missing from {SRC}: {missing}")
    os.makedirs(OUT, exist_ok=True)
    for tid in INDEX:
        t = tables[tid]
        has_panels = any(isinstance(r, dict) for r in t["rows"])
        with open(f"{OUT}/{tid}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow((["Panel"] if has_panels else []) + list(t["header"]))
            panel = ""
            for r in t["rows"]:
                if isinstance(r, dict):
                    panel = r.get("panel", "")
                    continue
                w.writerow(([panel] if has_panels else []) + [str(x).replace("*", "").replace("\u00a0", " ") for x in r])
    with open(f"{OUT}/INDEX.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "article", "supplementary_information", "extended_methods_and_results", "title"])
        for tid, (art, si, ext, title) in INDEX.items():
            w.writerow([f"{tid}.csv", art, si, ext, title])
    print(f"wrote {len(INDEX)} tables and INDEX.csv to {OUT}")


if __name__ == "__main__":
    main()
