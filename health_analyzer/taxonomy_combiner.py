"""Combine the Value Creation / Value Delivery / Value Capture result tables into one table.

Two ways to use it:

1. Run all three analyzers one after the other on the same passages.jsonl, keep the three individual
   result tables and additionally write a combined table and a combined evidence table (one row per quote,
   with its page URL):

       python -m health_analyzer.taxonomy_combiner run outputs/passages.jsonl

2. Combine result tables that already exist:

       python -m health_analyzer.taxonomy_combiner combine creation.csv delivery.csv capture.csv -o combined.csv

Tables are joined on "Company Name" (case-, whitespace- and Unicode-insensitive). Companies missing from
one table are kept and get empty cells for that table's columns.
"""

import logging
import os
import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .config import config
from .utils import ensure_output_dir

COMPANY_COL = "Company Name"
URL_COL = "URL"

# (label, module, class name) of the analyzers, in the order their columns appear in the combined table.
# Imported lazily so that combining existing tables needs neither an API key nor the openai package.
ANALYZERS: Tuple[Tuple[str, str, str], ...] = (
    ("value_creation", "analyzer_value_creation", "ValueCreationAnalyzer"),
    ("value_delivery", "analyzer_value_delivery", "ValueDeliveryAnalyzer"),
    ("value_capture", "analyzer_value_capture", "ValueCaptureAnalyzer"),
)


class TaxonomyCombiner:
    """Merges taxonomy result tables by company name and can run the three analyzers end to end."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    # ------------------------------------------------------------------ combining

    @staticmethod
    def _normalise_name(name: str) -> str:
        """Matching key for a company name: NFKC, whitespace collapsed, case-folded."""
        return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(name))).strip().casefold()

    @staticmethod
    def _read_table(path: str) -> pd.DataFrame:
        """Read a result CSV as text. Nothing is turned into NaN, so values such as "None" survive."""
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if COMPANY_COL not in df.columns:
            raise ValueError(f"{path}: missing required column {COMPANY_COL!r} (found: {list(df.columns)})")
        return df

    def _add_match_key(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add a '_key' column. A repeated name is matched n-th occurrence to n-th occurrence, so duplicate
        rows in the inputs never multiply during the merge."""
        df = df.copy()
        norm = df[COMPANY_COL].map(self._normalise_name)
        df["_key"] = list(zip(norm, norm.groupby(norm).cumcount()))
        return df

    def combine_dataframes(self, tables: Sequence[Tuple[str, pd.DataFrame]]) -> pd.DataFrame:
        """Combine (label, table) pairs on Company Name.

        Row order: companies in the order of the first table, then companies that only occur in later tables.
        Column order: Company Name, URL, then every table's remaining columns in the given order. If a column
        name occurs in more than one table, it is suffixed with the table's label to keep all of them.
        """
        if not tables:
            raise ValueError("No tables to combine")

        first_label, first = tables[0]
        combined = self._add_match_key(first)
        seen_columns = set(combined.columns) - {"_key"}
        meta_columns = [COMPANY_COL, URL_COL] if URL_COL in combined.columns else [COMPANY_COL]
        value_columns: List[str] = [c for c in combined.columns if c not in meta_columns + ["_key"]]

        for label, table in tables[1:]:
            table = self._add_match_key(table)

            # Resolve column-name clashes (other than the identity columns) by suffixing the label.
            rename = {}
            for col in table.columns:
                if col in (COMPANY_COL, URL_COL, "_key"):
                    continue
                if col in seen_columns:
                    rename[col] = f"{col} [{label}]"
                    self.logger.warning(f"Column {col!r} also occurs in an earlier table; renamed to {rename[col]!r}")
            table = table.rename(columns=rename)
            new_columns = [c for c in table.columns if c not in (COMPANY_COL, URL_COL, "_key")]
            seen_columns.update(new_columns)
            value_columns += new_columns

            # Companies and URLs from this table are used where the earlier tables do not have the company.
            right_meta = table[["_key", COMPANY_COL] + ([URL_COL] if URL_COL in table.columns else [])]
            right_meta = right_meta.rename(columns={COMPANY_COL: f"{COMPANY_COL}_r", URL_COL: f"{URL_COL}_r"})
            merged = combined.merge(table[["_key"] + new_columns], on="_key", how="outer", sort=False)
            merged = merged.merge(right_meta, on="_key", how="left", sort=False)

            # An outer merge sorts the keys; restore "earlier tables first, then newcomers" order.
            known = set(combined["_key"])
            order = list(combined["_key"]) + [k for k in table["_key"] if k not in known]
            rank = {k: i for i, k in enumerate(order)}
            merged = merged.iloc[merged["_key"].map(rank).argsort(kind="stable")].reset_index(drop=True)

            missing_left = merged[COMPANY_COL].isna()
            merged.loc[missing_left, COMPANY_COL] = merged.loc[missing_left, f"{COMPANY_COL}_r"]
            if f"{URL_COL}_r" in merged.columns:
                if URL_COL not in merged.columns:
                    merged[URL_COL] = pd.NA
                    meta_columns.append(URL_COL)
                no_url = merged[URL_COL].isna() | (merged[URL_COL].astype(str).str.strip() == "")
                merged.loc[no_url, URL_COL] = merged.loc[no_url, f"{URL_COL}_r"]
            merged = merged.drop(columns=[c for c in (f"{COMPANY_COL}_r", f"{URL_COL}_r") if c in merged.columns])

            self._report_unmatched(first_label, combined, label, table)
            combined = merged

        combined = combined.drop(columns="_key").fillna("")
        return combined[meta_columns + value_columns].reset_index(drop=True)

    def _report_unmatched(self, left_label: str, left: pd.DataFrame, right_label: str, right: pd.DataFrame) -> None:
        only_left = left.loc[~left["_key"].isin(right["_key"]), COMPANY_COL].tolist()
        only_right = right.loc[~right["_key"].isin(left["_key"]), COMPANY_COL].tolist()
        if only_left:
            self.logger.warning(f"Not in {right_label} (left empty): {only_left}")
        if only_right:
            self.logger.warning(f"Only in {right_label}, not in the earlier tables: {only_right}")

    def combine_csvs(self, input_files: Sequence[str], output_file: str, labels: Optional[Sequence[str]] = None) -> str:
        """Combine existing result CSVs on Company Name and write the combined CSV. Returns its path."""
        if labels is None:
            labels = [os.path.splitext(os.path.basename(p))[0] for p in input_files]
        tables = [(label, self._read_table(path)) for label, path in zip(labels, input_files)]

        combined = self.combine_dataframes(tables)

        ensure_output_dir(os.path.dirname(os.path.abspath(output_file)))
        combined.to_csv(output_file, index=False, encoding="utf-8-sig")  # BOM: Excel shows umlauts correctly
        self.logger.info(f"Combined table ({len(combined)} companies, {len(combined.columns)} columns) saved to {output_file}")
        return output_file

    # ------------------------------------------------------------------ running

    @staticmethod
    def _analyzer_class(module: str, class_name: str):
        import importlib

        return getattr(importlib.import_module(f".{module}", package=__package__), class_name)

    def combine_evidence_csvs(self, evidence_files: Sequence[str], output_file: str) -> str:
        """Stack the evidence tables of the three analyzers (they share their columns) into one CSV."""
        frames = [pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig") for path in evidence_files]
        combined = pd.concat(frames, ignore_index=True)
        ensure_output_dir(os.path.dirname(os.path.abspath(output_file)))
        combined.to_csv(output_file, index=False, encoding="utf-8-sig")
        self.logger.info(f"Combined evidence table ({len(combined)} quotes) saved to {output_file}")
        return output_file

    def run_all(
        self,
        input_file: str,
        output_dir: Optional[str] = None,
        prefix: Optional[str] = None,
        combined_output: Optional[str] = None,
    ) -> Dict[str, str]:
        """Run Value Creation, Value Delivery and Value Capture one after the other on the same input.

        `input_file` is a passages.jsonl (or a legacy CSV with a summarized_text column).
        Writes the three individual tables ("<prefix>_value_creation.csv", ...) with their evidence tables
        ("<prefix>_value_creation_evidence.csv", ...), plus the combined table ("<prefix>_value_combined.csv")
        and the combined evidence table ("<prefix>_value_evidence.csv") into output_dir.
        `prefix` defaults to the input file's name.
        Each table is saved as soon as its analyzer is done, so a failure in a later analyzer does not
        lose earlier results (they can still be merged later with combine_csvs).

        Returns {"value_creation": path, "value_delivery": path, "value_capture": path, "combined": path,
        "evidence": path}.
        """
        from .taxonomy_base import evidence_table_path, run_analysis_pipeline

        output_dir = output_dir or config.output_dir
        prefix = prefix or os.path.splitext(os.path.basename(input_file))[0]

        paths: Dict[str, str] = {}
        for label, module, class_name in ANALYZERS:
            analyzer_cls = self._analyzer_class(module, class_name)
            target = os.path.join(output_dir, f"{prefix}_{label}.csv")
            self.logger.info(f"Running {analyzer_cls.analysis_name} analysis ({len(paths) + 1}/{len(ANALYZERS)})")
            paths[label] = run_analysis_pipeline(analyzer_cls, input_file, target)

        combined_output = combined_output or os.path.join(output_dir, f"{prefix}_value_combined.csv")
        paths["combined"] = self.combine_csvs(
            [paths[label] for label, _, _ in ANALYZERS], combined_output, labels=[label for label, _, _ in ANALYZERS]
        )
        paths["evidence"] = self.combine_evidence_csvs(
            [evidence_table_path(paths[label]) for label, _, _ in ANALYZERS],
            os.path.join(output_dir, f"{prefix}_value_evidence.csv"),
        )
        return paths


def run_combined_analysis_pipeline(
    input_file: str,
    output_dir: Optional[str] = None,
    prefix: Optional[str] = None,
    combined_output: Optional[str] = None,
) -> Dict[str, str]:
    """Run all three analyzers on one passages.jsonl; write the three tables, a combined table and the evidence."""
    return TaxonomyCombiner().run_all(input_file, output_dir, prefix, combined_output)


def combine_result_tables(input_files: Sequence[str], output_file: str) -> str:
    """Combine already existing result tables on Company Name. Returns the output path."""
    return TaxonomyCombiner().combine_csvs(input_files, output_file)


def main() -> None:
    import argparse
    import sys

    from .utils import setup_logging

    parser = argparse.ArgumentParser(description="Health Data Intermediaries - Value Creation/Delivery/Capture combiner")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run all three analyzers on one passages.jsonl, then combine the results")
    run.add_argument("input_file", help="passages.jsonl from the selection stage (or a CSV with a summarized_text column)")
    run.add_argument("-d", "--output-dir", help="Directory for the four output files (default: configured output dir)")
    run.add_argument("-p", "--prefix", help="File name prefix (default: name of the input file)")
    run.add_argument("-o", "--combined-output", help="Path of the combined CSV (default: <output-dir>/<prefix>_value_combined.csv)")
    run.add_argument("--api-key", help="Academic Cloud API key")

    comb = sub.add_parser("combine", help="Combine existing result CSVs by Company Name")
    comb.add_argument("inputs", nargs="+", help="Result CSVs to combine, in the column order wanted")
    comb.add_argument("-o", "--output", required=True, help="Path of the combined CSV")

    args = parser.parse_args()
    setup_logging(args.log_level)

    try:
        if args.command == "run":
            if args.api_key:
                config.academic_cloud_api_key = args.api_key
            paths = run_combined_analysis_pipeline(args.input_file, args.output_dir, args.prefix, args.combined_output)
            for name, path in paths.items():
                print(f"{name}: {path}")
        else:
            print(f"combined: {combine_result_tables(args.inputs, args.output)}")
    except Exception as e:
        print(f"Failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
