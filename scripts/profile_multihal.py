"""Profile MultiHal per source benchmark and build a 'clean' subset.

A path is "answer-bearing" if the gold answer (any of DefAn's ';'-separated
alternatives) is recoverable from the decoded KG path labels: content tokens
covered, dates matched after ISO normalisation, numbers matched exactly.

Usage: uv run --with pandas --with python-dateutil python scripts/profile_multihal.py \
           [data/raw/multihal_eng.json] [--write data/processed/multihal_clean_eng.jsonl]
"""
import argparse
import re
from pathlib import Path

import pandas as pd
from dateutil import parser as dparser

CLEAN_SOURCES = ("simpleqa", "halueval", "defan")
STOP = {"the", "and", "was", "for", "with", "that", "his", "her", "its", "are", "from",
        "were", "has", "have", "not", "who", "what", "of", "in", "on", "at", "a", "an", "to", "by"}


def toks(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split()


def iso_dates(s: str) -> set[str]:
    """Dates in the path appear as 2008-01-01T00:00:00Z; keep YYYY, YYYY-MM, YYYY-MM-DD."""
    out = set()
    for y, m, d in re.findall(r"(\d{4})-(\d{2})-(\d{2})T", str(s)):
        out |= {y, f"{y}-{m}", f"{y}-{m}-{d}"}
    return out


def answer_dates(ans: str) -> set[str] | None:
    a = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", ans).strip(" .")
    if not re.search(r"\d{3,4}", a):
        return None
    try:
        dt = dparser.parse(a, default=pd.Timestamp("1900-01-01"), fuzzy=False)
    except (ValueError, OverflowError):
        return None
    has_day = bool(re.search(r"\b\d{1,2}\b", re.sub(r"\d{4}", "", a)))
    has_month = bool(re.search(r"[A-Za-z]{3,}", a)) or has_day
    key = f"{dt.year:04d}" + (f"-{dt.month:02d}" if has_month else "") + (f"-{dt.day:02d}" if has_day else "")
    return {key}


def alt_covered(ans: str, path: str, path_toks: set[str], path_dates: set[str]) -> float:
    d = answer_dates(ans)
    if d and d & path_dates:
        return 1.0
    a = [t for t in toks(ans) if t not in STOP and (len(t) > 2 or t.isdigit())]
    return sum(t in path_toks for t in a) / len(a) if a else 0.0


def coverage(row) -> float:
    path = str(row.trip_labels)
    pt, pdts = set(toks(path)), iso_dates(path)
    alts = [x for x in str(row.output).split(";") if x.strip()] or [str(row.output)]
    return max(alt_covered(x, path, pt, pdts) for x in alts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default="data/raw/multihal_eng.json")
    ap.add_argument("--write", default=None, help="write clean subset (jsonl)")
    args = ap.parse_args()

    df = pd.read_json(args.src)
    df["qid"] = df.id.str.rsplit("_", n=1).str[0]
    df["cov"] = df.apply(coverage, axis=1)
    df["full"] = df["cov"] >= 0.99

    best = df.sort_values(["full", "judged_score", "cov"], ascending=False).groupby("qid").head(1)
    g, b = df.groupby("source_dataset"), best.groupby("source_dataset")
    report = pd.DataFrame({
        "paths": g.size(),
        "questions": g.qid.nunique(),
        "p(path ans-bearing)": g.full.mean().round(2),
        "p(q has ans-bearing path)": b.full.mean().round(2),
        "n clean q": b.full.sum(),
        "ans_len_med": g.output.apply(lambda s: s.astype(str).str.split().str.len().median()),
    }).sort_values("p(q has ans-bearing path)", ascending=False)
    print(f"{len(df)} paths, {df.qid.nunique()} questions\n")
    print(report.to_string())
    print("\nAnswer-bearing rate by answer_type:")
    print(df.groupby(["source_dataset", "answer_type"]).full.mean().round(2).unstack().to_string())

    if args.write:
        clean = best[best.source_dataset.isin(CLEAN_SOURCES) & best.full].drop(columns=["full"])
        out = Path(args.write)
        out.parent.mkdir(parents=True, exist_ok=True)
        clean.to_json(out, orient="records", lines=True, force_ascii=False)
        print(f"\nwrote {len(clean)} questions -> {out}")
        print(clean.groupby(["source_dataset", "domain"]).size().to_string())


if __name__ == "__main__":
    main()
