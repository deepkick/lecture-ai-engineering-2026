"""第9回 宿題（発展）: 変更前と変更後の metrics（scripts.lec09_collect の CSV）を、質問ごとに比べる。

qid で前後を結びつけ、lectures/09/results/compare_before_after.csv に質問ごとの前後と差を書く。
最後に、かかった時間とトークン数について、前後それぞれの合計・平均・中央値・最小〜最大と、
質問ごとの差の中央値、減った質問の数を表示する。

使い方:
    uv run python -m scripts.lec09_compare \
        --before lectures/09/results/metrics_before.csv --after lectures/09/results/metrics_after.csv

    # 同じ条件の2回どうしなど、別の組を比べるときは --out で出力先を変える（既定の CSV を上書きしない）
    uv run python -m scripts.lec09_compare \
        --before lectures/09/results/metrics_before.csv --after lectures/09/results/metrics_before2.csv \
        --out lectures/09/results/compare_before_before2.csv

表示の「変更前」は --before に渡した側、「変更後」は --after に渡した側を指す。差はすべて「変更後 − 変更前」。マイナスなら減っている。
片方にしかない質問と、片方の値が空の質問は、その量の比較から外す（外したことは表示する）。

入力の metrics には数と種類しか入っていないので、ここでも教材の本文・回答の本文・検索の言葉は
書き出さない。標準ライブラリだけで書いてある。
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "lectures" / "09" / "results"
OUT_NAME = "compare_before_after.csv"

METRICS = ["elapsed_s", "input_tokens", "output_tokens", "n_results", "n_results_visible",
           "n_citations", "displayed_chars"]
SUMMARY_METRICS = ["elapsed_s", "input_tokens", "output_tokens"]
FLOAT_METRICS = {"elapsed_s"}
CSV_COLUMNS = ["qid"] + [f"{metric}_{suffix}" for metric in METRICS for suffix in ("before", "after", "diff")]


def read_metrics(path: Path) -> dict[str, dict]:
    """metrics の CSV を qid → 行 にして返す（同じ qid が複数あれば最後の行）。"""
    with path.open(encoding="utf-8", newline="") as file:
        return {row["qid"]: row for row in csv.DictReader(file)}


def _value(row: dict, metric: str) -> float | int | None:
    text = (row.get(metric) or "").strip()
    if text == "":
        return None
    return float(text) if metric in FLOAT_METRICS else int(float(text))


def _diff(before: float | int | None, after: float | int | None, metric: str) -> float | int | None:
    if before is None or after is None:
        return None
    return round(after - before, 1) if metric in FLOAT_METRICS else after - before


def compare(before: dict[str, dict], after: dict[str, dict]) -> tuple[list[dict], list[str], list[str]]:
    """前後の両方にある質問について、量ごとの前・後・差の行を作る（変更前の並び順）。

    行と、変更前にしかない qid、変更後にしかない qid を返す。
    """
    rows = []
    for qid, before_row in before.items():
        if qid not in after:
            continue
        row: dict = {"qid": qid}
        for metric in METRICS:
            b, a = _value(before_row, metric), _value(after[qid], metric)
            row[f"{metric}_before"] = b
            row[f"{metric}_after"] = a
            row[f"{metric}_diff"] = _diff(b, a, metric)
        rows.append(row)
    only_before = [qid for qid in before if qid not in after]
    only_after = [qid for qid in after if qid not in before]
    return rows, only_before, only_after


def write_compare(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: "" if row[column] is None else row[column] for column in CSV_COLUMNS})


def _stats(values: list[float]) -> dict:
    return {"total": sum(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def summarize(rows: list[dict]) -> dict[str, dict]:
    """elapsed_s・input_tokens・output_tokens ごとに、前後の統計と、質問ごとの差のまとめを返す。

    前後の両方に値がある質問だけを使う（前後で同じ質問の集まりを比べるため）。
    """
    summary = {}
    for metric in SUMMARY_METRICS:
        paired = [row for row in rows if row[f"{metric}_diff"] is not None]
        if not paired:
            continue
        diffs = [row[f"{metric}_diff"] for row in paired]
        summary[metric] = {
            "n": len(paired),
            "before": _stats([row[f"{metric}_before"] for row in paired]),
            "after": _stats([row[f"{metric}_after"] for row in paired]),
            "diff_median": statistics.median(diffs),
            "decreased": sum(1 for diff in diffs if diff < 0),
            "increased": sum(1 for diff in diffs if diff > 0),
            "same": sum(1 for diff in diffs if diff == 0),
        }
    return summary


def _number(value: float, metric: str, *, signed: bool = False) -> str:
    sign = "+" if signed else ""
    return f"{value:{sign}.1f}" if metric in FLOAT_METRICS else f"{value:{sign},.0f}"


def _stats_line(name: str, stats: dict, metric: str) -> str:
    return (f"  {name}  合計 {_number(stats['total'], metric)}  平均 {_number(stats['mean'], metric)}  "
            f"中央値 {_number(stats['median'], metric)}  "
            f"最小〜最大 {_number(stats['min'], metric)}〜{_number(stats['max'], metric)}")


def print_summary(rows: list[dict]) -> None:
    for metric, item in summarize(rows).items():
        total_diff = item["after"]["total"] - item["before"]["total"]
        ratio = f"、{total_diff / item['before']['total']:+.1%}" if item["before"]["total"] else ""
        print(f"{metric}（{item['n']} 問）")
        print(_stats_line("変更前", item["before"], metric))
        print(_stats_line("変更後", item["after"], metric))
        print(f"  合計の差（変更後 − 変更前）: {_number(total_diff, metric, signed=True)}{ratio}")
        print(f"  問題ごとの差の中央値: {_number(item['diff_median'], metric, signed=True)}  "
              f"減った {item['decreased']} 問 / 増えた {item['increased']} 問 / 同じ {item['same']} 問")


def print_versions(before: dict[str, dict], after: dict[str, dict]) -> None:
    """model と prompt_sha が、前後のすべての行で同じかを表示する。"""
    for column in ("model", "prompt_sha"):
        values = sorted({row.get(column, "") for rows in (before, after) for row in rows.values()} - {""})
        same = "前後のすべての行で同じ" if len(values) == 1 else f"{len(values)} 種類ある"
        print(f"{column}: {', '.join(values) if values else '（なし）'}（{same}）")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第9回: 変更前と変更後の metrics を質問ごとに比べる")
    parser.add_argument("--before", required=True, type=Path, help="変更前の metrics の CSV")
    parser.add_argument("--after", required=True, type=Path, help="変更後の metrics の CSV")
    parser.add_argument("--out", type=Path,
                        help=f"比較の CSV の出力先（既定: lectures/09/results/{OUT_NAME}）")
    args = parser.parse_args(argv)

    before, after = read_metrics(args.before), read_metrics(args.after)
    rows, only_before, only_after = compare(before, after)
    if not rows:
        print("前後の両方にある質問がない。")
        return 1

    out_path = args.out if args.out is not None else RESULTS / OUT_NAME
    write_compare(rows, out_path)
    try:
        shown = out_path.resolve().relative_to(ROOT)
    except ValueError:
        shown = out_path
    print(f"出力: {shown}（{len(rows)} 問）")
    if only_before:
        print(f"注意: 変更前にしかない質問（比較から外した）: {', '.join(only_before)}")
    if only_after:
        print(f"注意: 変更後にしかない質問（比較から外した）: {', '.join(only_after)}")
    print_summary(rows)
    print_versions(before, after)
    return 0


if __name__ == "__main__":
    sys.exit(main())
