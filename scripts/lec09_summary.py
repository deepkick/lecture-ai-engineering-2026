"""第9回 宿題（発展）: 複数回の計測（scripts.lec09_collect の metrics）を、1回1行の表にまとめる。

同じ条件で2回ずつ測ったとき（before・before2・after・after2）に、条件の違いによる差と、
同じ条件どうしの揺れを並べて見るための表。metrics ごとに次を出す。

    input_tokens・output_tokens・elapsed_s の中央値と合計
    根拠の申告がない問の数（answer_type が空の行）
    引用が0件の問の数（n_citations が 0 の行）

使い方:
    uv run python -m scripts.lec09_summary                 # before・before2・after・after2 の4つ
    uv run python -m scripts.lec09_summary --metrics lectures/09/results/metrics_before.csv ...

出力: lectures/09/results/summary_4runs.csv（--out で変えられる）と、同じ内容の表の表示。

トレースに結びつかなかった行（model が空の行）は、どの数にも入れない（n_questions にも入らない）。
入力の metrics には数と種類しか入っていないので、ここでも教材の本文・回答の本文・検索の言葉は
書き出さない。標準ライブラリだけで書いてある。
"""

import argparse
import csv
import statistics
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "lectures" / "09" / "results"
OUT_NAME = "summary_4runs.csv"
DEFAULT_LABELS = ["before", "before2", "after", "after2"]

QUANTITIES = ["input_tokens", "output_tokens", "elapsed_s"]
FLOAT_QUANTITIES = {"elapsed_s"}
CSV_COLUMNS = (["label", "n_questions"]
               + [f"{quantity}_{kind}" for quantity in QUANTITIES for kind in ("median", "total")]
               + ["n_no_declaration", "n_zero_citations", "model", "prompt_sha"])
HEADERS = {
    "label": "label", "n_questions": "問数",
    "input_tokens_median": "入力 中央値", "input_tokens_total": "入力 合計",
    "output_tokens_median": "出力 中央値", "output_tokens_total": "出力 合計",
    "elapsed_s_median": "秒 中央値", "elapsed_s_total": "秒 合計",
    "n_no_declaration": "申告なし", "n_zero_citations": "引用0件",
}


def read_metrics(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _clean(value: float, quantity: str) -> float | int:
    """elapsed_s は小数1桁、トークン数は整数になるならそうする（中央値が .5 になる場合はそのまま）。"""
    if quantity in FLOAT_QUANTITIES:
        return round(value, 1)
    return int(value) if float(value).is_integer() else value


def summarize(rows: list[dict], label: str) -> dict:
    """1回の計測ぶんの metrics の行から、表の1行を作る。"""
    traced = [row for row in rows if row.get("model")]
    summary: dict = {"label": label, "n_questions": len(traced)}
    for quantity in QUANTITIES:
        values = [float(row[quantity]) for row in traced if row.get(quantity, "") != ""]
        summary[f"{quantity}_median"] = _clean(statistics.median(values), quantity) if values else ""
        summary[f"{quantity}_total"] = _clean(sum(values), quantity) if values else ""
    summary["n_no_declaration"] = sum(1 for row in traced if not row.get("answer_type"))
    summary["n_zero_citations"] = sum(1 for row in traced if int(row.get("n_citations") or 0) == 0)
    for column in ("model", "prompt_sha"):
        summary[column] = ";".join(sorted({row[column] for row in traced if row.get(column)}))
    return summary


def label_of(rows: list[dict], path: Path) -> str:
    """metrics の label の列から名前を取る（なければファイル名から）。"""
    labels = sorted({row["label"] for row in rows if row.get("label")})
    return labels[0] if len(labels) == 1 else path.stem.removeprefix("metrics_")


def write_summary(summaries: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(summaries)


def _width(text: str) -> int:
    """全角を2、半角を1と数えた表示幅。"""
    return sum(2 if unicodedata.east_asian_width(char) in "FWA" else 1 for char in text)


def _cell(summary: dict, column: str) -> str:
    value = summary[column]
    if value == "" or column == "label":
        return str(value)
    if column.startswith("elapsed_s"):
        return f"{value:.1f}"
    return f"{value:,}"


def format_table(summaries: list[dict]) -> str:
    columns = list(HEADERS)
    table = [[HEADERS[column] for column in columns]]
    table += [[_cell(summary, column) for column in columns] for summary in summaries]
    widths = [max(_width(row[i]) for row in table) for i in range(len(columns))]
    lines = []
    for row in table:
        cells = []
        for i, text in enumerate(row):
            pad = " " * (widths[i] - _width(text))
            cells.append(text + pad if i == 0 else pad + text)   # label は左寄せ、数は右寄せ
        lines.append("  ".join(cells))
    return "\n".join(lines)


def versions_line(summaries: list[dict], column: str) -> str:
    values = sorted({value for summary in summaries for value in summary[column].split(";") if value})
    same = "すべての回・すべての行で同じ" if len(values) == 1 else f"{len(values)} 種類ある"
    return f"{column}: {', '.join(values) if values else '（なし）'}（{same}）"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第9回: 複数回の計測の metrics を1回1行の表にまとめる")
    parser.add_argument("--metrics", nargs="+", type=Path,
                        help="まとめる metrics の CSV（表示の順。既定: before・before2・after・after2）")
    parser.add_argument("--out", type=Path, help=f"表の CSV の出力先（既定: lectures/09/results/{OUT_NAME}）")
    args = parser.parse_args(argv)

    paths = args.metrics or [RESULTS / f"metrics_{label}.csv" for label in DEFAULT_LABELS]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        print(f"metrics の CSV が見つからない: {', '.join(missing)}")
        return 1

    summaries = []
    for path in paths:
        rows = read_metrics(path)
        summaries.append(summarize(rows, label_of(rows, path)))

    out_path = args.out if args.out is not None else RESULTS / OUT_NAME
    write_summary(summaries, out_path)
    try:
        shown = out_path.resolve().relative_to(ROOT)
    except ValueError:
        shown = out_path
    print(f"出力: {shown}（{len(summaries)} 回ぶん）")
    print(format_table(summaries))
    print(versions_line(summaries, "model"))
    print(versions_line(summaries, "prompt_sha"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
