"""第9回 宿題（発展）: 送信の記録（scripts.lec09_send の CSV）から、質問ごとの数字を集める。

send の CSV の ok の行を、thread_id で open-quri のトレース（traces.jsonl）と会話（chat.sqlite）に
結びつけ、lectures/09/results/metrics_<label>.csv を書く。最後に、かかった時間とトークン数の
合計・平均・中央値・最小〜最大を表示する。

使い方:
    uv run python -m scripts.lec09_collect --send-csv lectures/09/results/send_before_<日時>.csv

metrics に入れるのは数と種類だけ。**教材の本文（excerpt）・回答の本文・検索の query・質問文は
入れない**（このリポジトリは公開で、教材は公開してはいけないため）。

列の意味:
    elapsed_s / input_tokens / output_tokens   トレースの値（サーバー側で測った時間と、モデルの使用量）
    n_searches          検索ツールを呼んだ回数
    search_kinds        その内訳（例: vector:1;keyword:0）
    n_results           全検索の結果の件数（重複を含む）
    n_results_visible   そのうち visible が true の件数
    n_unique_blocks     結果に出てきた block_id の種類数
    answer_type / n_declared / n_accepted / n_rejected   根拠の申告（申告なしなら空と 0）
    n_citations         回答に付いた引用の件数
    displayed_chars     chat.sqlite の回答本文の字数（画面に出る本文）
    trace_answer_chars  トレースの answer の字数（根拠の申告より後の部分だけで、短いことがある）

chat.sqlite は読み取り専用（file:...?mode=ro）で開く。標準ライブラリだけで書いてある。
"""

import argparse
import csv
import json
import sqlite3
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "lectures" / "09" / "results"
DATA_DIR = ROOT.parent / "open-quri" / "apps" / "demo-api" / "data"

CSV_COLUMNS = ["label", "qid", "model", "prompt_sha", "elapsed_s", "input_tokens", "output_tokens",
               "n_searches", "search_kinds", "n_results", "n_results_visible", "n_unique_blocks",
               "answer_type", "n_declared", "n_accepted", "n_rejected", "n_citations",
               "displayed_chars", "trace_answer_chars"]
SUMMARY_COLUMNS = ["elapsed_s", "input_tokens", "output_tokens"]
SEARCH_KINDS = {"vector_search": "vector", "keyword_search": "keyword"}


def read_send_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def load_traces(path: Path) -> dict[str, list[dict]]:
    """traces.jsonl を読み、thread_id ごとにまとめる（書かれた順）。"""
    traces: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                traces.setdefault(record.get("thread_id", ""), []).append(record)
    return traces


def open_chat_db(path: Path) -> sqlite3.Connection:
    """chat.sqlite を読み取り専用で開く。"""
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def displayed_chars(conn: sqlite3.Connection, thread_id: str, sequence_id: str | None) -> int | None:
    """スレッドの assistant メッセージの本文の字数。見つからなければ None。

    sequence_id（トレースにある）が分かればその sequence のもの、なければスレッドの最後のものを使う。
    """
    rows = conn.execute(
        "SELECT s.external_id, m.content FROM messages m "
        "JOIN sequences s ON s.id = m.sequence_id "
        "JOIN threads t ON t.id = s.thread_id "
        "WHERE t.external_id = ? AND m.role = 'assistant' ORDER BY m.id",
        (thread_id,),
    ).fetchall()
    if not rows:
        return None
    for sequence_external_id, content in rows:
        if sequence_external_id == sequence_id:
            return len(content)
    return len(rows[-1][1])


def search_kinds(tool_calls: list[dict]) -> str:
    """検索ツールを呼んだ回数を種類ごとに数える（例: vector:1;keyword:0）。"""
    counts = {kind: 0 for kind in SEARCH_KINDS.values()}
    for call in tool_calls:
        kind = SEARCH_KINDS.get(call.get("name", ""), call.get("name", ""))
        counts[kind] = counts.get(kind, 0) + 1
    return ";".join(f"{kind}:{count}" for kind, count in counts.items())


def metrics_row(send_row: dict, trace: dict | None, n_displayed: int | None) -> dict:
    """1問ぶんの metrics の行を作る。数と種類だけを取り出し、本文・query は持ち出さない。"""
    row = {column: "" for column in CSV_COLUMNS}
    row["label"] = send_row["label"]
    row["qid"] = send_row["qid"]
    row["displayed_chars"] = "" if n_displayed is None else n_displayed
    if trace is None:
        return row

    versions = trace.get("versions") or {}
    usage = trace.get("usage") or {}
    tool_calls = trace.get("tool_calls") or []
    results = [result for call in tool_calls for result in call.get("results") or []]
    basis = trace.get("answer_basis") or {}
    row.update({
        "model": versions.get("model", ""),
        "prompt_sha": versions.get("system_prompt_sha256", ""),
        "elapsed_s": trace.get("elapsed_s", ""),
        "input_tokens": usage.get("input_tokens", ""),
        "output_tokens": usage.get("output_tokens", ""),
        "n_searches": len(tool_calls),
        "search_kinds": search_kinds(tool_calls),
        "n_results": len(results),
        "n_results_visible": sum(1 for result in results if result.get("visible")),
        "n_unique_blocks": len({result.get("block_id") for result in results}),
        "answer_type": basis.get("answer_type") or "",
        "n_declared": len(basis.get("declared_ids") or []),
        "n_accepted": len(basis.get("accepted_ids") or []),
        "n_rejected": len(basis.get("rejected") or []),
        "n_citations": len(trace.get("citations") or []),
        "trace_answer_chars": trace.get("answer_chars", len(trace.get("answer") or "")),
    })
    return row


def collect(send_rows: list[dict], traces: dict[str, list[dict]], conn: sqlite3.Connection) -> tuple[list[dict], list[str]]:
    """send の ok の行ごとに metrics の行を作る。行と、気づいた点（警告）を返す。"""
    rows, warnings = [], []
    for send_row in send_rows:
        if send_row["status"] != "ok":
            continue
        qid, thread_id = send_row["qid"], send_row["thread_id"]
        matched = traces.get(thread_id, [])
        if not matched:
            warnings.append(f"{qid}: トレースに thread_id {thread_id} の行がない")
        elif len(matched) > 1:
            warnings.append(f"{qid}: トレースに thread_id {thread_id} の行が {len(matched)} 行ある（最後の行を使う）")
        trace = matched[-1] if matched else None
        n_displayed = displayed_chars(conn, thread_id, trace.get("sequence_id") if trace else None)
        if n_displayed is None:
            warnings.append(f"{qid}: chat.sqlite に thread_id {thread_id} の回答がない")
        rows.append(metrics_row(send_row, trace, n_displayed))
    return rows, warnings


def write_metrics(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> dict[str, dict]:
    """elapsed_s・input_tokens・output_tokens の合計・平均・中央値・最小・最大（値のある行だけ）。"""
    summary = {}
    for column in SUMMARY_COLUMNS:
        values = [float(row[column]) for row in rows if row[column] != ""]
        if not values:
            continue
        summary[column] = {
            "n": len(values),
            "total": sum(values),
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }
    return summary


def _number(value: float, column: str) -> str:
    return f"{value:.1f}" if column == "elapsed_s" else f"{value:,.0f}"


def print_summary(rows: list[dict]) -> None:
    summary = summarize(rows)
    print(f"{'':<14}{'合計':>10}{'平均':>10}{'中央値':>9}  最小〜最大")
    for column, stats in summary.items():
        print(f"{column:<14}{_number(stats['total'], column):>12}{_number(stats['mean'], column):>12}"
              f"{_number(stats['median'], column):>12}  "
              f"{_number(stats['min'], column)}〜{_number(stats['max'], column)}（{stats['n']} 問）")
    for column, name in (("model", "model"), ("prompt_sha", "prompt_sha")):
        values = sorted({row[column] for row in rows if row[column] != ""})
        same = "すべての行で同じ" if len(values) == 1 else f"{len(values)} 種類ある"
        print(f"{name}: {', '.join(values) if values else '（なし）'}（{same}）")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第9回: 送信の記録から質問ごとの数字を集める")
    parser.add_argument("--send-csv", required=True, type=Path, help="scripts.lec09_send が書いた CSV")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR,
                        help="traces.jsonl と chat.sqlite のあるフォルダ（既定: ../open-quri/apps/demo-api/data）")
    args = parser.parse_args(argv)

    send_rows = read_send_rows(args.send_csv)
    labels = sorted({row["label"] for row in send_rows})
    if len(labels) != 1:
        print(f"send の CSV の label が1つに決まらない: {labels}")
        return 1
    ok_qids = [row["qid"] for row in send_rows if row["status"] == "ok"]
    if not ok_qids:
        print("send の CSV に ok の行がない。")
        return 1
    if len(ok_qids) != len(set(ok_qids)):
        print("注意: 同じ質問の ok の行が複数ある（すべて metrics に入れる）")

    traces = load_traces(args.data_dir / "traces.jsonl")
    conn = open_chat_db(args.data_dir / "chat.sqlite")
    try:
        rows, warnings = collect(send_rows, traces, conn)
    finally:
        conn.close()

    out_path = RESULTS / f"metrics_{labels[0]}.csv"
    write_metrics(rows, out_path)
    try:
        shown = out_path.relative_to(ROOT)
    except ValueError:
        shown = out_path
    not_ok = len({row["qid"] for row in send_rows}) - len(set(ok_qids))
    print(f"出力: {shown}（{len(rows)} 行。ok でなかった質問: {not_ok}）")
    for warning in warnings:
        print(f"注意: {warning}")
    print_summary(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
