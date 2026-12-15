"""第9回 宿題（発展）: 複数回の計測をまとめる表のテスト（一時ファイルの metrics で確かめる）。"""

import csv

from scripts import lec09_collect, lec09_summary
from scripts.lec09_summary import format_table, label_of, read_metrics, summarize


def _row(label: str, qid: str, elapsed, tokens_in, tokens_out, *, answer_type="grounded", citations=2,
         sha="e8bc154203bc") -> dict:
    row = {column: "" for column in lec09_collect.CSV_COLUMNS}
    row.update({"label": label, "qid": qid, "model": "gemini-3.1-flash-lite", "prompt_sha": sha,
                "elapsed_s": elapsed, "input_tokens": tokens_in, "output_tokens": tokens_out,
                "answer_type": answer_type, "n_citations": citations})
    return row


def _untraced(label: str, qid: str) -> dict:
    """トレースに結びつかなかった行（label と qid 以外は空）。"""
    row = {column: "" for column in lec09_collect.CSV_COLUMNS}
    row.update({"label": label, "qid": qid})
    return row


def _write(path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=lec09_collect.CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


BEFORE = [_row("before", "q01", 10.0, 7000, 200),
          _row("before", "q02", 30.0, 9000, 400, answer_type="", citations=0),
          _row("before", "q03", 20.0, 8001, 300, answer_type="general_knowledge", citations=0),
          _row("before", "q04", 100.0, 6000, 250, citations=1)]
AFTER = [_row("after", "q01", 8.0, 5000, 150),
         _row("after", "q02", 9.5, 5500, 100, answer_type="", citations=0),
         _untraced("after", "q03")]


def test_summarize_gives_medians_totals_and_counts():
    summary = summarize(BEFORE, "before")
    assert list(summary) == lec09_summary.CSV_COLUMNS
    assert (summary["label"], summary["n_questions"]) == ("before", 4)
    assert (summary["input_tokens_median"], summary["input_tokens_total"]) == (7500.5, 30001)
    assert (summary["output_tokens_median"], summary["output_tokens_total"]) == (275, 1150)
    assert (summary["elapsed_s_median"], summary["elapsed_s_total"]) == (25.0, 160.0)
    assert summary["n_no_declaration"] == 1    # general_knowledge は申告あり
    assert summary["n_zero_citations"] == 2    # 申告なしの問と general_knowledge の問
    assert (summary["model"], summary["prompt_sha"]) == ("gemini-3.1-flash-lite", "e8bc154203bc")


def test_summarize_leaves_out_rows_without_a_trace():
    summary = summarize(AFTER, "after")
    assert summary["n_questions"] == 2
    assert (summary["input_tokens_total"], summary["elapsed_s_total"]) == (10500, 17.5)
    assert (summary["n_no_declaration"], summary["n_zero_citations"]) == (1, 1)


def test_label_comes_from_the_label_column_or_the_file_name(tmp_path):
    path = tmp_path / "metrics_after2.csv"
    assert label_of(AFTER, path) == "after"
    assert label_of([], path) == "after2"


def test_format_table_has_one_line_per_run():
    lines = format_table([summarize(BEFORE, "before"), summarize(AFTER, "after")]).splitlines()
    assert len(lines) == 3
    assert "申告なし" in lines[0] and "引用0件" in lines[0]
    assert lines[1].startswith("before") and "30,001" in lines[1] and "160.0" in lines[1]
    assert lines[2].startswith("after ") and "10,500" in lines[2]


def test_main_writes_one_row_per_metrics_file_in_the_given_order(tmp_path, capsys):
    before, after = tmp_path / "metrics_before.csv", tmp_path / "metrics_after.csv"
    _write(before, BEFORE)
    _write(after, AFTER)
    out = tmp_path / "out" / "summary.csv"

    assert lec09_summary.main(["--metrics", str(after), str(before), "--out", str(out)]) == 0

    rows = read_metrics(out)
    assert list(rows[0]) == lec09_summary.CSV_COLUMNS
    assert [row["label"] for row in rows] == ["after", "before"]
    assert (rows[1]["input_tokens_median"], rows[1]["input_tokens_total"], rows[1]["elapsed_s_total"]) == (
        "7500.5", "30001", "160.0")
    assert (rows[0]["n_no_declaration"], rows[0]["n_zero_citations"]) == ("1", "1")
    printed = capsys.readouterr().out
    assert "prompt_sha: e8bc154203bc（すべての回・すべての行で同じ）" in printed


def test_main_uses_the_four_runs_by_default_and_reports_a_changed_prompt(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lec09_summary, "RESULTS", tmp_path)
    assert lec09_summary.main([]) == 1                       # metrics がまだない
    assert "見つからない" in capsys.readouterr().out

    for label in lec09_summary.DEFAULT_LABELS:
        sha = "657aa0594389" if label == "after2" else "e8bc154203bc"
        _write(tmp_path / f"metrics_{label}.csv", [_row(label, "q01", 10.0, 7000, 200, sha=sha)])
    assert lec09_summary.main([]) == 0

    rows = read_metrics(tmp_path / "summary_4runs.csv")
    assert [row["label"] for row in rows] == ["before", "before2", "after", "after2"]
    assert "prompt_sha: 657aa0594389, e8bc154203bc（2 種類ある）" in capsys.readouterr().out
