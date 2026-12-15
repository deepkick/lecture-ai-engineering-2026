"""第9回 宿題（発展）: 前後の比較スクリプトのテスト（一時ファイルの metrics で確かめる）。"""

import csv

from scripts import lec09_collect, lec09_compare
from scripts.lec09_compare import compare, read_metrics, summarize


def _metrics(label: str, qid: str, elapsed, tokens_in, tokens_out, *, results=5, visible=5, citations=2,
             chars=300, sha="e8bc154203bc") -> dict:
    row = {column: "" for column in lec09_collect.CSV_COLUMNS}
    row.update({"label": label, "qid": qid, "model": "gemini-3.1-flash-lite", "prompt_sha": sha,
                "elapsed_s": elapsed, "input_tokens": tokens_in, "output_tokens": tokens_out,
                "n_results": results, "n_results_visible": visible, "n_citations": citations,
                "displayed_chars": chars})
    return row


def _write(path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=lec09_collect.CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _files(tmp_path, before_rows, after_rows):
    before, after = tmp_path / "metrics_before.csv", tmp_path / "metrics_after.csv"
    _write(before, before_rows)
    _write(after, after_rows)
    return before, after


BEFORE = [_metrics("before", "q01", 10.0, 7000, 200),
          _metrics("before", "q02", 30.0, 9000, 400),
          _metrics("before", "q03", 20.0, 8000, 300),
          _metrics("before", "q04", 15.0, 6000, 250)]
AFTER = [_metrics("after", "q01", 8.0, 5000, 200, results=3, visible=3, citations=1, chars=280),
         _metrics("after", "q02", 35.5, 6500, 450, results=3, visible=2),
         _metrics("after", "q03", 20.0, 5500, 250, results=3, visible=3),
         _metrics("after", "q05", 9.0, 5000, 100, results=3, visible=3)]


def test_compare_pairs_by_qid_and_takes_after_minus_before(tmp_path):
    before, after = _files(tmp_path, BEFORE, AFTER)
    rows, only_before, only_after = compare(read_metrics(before), read_metrics(after))

    assert [row["qid"] for row in rows] == ["q01", "q02", "q03"]
    assert (only_before, only_after) == (["q04"], ["q05"])
    first = rows[0]
    assert (first["elapsed_s_before"], first["elapsed_s_after"], first["elapsed_s_diff"]) == (10.0, 8.0, -2.0)
    assert (first["input_tokens_before"], first["input_tokens_after"], first["input_tokens_diff"]) == (7000, 5000, -2000)
    assert (first["n_results_diff"], first["n_results_visible_diff"], first["n_citations_diff"]) == (-2, -2, -1)
    assert first["displayed_chars_diff"] == -20
    assert rows[1]["elapsed_s_diff"] == 5.5


def test_compare_leaves_the_diff_empty_when_one_side_has_no_value(tmp_path):
    blank = _metrics("after", "q01", "", "", "", chars="")
    before, after = _files(tmp_path, BEFORE[:1], [blank])
    rows, _, _ = compare(read_metrics(before), read_metrics(after))
    assert (rows[0]["elapsed_s_before"], rows[0]["elapsed_s_after"], rows[0]["elapsed_s_diff"]) == (10.0, None, None)
    assert summarize(rows).get("elapsed_s") is None


def test_summarize_gives_stats_for_both_sides_and_counts_decreases(tmp_path):
    before, after = _files(tmp_path, BEFORE, AFTER)
    rows, _, _ = compare(read_metrics(before), read_metrics(after))
    summary = summarize(rows)

    elapsed = summary["elapsed_s"]
    assert elapsed["n"] == 3
    assert elapsed["before"] == {"total": 60.0, "mean": 20.0, "median": 20.0, "min": 10.0, "max": 30.0}
    assert elapsed["after"]["total"] == 63.5 and elapsed["after"]["median"] == 20.0
    assert (elapsed["diff_median"], elapsed["decreased"], elapsed["increased"], elapsed["same"]) == (0.0, 1, 1, 1)

    tokens_in = summary["input_tokens"]
    assert (tokens_in["before"]["total"], tokens_in["after"]["total"]) == (24000, 17000)
    assert (tokens_in["diff_median"], tokens_in["decreased"], tokens_in["increased"]) == (-2500, 3, 0)
    assert (summary["output_tokens"]["decreased"], summary["output_tokens"]["increased"],
            summary["output_tokens"]["same"]) == (1, 1, 1)


def test_main_writes_the_compare_csv_and_prints_the_summary(tmp_path, monkeypatch, capsys):
    before, after = _files(tmp_path, BEFORE, AFTER)
    results = tmp_path / "results"
    monkeypatch.setattr(lec09_compare, "RESULTS", results)

    assert lec09_compare.main(["--before", str(before), "--after", str(after)]) == 0

    with (results / "compare_before_after.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == lec09_compare.CSV_COLUMNS
    assert [row["qid"] for row in rows] == ["q01", "q02", "q03"]
    assert (rows[0]["elapsed_s_diff"], rows[0]["input_tokens_diff"], rows[0]["n_results_after"]) == ("-2.0", "-2000", "3")

    out = capsys.readouterr().out
    assert "input_tokens（3 問）" in out
    assert "合計の差（変更後 − 変更前）: -7,000、-29.2%" in out
    assert "減った 3 問 / 増えた 0 問 / 同じ 0 問" in out
    assert "変更前にしかない質問（比較から外した）: q04" in out
    assert "変更後にしかない質問（比較から外した）: q05" in out
    assert "prompt_sha: e8bc154203bc（前後のすべての行で同じ）" in out


def test_main_writes_to_out_and_leaves_the_default_file_alone(tmp_path, monkeypatch, capsys):
    before, after = _files(tmp_path, BEFORE, AFTER)
    results = tmp_path / "results"
    results.mkdir()
    default = results / "compare_before_after.csv"
    default.write_text("1回目の比較\n", encoding="utf-8")
    monkeypatch.setattr(lec09_compare, "RESULTS", results)
    out = tmp_path / "elsewhere" / "compare_before_before2.csv"

    assert lec09_compare.main(["--before", str(before), "--after", str(after), "--out", str(out)]) == 0

    assert default.read_text(encoding="utf-8") == "1回目の比較\n"   # 既定の出力先は上書きしない
    with out.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["qid"] for row in rows] == ["q01", "q02", "q03"]
    assert "compare_before_before2.csv（3 問）" in capsys.readouterr().out


def test_main_reports_when_the_prompt_changed(tmp_path, monkeypatch, capsys):
    changed = [_metrics("after", "q01", 8.0, 5000, 200, sha="657aa0594389")]
    before, after = _files(tmp_path, BEFORE[:1], changed)
    monkeypatch.setattr(lec09_compare, "RESULTS", tmp_path / "results")

    assert lec09_compare.main(["--before", str(before), "--after", str(after)]) == 0
    assert "prompt_sha: 657aa0594389, e8bc154203bc（2 種類ある）" in capsys.readouterr().out
