"""第9回 宿題（発展）: 集計スクリプトのテスト（open-quri のデータを使わず、一時ファイルで確かめる）。"""

import csv
import json
import sqlite3

import pytest

from scripts import lec09_collect
from scripts.lec09_collect import collect, load_traces, metrics_row, open_chat_db, search_kinds, summarize

SECRET_EXCERPT = "教材の本文そのもの"
SECRET_QUERY = "検索に使った語"
SECRET_ANSWER = "回答の本文そのもの"
SECRET_QUESTION = "質問の文そのもの"


def _trace(thread_id: str, sequence_id: str, *, elapsed=10.0, tokens=(7000, 200), sha="e8bc154203bc") -> dict:
    def result(block_id, visible=True):
        return {"block_id": block_id, "title": "資料", "retrieval_source": "vector", "score": 0.8,
                "visible": visible, "excerpt": SECRET_EXCERPT}

    return {
        "ts": "2026-12-16T10:00:00+09:00", "thread_id": thread_id, "sequence_id": sequence_id,
        "question": SECRET_QUESTION,
        "versions": {"model": "gemini-3.1-flash-lite", "system_prompt_sha256": sha},
        "tool_calls": [
            {"name": "vector_search", "args": {"query": SECRET_QUERY}, "results": [result("b1"), result("b2", False)]},
            {"name": "keyword_search", "args": {"query": SECRET_QUERY}, "results": [result("b1")]},
        ],
        "answer_basis": {"declared": True, "answer_type": "grounded", "declared_ids": ["b1", "b9"],
                         "accepted_ids": ["b1"], "rejected": [{"id": "b9", "reason": "not_retrieved"}]},
        "citations": [{"block_id": "b1", "title": "資料"}],
        "answer": SECRET_ANSWER, "answer_chars": len(SECRET_ANSWER),
        "elapsed_s": elapsed, "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]},
    }


def _send_row(qid: str, thread_id: str, status="ok", attempt=1) -> dict:
    return {"label": "test", "qid": qid, "attempt": str(attempt), "sent_at": "2026-12-16T10:00:00+09:00",
            "thread_id": thread_id, "status": status, "error_text": "", "client_elapsed_s": "11.0"}


@pytest.fixture
def data_dir(tmp_path):
    """traces.jsonl と chat.sqlite を持つ、open-quri の data フォルダの代わり。"""
    traces = [_trace("t1", "s1", elapsed=10.0, tokens=(7000, 200)),
              _trace("t2", "s2", elapsed=30.0, tokens=(9000, 400))]
    (tmp_path / "traces.jsonl").write_text(
        "".join(json.dumps(trace, ensure_ascii=False) + "\n" for trace in traces), encoding="utf-8")

    conn = sqlite3.connect(tmp_path / "chat.sqlite")
    conn.executescript(
        "CREATE TABLE threads (id INTEGER PRIMARY KEY, external_id TEXT);"
        "CREATE TABLE sequences (id INTEGER PRIMARY KEY, external_id TEXT, thread_id INTEGER);"
        "CREATE TABLE messages (id INTEGER PRIMARY KEY, sequence_id INTEGER, role TEXT, content TEXT);"
    )
    conn.executemany("INSERT INTO threads VALUES (?, ?)", [(1, "t1"), (2, "t2"), (3, "t-error")])
    conn.executemany("INSERT INTO sequences VALUES (?, ?, ?)", [(1, "s1", 1), (2, "s2", 2)])
    conn.executemany("INSERT INTO messages VALUES (?, ?, ?, ?)", [
        (1, 1, "user", SECRET_QUESTION), (2, 1, "assistant", "あ" * 300),
        (3, 2, "user", SECRET_QUESTION), (4, 2, "assistant", "い" * 500)])
    conn.commit()
    conn.close()
    return tmp_path


def test_metrics_row_counts_without_carrying_text():
    row = metrics_row(_send_row("q01", "t1"), _trace("t1", "s1"), 300)
    assert list(row) == lec09_collect.CSV_COLUMNS
    assert row["model"] == "gemini-3.1-flash-lite" and row["prompt_sha"] == "e8bc154203bc"
    assert (row["elapsed_s"], row["input_tokens"], row["output_tokens"]) == (10.0, 7000, 200)
    assert (row["n_searches"], row["search_kinds"]) == (2, "vector:1;keyword:1")
    assert (row["n_results"], row["n_results_visible"], row["n_unique_blocks"]) == (3, 2, 2)
    assert (row["answer_type"], row["n_declared"], row["n_accepted"], row["n_rejected"]) == ("grounded", 2, 1, 1)
    assert (row["n_citations"], row["displayed_chars"], row["trace_answer_chars"]) == (1, 300, len(SECRET_ANSWER))
    for value in row.values():
        assert value not in (SECRET_EXCERPT, SECRET_QUERY, SECRET_ANSWER, SECRET_QUESTION)


def test_metrics_row_without_declaration_or_trace():
    trace = _trace("t1", "s1")
    trace["answer_basis"] = {"declared": False}
    row = metrics_row(_send_row("q01", "t1"), trace, 300)
    assert (row["answer_type"], row["n_declared"], row["n_accepted"], row["n_rejected"]) == ("", 0, 0, 0)

    row = metrics_row(_send_row("q01", "t1"), None, None)
    assert (row["qid"], row["model"], row["elapsed_s"], row["displayed_chars"]) == ("q01", "", "", "")


def test_search_kinds_always_shows_both_kinds():
    assert search_kinds([{"name": "vector_search"}]) == "vector:1;keyword:0"
    assert search_kinds([]) == "vector:0;keyword:0"


def test_collect_joins_ok_rows_by_thread_id(data_dir):
    send_rows = [_send_row("q01", "t1"), _send_row("q02", "t-error", status="error"),
                 _send_row("q02", "t2", attempt=2), _send_row("q03", "t-missing")]
    conn = open_chat_db(data_dir / "chat.sqlite")
    try:
        rows, warnings = collect(send_rows, load_traces(data_dir / "traces.jsonl"), conn)
        with pytest.raises(sqlite3.OperationalError):   # 読み取り専用で開いている
            conn.execute("DELETE FROM messages")
    finally:
        conn.close()

    assert [row["qid"] for row in rows] == ["q01", "q02", "q03"]   # error の試行は入らない
    assert [row["displayed_chars"] for row in rows] == [300, 500, ""]
    assert rows[1]["elapsed_s"] == 30.0
    assert rows[2]["model"] == ""
    assert len(warnings) == 2 and all(warning.startswith("q03") for warning in warnings)


def test_summarize_totals_means_medians_and_range():
    rows = [{"elapsed_s": 10.0, "input_tokens": 7000, "output_tokens": 200},
            {"elapsed_s": 30.0, "input_tokens": 9000, "output_tokens": 400},
            {"elapsed_s": 80.0, "input_tokens": 8000, "output_tokens": 300},
            {"elapsed_s": "", "input_tokens": "", "output_tokens": ""}]   # トレースのない行は数えない
    summary = summarize(rows)
    assert summary["elapsed_s"] == {"n": 3, "total": 120.0, "mean": 40.0, "median": 30.0, "min": 10.0, "max": 80.0}
    assert summary["input_tokens"]["total"] == 24000 and summary["output_tokens"]["median"] == 300


def test_main_writes_metrics_without_material_text(data_dir, tmp_path, monkeypatch, capsys):
    send_csv = tmp_path / "send_test.csv"
    with send_csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(_send_row("q01", "t1")))
        writer.writeheader()
        writer.writerows([_send_row("q01", "t1"), _send_row("q02", "t2")])
    results = tmp_path / "results"
    monkeypatch.setattr(lec09_collect, "RESULTS", results)

    assert lec09_collect.main(["--send-csv", str(send_csv), "--data-dir", str(data_dir)]) == 0

    text = (results / "metrics_test.csv").read_text(encoding="utf-8")
    for secret in (SECRET_EXCERPT, SECRET_QUERY, SECRET_ANSWER, SECRET_QUESTION):
        assert secret not in text
    with (results / "metrics_test.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == lec09_collect.CSV_COLUMNS
    assert [row["displayed_chars"] for row in rows] == ["300", "500"]
    out = capsys.readouterr().out
    assert "e8bc154203bc（すべての行で同じ）" in out and "gemini-3.1-flash-lite（すべての行で同じ）" in out
