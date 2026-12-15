"""第9回 宿題（発展）: 送信スクリプトのテスト（demo-api も API キーも使わない。手元に立てた偽のサーバーに送る）。"""

import csv
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts import lec09_send
from scripts.lec09_send import SseState, estimate, run, select_questions, send_once, summarize

TOKEN = "11111111-1111-1111-1111-111111111111"
THREAD = "22222222-2222-2222-2222-222222222222"
QUESTIONS = [{"id": "q01", "viewpoint": "期限", "question": "一問目"},
             {"id": "q02", "viewpoint": "条件", "question": "二問目"}]


def _event(**fields) -> str:
    return "data: " + json.dumps(fields, ensure_ascii=False)


def _head(token=TOKEN, thread=THREAD) -> list[str]:
    return [_event(type="start", messageId="m"),
            _event(type="data-thread", data={"threadId": thread, "requestToken": token}),
            _event(type="start-step")]


OK_TAIL = [_event(type="text-end", id="t"), _event(type="finish-step"),
           _event(type="finish", reason="stop"), "data: [DONE]"]


def _error_tail(code: str) -> list[str]:
    return [_event(type="finish-step"), _event(type="error", errorCode=code, errorText="Failed."),
            _event(type="finish", reason="error"), "data: [DONE]"]


def _feed(lines: list[str]) -> SseState:
    state = SseState(TOKEN)
    for line in lines:
        state.feed(line.encode("utf-8") + b"\n")
        state.feed(b"\n")
    return state


def test_ok_stream_gives_thread_id():
    outcome = _feed(_head() + OK_TAIL).outcome()
    assert (outcome.status, outcome.thread_id, outcome.error_text, outcome.retry_wait) == ("ok", THREAD, "", None)


def test_generation_failed_is_an_error_that_is_resent_after_60_seconds():
    outcome = _feed(_head() + _error_tail("generation_failed")).outcome()
    assert outcome.status == "error"
    assert outcome.thread_id == THREAD   # エラーの試行でも thread_id は残る
    assert outcome.error_text.startswith("generation_failed: ")
    assert outcome.retry_wait == 60


def test_other_error_codes_are_not_resent():
    outcome = _feed(_head() + _error_tail("internal_error")).outcome()
    assert (outcome.status, outcome.retry_wait) == ("error", None)


def test_stream_that_ends_without_done_is_an_error():
    outcome = _feed(_head()).outcome()
    assert outcome.status == "error"
    assert "[DONE]" in outcome.error_text


def test_thread_id_with_another_request_token_is_not_used():
    outcome = _feed(_head(token="someone-else") + OK_TAIL).outcome()
    assert (outcome.status, outcome.thread_id) == ("error", "")


def test_estimate_counts_requests_and_time():
    assert estimate(22, 30) == {"questions": 22, "requests": 66, "seconds_low": 660, "seconds_high": 1980}
    assert estimate(1, 5)["seconds_low"] == 30


def test_select_questions_keeps_file_order_and_rejects_unknown_ids():
    assert [q["id"] for q in select_questions(QUESTIONS, "q02,q01")] == ["q01", "q02"]
    assert select_questions(QUESTIONS, None) == QUESTIONS
    with pytest.raises(ValueError):
        select_questions(QUESTIONS, "q99")


# ---- 偽のサーバーに実際に送る -------------------------------------------------

class _FakeApi:
    """POST /v1/chat のたびに、plans の先頭の筋書きどおりに SSE を返すサーバー。"""

    def __init__(self):
        self.plans: list[str] = []
        self.bodies: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()
                self.wfile.write(b'{"status":"healthy"}')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                plan = outer.plans.pop(0)
                if plan == "http503":
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                thread = f"thread-{len(outer.bodies)}"
                lines = _head(token=body["request_token"], thread=thread)
                try:
                    self._write(lines)
                    if plan == "slow":
                        time.sleep(1.0)
                    self._write(OK_TAIL if plan in ("ok", "slow") else _error_tail(plan))
                except OSError:
                    pass   # クライアントが先に切った（タイムアウトのテスト）

            def _write(self, lines):
                for line in lines:
                    self.wfile.write(line.encode("utf-8") + b"\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def api():
    fake = _FakeApi()
    yield fake
    fake.close()


def test_send_once_posts_a_new_thread_request_and_reads_to_done(api):
    api.plans = ["ok"]
    outcome = send_once(api.base_url, "一問目")
    assert (outcome.status, outcome.thread_id) == ("ok", "thread-1")
    body = api.bodies[0]
    assert body["message"] == "一問目"
    assert body["thread_id"] is None and body["references"] == [] and "scope" not in body
    assert len(body["request_token"]) == 36


def test_send_once_times_out_but_keeps_the_thread_id(api):
    api.plans = ["slow"]
    started = time.monotonic()
    outcome = send_once(api.base_url, "一問目", timeout_s=0.3)
    assert time.monotonic() - started < 0.9
    assert (outcome.status, outcome.thread_id, outcome.retry_wait) == ("timeout", "thread-1", None)


def test_send_once_reports_an_unreachable_server():
    outcome = send_once("http://127.0.0.1:9", "一問目", timeout_s=2)
    assert outcome.status == "error" and outcome.unreachable


def test_check_health(api):
    assert lec09_send.check_health(api.base_url) is None
    assert lec09_send.check_health("http://127.0.0.1:9") is not None


def test_run_resends_once_and_writes_every_attempt(api, tmp_path):
    api.plans = ["generation_failed", "ok", "http503", "generation_failed"]
    waits: list[float] = []
    out_path = tmp_path / "send_test.csv"
    run(QUESTIONS, label="test", base_url=api.base_url, interval=0, out_path=out_path, sleep=waits.append)

    with out_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == lec09_send.CSV_COLUMNS
    assert [(r["qid"], r["attempt"], r["status"]) for r in rows] == [
        ("q01", "1", "error"), ("q01", "2", "ok"), ("q02", "1", "error"), ("q02", "2", "error")]
    assert rows[0]["thread_id"] != rows[1]["thread_id"]   # 送り直しは新しいスレッド
    assert rows[2]["error_text"].startswith("HTTP 503")
    assert 60 in waits and 20 in waits                     # generation_failed は 60 秒、HTTP 503 は 20 秒
    assert len(api.bodies) == 4                            # 送り直しは1回だけ
    assert summarize(rows) == {"questions": 2, "ok": 1, "error": 1, "timeout": 0, "resent": ["q01", "q02"]}


def test_main_without_confirm_only_prints_the_estimate(api, capsys):
    assert lec09_send.main(["--label", "smoke", "--ids", "q05", "--base-url", api.base_url]) == 0
    assert api.bodies == []
    assert "推定リクエスト数: 約 3 回" in capsys.readouterr().out
