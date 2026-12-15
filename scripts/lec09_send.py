"""第9回 宿題（発展）: 質問を open-quri の demo-api に1問ずつ送り、送信の記録を CSV に残す。

送り先は POST /v1/chat（SSE）。毎回新しいスレッドで送り、`data: [DONE]` まで読む。
回答の中身はここでは扱わない。thread_id だけを控えておき、あとで scripts.lec09_collect が
トレース（traces.jsonl）と会話（chat.sqlite）に結びつけて数字を集める。

使い方:
    uv run python -m scripts.lec09_send --label before             # 見積もりだけ（送らない）
    uv run python -m scripts.lec09_send --label before --confirm   # 22問を送る
    uv run python -m scripts.lec09_send --label smoke --ids q05 --confirm --interval 5

出力: lectures/09/results/send_<label>_<YYYYmmdd-HHMMSS>.csv（1試行1行。書くたびに flush する）

送り直し:
    モデル側の失敗（503 も 429 も）は、SSE では errorCode=generation_failed にまとめられて届き、
    どちらかは見分けられない。そこで generation_failed は長いほうに合わせて 60 秒待ち、同じ質問を
    1回だけ送り直す。HTTP の応答そのものが 503 / 429 のときは 20 秒 / 60 秒待つ。
    失敗した試行も1行として残す（attempt=1 が失敗、attempt=2 が送り直し）。

標準ライブラリだけで書いてある（依存を足さない）。
"""

import argparse
import csv
import http.client
import json
import re
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "lectures" / "09" / "questions.jsonl"
RESULTS = ROOT / "lectures" / "09" / "results"

CSV_COLUMNS = ["label", "qid", "attempt", "sent_at", "thread_id", "status", "error_text", "client_elapsed_s"]

TIMEOUT_S = 300                   # 1試行の上限（送信開始から [DONE] まで）
HEALTH_TIMEOUT_S = 5
CALLS_PER_QUESTION = 3            # 見積もり用: 1問あたりのモデル呼び出し回数
SECONDS_PER_QUESTION = (30, 90)   # 見積もり用: 1問にかかる秒数の見込み（短い場合〜長い場合）
SSE_RETRY_WAIT = {"generation_failed": 60}   # SSE のエラーコード → 送り直すまでの秒数
HTTP_RETRY_WAIT = {503: 20, 429: 60}         # HTTP ステータス → 送り直すまでの秒数
ERROR_TEXT_MAX = 120


@dataclass
class Outcome:
    """1試行の結果。retry_wait が None でなければ、その秒数だけ待って送り直す。"""

    status: str                     # ok / error / timeout
    thread_id: str = ""
    error_text: str = ""
    retry_wait: int | None = None
    unreachable: bool = False       # サーバーにつながらなかった（続けても同じなので、全体を止める）


class SseState:
    """SSE の行を順に受け取り、終わり・エラー・thread_id を見分ける。

    - 終わり: `data: [DONE]`（正常でもエラーでも、サーバーは最後に必ず出す）
    - エラー: `{"type": "error", "errorCode": ..., "errorText": ...}`
    - thread_id: `{"type": "data-thread", "data": {"threadId": ..., "requestToken": ...}}`。
      モデルを呼ぶ前に出るので、エラーの試行でも取れる
    """

    def __init__(self, request_token: str):
        self.request_token = request_token
        self.thread_id = ""
        self.token_mismatch = False
        self.error: tuple[str, str] | None = None
        self.finish_reason: str | None = None
        self.done = False

    def feed(self, line: bytes | str) -> None:
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        line = line.strip()
        if not line.startswith("data:"):
            return
        payload = line[len("data:"):].strip()
        if payload == "[DONE]":
            self.done = True
            return
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            return
        if not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "data-thread":
            data = event.get("data") or {}
            if data.get("requestToken") == self.request_token:
                self.thread_id = str(data.get("threadId") or "")
            else:
                self.token_mismatch = True
        elif kind == "error" and self.error is None:
            self.error = (str(event.get("errorCode") or ""), str(event.get("errorText") or ""))
        elif kind == "finish":
            self.finish_reason = event.get("reason")

    def outcome(self) -> Outcome:
        if self.error is not None:
            code, text = self.error
            return Outcome("error", self.thread_id, _short(f"{code}: {text}"), SSE_RETRY_WAIT.get(code))
        if not self.done:
            return Outcome("error", self.thread_id, "[DONE] の前にストリームが終わった")
        if self.token_mismatch:
            return Outcome("error", self.thread_id, "data-thread の requestToken が送った値と違う")
        if self.finish_reason != "stop":
            return Outcome("error", self.thread_id, f"finish の reason が stop でない: {self.finish_reason}")
        if not self.thread_id:
            return Outcome("error", "", "data-thread（thread_id）が届かなかった")
        return Outcome("ok", self.thread_id)


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= ERROR_TEXT_MAX else text[: ERROR_TEXT_MAX - 1] + "…"


def _connect(base_url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    """base_url への接続と、パスの前置き（base_url にパスが付いていた場合）を返す。"""
    parts = urlsplit(base_url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"--base-url は http(s)://ホスト[:ポート] の形で指定する: {base_url}")
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    return cls(parts.hostname, parts.port, timeout=timeout), parts.path.rstrip("/")


def check_health(base_url: str) -> str | None:
    """GET /health を確かめる。生きていれば None、だめなら理由を返す。"""
    try:
        conn, prefix = _connect(base_url, HEALTH_TIMEOUT_S)
        try:
            conn.request("GET", prefix + "/health")
            response = conn.getresponse()
            response.read()
            if response.status != 200:
                return f"HTTP {response.status}"
        finally:
            conn.close()
    except (OSError, http.client.HTTPException) as error:
        return f"{type(error).__name__}: {error}"
    return None


def _lines(response: http.client.HTTPResponse, sock, deadline: float) -> Iterator[bytes]:
    """応答を1行ずつ返す。待ち時間は、試行全体の期限までの残り時間に毎回合わせる。"""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        sock.settimeout(remaining)
        line = response.readline()
        if not line:
            return
        yield line


def send_once(base_url: str, question: str, *, timeout_s: float = TIMEOUT_S) -> Outcome:
    """質問を新しいスレッドで1回送り、SSE を最後まで読む。"""
    request_token = str(uuid.uuid4())
    body = json.dumps(
        {"message": question, "thread_id": None, "request_token": request_token, "references": []}
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    state = SseState(request_token)
    deadline = time.monotonic() + timeout_s
    connected = False
    try:
        conn, prefix = _connect(base_url, timeout_s)
        try:
            conn.request("POST", prefix + "/v1/chat", body=body, headers=headers)
            connected = True
            sock = conn.sock   # getresponse() のあとは conn.sock が外れることがあるので、先に控える
            response = conn.getresponse()
            if response.status != 200:
                detail = response.read(300).decode("utf-8", errors="replace")
                return Outcome("error", "", _short(f"HTTP {response.status}: {detail}"),
                               HTTP_RETRY_WAIT.get(response.status))
            for line in _lines(response, sock, deadline):
                state.feed(line)
                if state.done:
                    break
        finally:
            conn.close()
    except TimeoutError:
        return Outcome("timeout", state.thread_id, f"{timeout_s:g} 秒以内に終わらなかった")
    except (OSError, http.client.HTTPException) as error:
        return Outcome("error", state.thread_id, _short(f"{type(error).__name__}: {error}"),
                       unreachable=not connected)
    return state.outcome()


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def select_questions(questions: list[dict], ids: str | None) -> list[dict]:
    """--ids で指定した質問だけを、質問ファイルの順で返す。省略時は全問。"""
    if not ids:
        return questions
    wanted = [qid.strip() for qid in ids.split(",") if qid.strip()]
    known = {question["id"] for question in questions}
    unknown = [qid for qid in wanted if qid not in known]
    if unknown:
        raise ValueError(f"質問ファイルにない id: {', '.join(unknown)}")
    return [question for question in questions if question["id"] in set(wanted)]


def estimate(n_questions: int, interval: float) -> dict:
    """問数から、モデル呼び出しの回数と所要時間（秒）の見込みを出す。"""
    low, high = SECONDS_PER_QUESTION
    gaps = max(n_questions - 1, 0)
    return {
        "questions": n_questions,
        "requests": n_questions * CALLS_PER_QUESTION,
        "seconds_low": gaps * max(interval, low) + (low if n_questions else 0),
        "seconds_high": gaps * max(interval, high) + (high if n_questions else 0),
    }


def _minutes(seconds: float) -> str:
    """秒を分にして表示する。5分未満は小数1桁まで出す（1問だけのときに 0 分と出さないため）。"""
    return f"{seconds / 60:.0f}" if seconds >= 300 else f"{seconds / 60:.1f}"


def print_estimate(label: str, questions: list[dict], interval: float) -> None:
    numbers = estimate(len(questions), interval)
    print(f"label: {label}")
    print(f"問数: {numbers['questions']} 問（{questions[0]['id']}〜{questions[-1]['id']}）")
    print(f"推定リクエスト数: 約 {numbers['requests']} 回（1問あたりモデル呼び出し約 {CALLS_PER_QUESTION} 回）")
    print(f"推定所要時間: {_minutes(numbers['seconds_low'])}〜{_minutes(numbers['seconds_high'])} 分"
          f"（1問 {SECONDS_PER_QUESTION[0]}〜{SECONDS_PER_QUESTION[1]} 秒、間隔 {interval:g} 秒。送り直しがあると延びる）")


def run(
    questions: list[dict],
    *,
    label: str,
    base_url: str,
    interval: float,
    out_path: Path,
    timeout_s: float = TIMEOUT_S,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """質問を順に送り、1試行ごとに CSV に1行書く。書いた行を返す。

    間隔は「直前の送信開始（送り直しを含む）から次の送信開始まで」の最小秒数。
    """
    rows: list[dict] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        file.flush()
        last_start: float | None = None
        for number, question in enumerate(questions, 1):
            for attempt in (1, 2):
                if attempt == 1 and last_start is not None:
                    sleep(max(0.0, last_start + interval - time.monotonic()))
                last_start = time.monotonic()
                sent_at = datetime.now().astimezone().isoformat(timespec="seconds")
                outcome = send_once(base_url, question["question"], timeout_s=timeout_s)
                row = {
                    "label": label,
                    "qid": question["id"],
                    "attempt": attempt,
                    "sent_at": sent_at,
                    "thread_id": outcome.thread_id,
                    "status": outcome.status,
                    "error_text": outcome.error_text,
                    "client_elapsed_s": round(time.monotonic() - last_start, 1),
                }
                writer.writerow(row)
                file.flush()
                rows.append(row)
                print(f"[{number}/{len(questions)}] {row['qid']} attempt={attempt} {row['status']} "
                      f"{row['client_elapsed_s']}s {row['error_text']}".rstrip(), flush=True)
                if outcome.unreachable:
                    print("サーバーにつながらないので、ここで止める。", flush=True)
                    return rows
                if attempt == 1 and outcome.retry_wait is not None:
                    print(f"    {outcome.retry_wait} 秒待って、同じ質問を1回だけ送り直す", flush=True)
                    sleep(outcome.retry_wait)
                    continue
                break
    return rows


def summarize(rows: list[dict]) -> dict:
    """質問ごとの最後の試行で ok / error / timeout を数え、送り直した質問を挙げる。"""
    final = {}
    for row in rows:
        final[row["qid"]] = row["status"]
    counts = {status: sum(1 for value in final.values() if value == status)
              for status in ("ok", "error", "timeout")}
    resent = [row["qid"] for row in rows if int(row["attempt"]) == 2]
    return {"questions": len(final), **counts, "resent": resent}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="第9回: 質問を demo-api に送り、送信の記録を CSV に残す")
    parser.add_argument("--label", required=True, help="この回の名前（例: before / after / smoke）。ファイル名に入る")
    parser.add_argument("--ids", help="送る質問の id（カンマ区切り。例: q01,q02）。省略時は全問")
    parser.add_argument("--interval", type=float, default=30, help="送信開始から次の送信開始までの最小間隔（秒）")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001", help="demo-api の URL")
    parser.add_argument("--confirm", action="store_true", help="付けたときだけ実際に送る")
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("--label は英数字・ハイフン・アンダースコアだけにする")
    try:
        questions = select_questions(load_questions(), args.ids)
    except ValueError as error:
        parser.error(str(error))
    if not questions:
        parser.error("送る質問がない")

    print_estimate(args.label, questions, args.interval)
    if not args.confirm:
        print("見積もりだけを表示した。実際に送るには --confirm を付ける。")
        return 0

    problem = check_health(args.base_url)
    if problem is not None:
        print(f"{args.base_url}/health を確かめられなかった（{problem}）。demo-api が起動しているか確かめる。")
        return 1

    out_path = RESULTS / f"send_{args.label}_{datetime.now():%Y%m%d-%H%M%S}.csv"
    print(f"出力: {out_path.relative_to(ROOT)}")
    rows = run(questions, label=args.label, base_url=args.base_url, interval=args.interval, out_path=out_path)

    summary = summarize(rows)
    print(f"結果: {summary['questions']}/{len(questions)} 問を送信。"
          f"ok {summary['ok']} / error {summary['error']} / timeout {summary['timeout']}")
    print(f"送り直した質問: {', '.join(summary['resent']) if summary['resent'] else 'なし'}")
    return 0 if summary["ok"] == len(questions) else 1


if __name__ == "__main__":
    sys.exit(main())
