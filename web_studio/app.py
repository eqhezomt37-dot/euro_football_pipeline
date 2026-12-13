"""轻量足球看板服务：读取脱敏 JSON，并提供可选口令保护。"""
from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import monotonic, time

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

BJT = timezone(timedelta(hours=8))
ROOT = Path(__file__).resolve().parents[1]
DATA_TIMEOUT = 12
COOKIE_NAME = "studio_session"


def load_env() -> None:
    """读取项目根目录 .env；已有系统环境变量优先。"""
    path = ROOT / ".env"
    if path.is_file():
        allowed = {"LOCAL_FEED_PATH", "MODELSCOPE_TOKEN", "FEED_REPO_ID", "VIEWER_USERNAME", "VIEWER_PASSWORD", "PORT"}
        for entry in path.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = entry.partition("=")
            if sep and key.strip() in allowed:
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def default_reader() -> dict:
    """优先读取本地 feed；否则在有配置时限时下载魔搭私有数据集。"""
    local = os.getenv("LOCAL_FEED_PATH")
    if local:
        return json.loads(Path(local).expanduser().read_text(encoding="utf-8-sig"))
    token, repo = os.getenv("MODELSCOPE_TOKEN"), os.getenv("FEED_REPO_ID")
    if not token and not repo:
        return {"schema_version": 1, "picks": []}
    if not token or not repo:
        return {"_error": "魔搭数据集配置不完整", "schema_version": 1, "picks": []}

    result: Queue = Queue(maxsize=1)

    def download() -> None:
        try:
            from modelscope.hub.file_download import dataset_file_download
            with TemporaryDirectory(prefix="studio_feed_") as directory:
                path = dataset_file_download(
                    dataset_id=repo, file_path="latest_picks.json", revision="master",
                    local_dir=directory, token=token,
                )
                result.put(json.loads(Path(path).read_text(encoding="utf-8-sig")))
        except Exception as error:
            result.put(error)

    Thread(target=download, daemon=True).start()
    try:
        feed = result.get(timeout=DATA_TIMEOUT)
    except Empty:
        return {"_error": "读取魔搭数据超时，请点击刷新重试。", "schema_version": 1, "picks": []}
    if isinstance(feed, Exception):
        return {"_error": "读取魔搭数据失败，请点击刷新重试。", "schema_version": 1, "picks": []}
    return feed


class FeedCache:
    """进程内缓存 feed 60 秒，force=True 时立即重读。"""

    def __init__(self, reader=None, clock=None):
        self.reader = reader or default_reader
        self.clock = clock or monotonic
        self.feed, self.expires_at = None, 0.0
        self.last_successful = None
        self.lock = Lock()

    def get(self, force: bool = False) -> dict:
        with self.lock:
            if force or self.feed is None or self.clock() >= self.expires_at:
                try:
                    feed = self.reader()
                except Exception as error:
                    if self.last_successful is None:
                        raise
                    feed = {"schema_version": 1, "_error": f"读取数据失败：{type(error).__name__}"}
                if not isinstance(feed, dict) or feed.get("schema_version") != 1:
                    if self.last_successful is None:
                        raise ValueError("看板数据格式无效：schema_version 必须为 1")
                    feed = {"_error": "看板数据格式无效：schema_version 必须为 1"}
                if feed.get("_error"):
                    if self.last_successful is not None:
                        # 远端短暂故障时返回上次成功数据，并短缓存以便尽快恢复刷新。
                        feed = dict(self.last_successful, stale=True, warning=feed["_error"])
                    else:
                        feed = dict(feed, stale=False, warning=feed["_error"])
                    ttl = 5
                else:
                    self.last_successful = dict(feed)
                    ttl = 60
                self.feed, self.expires_at = feed, self.clock() + ttl
            return self.feed


def _session_signature(password: str, issued: int) -> str:
    key = hashlib.sha256(password.encode("utf-8")).digest()
    return hmac.new(key, str(issued).encode("ascii"), hashlib.sha256).hexdigest()


def create_app(cache: FeedCache | None = None, *, include_root: bool = True) -> FastAPI:
    """应用工厂便于离线测试和嵌入独立服务器。"""
    load_env()
    feed_cache = cache or FeedCache()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    attempts: dict[str, deque[float]] = defaultdict(deque)
    attempts_lock = Lock()

    def authorized(request: Request, password: str) -> bool:
        if not password:
            return True
        value = request.cookies.get(COOKIE_NAME, "").split(".", 1)
        if len(value) != 2 or not value[0].isdigit():
            return False
        issued = int(value[0])
        now = int(time())
        if issued > now + 60 or now - issued > 30 * 24 * 60 * 60:
            return False
        return hmac.compare_digest(value[1], _session_signature(password, issued))

    def _board_file():
        return FileResponse(
            Path(__file__).with_name("index.html"),
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/board", response_class=FileResponse)
    def board():
        return _board_file()

    if include_root:
        @app.get("/", response_class=FileResponse)
        def index():
            return _board_file()

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.post("/api/login")
    async def login(request: Request):
        password = os.getenv("VIEWER_PASSWORD", "")
        if not password:
            return {"ok": True, "auth_required": False}
        client_ip = request.client.host if request.client else "unknown"
        now = time()
        with attempts_lock:
            failures = attempts[client_ip]
            while failures and now - failures[0] >= 60:
                failures.popleft()
            if len(failures) >= 10:
                return JSONResponse({"error": "too_many_attempts"}, status_code=429)
        try:
            body = await request.json()
        except Exception:
            body = {}
        candidate = body.get("password", "") if isinstance(body, dict) else ""
        if not isinstance(candidate, str) or not hmac.compare_digest(candidate.encode(), password.encode()):
            with attempts_lock:
                attempts[client_ip].append(now)
            return JSONResponse({"error": "invalid_password"}, status_code=401)
        with attempts_lock:
            attempts.pop(client_ip, None)
        issued = int(now)
        response = JSONResponse({"ok": True, "auth_required": True})
        response.set_cookie(
            COOKIE_NAME, f"{issued}.{_session_signature(password, issued)}",
            max_age=30 * 24 * 60 * 60, httponly=True, samesite="lax", secure=request.url.scheme == "https", path="/",
        )
        return response

    @app.post("/api/logout")
    def logout():
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE_NAME, httponly=True, samesite="lax", path="/")
        return response

    @app.get("/api/feed")
    def get_feed(request: Request, force: int = 0):
        password = os.getenv("VIEWER_PASSWORD", "")
        required = bool(password)
        if required and not authorized(request, password):
            return JSONResponse({"error": "unauthorized", "auth_required": True}, status_code=401, headers={"Cache-Control": "no-store"})
        try:
            feed = feed_cache.get(force=force == 1)
        except Exception:
            return JSONResponse({"error": "feed_unavailable", "auth_required": required}, status_code=503, headers={"Cache-Control": "no-store"})
        result = dict(feed)
        result["server_now_bjt"] = datetime.now(BJT).isoformat(timespec="seconds")
        result["auth_required"] = required
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    return app


def create_preview(reader=None) -> FastAPI:
    """本地预览默认读取公开看板，也可由启动进程传入脱敏看板读取函数。"""
    from fastapi.responses import HTMLResponse
    from urllib.request import Request as PublicRequest, urlopen

    preview = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    def read_public():
        req = PublicRequest("https://kenny12334-data-board.ms.show/api/feed", headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=8) as resp:
            return json.load(resp)

    cache = FeedCache(reader=reader or read_public)

    replay_path = ROOT / "output/studio_feed/_zc_replay.json"

    @preview.get("/replay")
    @preview.get("/")
    @preview.get("/board")
    @preview.get("/demo")
    def page(request: Request):
        # 预览每次重新读工作区 HTML，样例页与真实接口互不混写。
        html = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
        links = {"/board": "线上实况", "/demo": "模拟赛果"}
        if replay_path.is_file():
            links["/replay"] = "赛前回放"
        mode = request.url.path
        if mode in ("/demo", "/replay"):
            html = html.replace("/api/feed", "/api" + mode)
        if mode == "/replay":
            html = html.replace('activeTab:"parlay"', 'activeTab:"lottery"')
        items = [f'<b>{title}</b>' if mode == url else f'<a href="{url}">{title}</a>' for url, title in links.items()]
        link = '<nav style="text-align:center;background:#fff1c2;color:#624612;padding:6px;font-size:14px">' + "　".join(items) + "</nav>"
        html = html.replace("<body>", "<body>"+link).replace("fetchFeed().then(()=>maybeShowNotice());", "fetchFeed();")
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @preview.get("/api/feed")
    def live(force: int = 0):
        result = dict(cache.get(force=force == 1))
        result["server_now_bjt"] = datetime.now(BJT).isoformat(timespec="seconds")
        return result

    @preview.get("/api/replay")
    def replay():
        # 只提供独立生成的脱敏回放，文件缺失时不能用线上实况冒充模拟。
        if not replay_path.is_file():
            return JSONResponse({"error": "尚未生成回放"}, status_code=404)
        return FileResponse(replay_path, media_type="application/json", headers={"Cache-Control": "no-store"})

    @preview.get("/api/demo")
    def demo():
        feed = json.loads(Path(__file__).with_name("example_feed.json").read_text(encoding="utf-8"))
        day = feed["current_sales_date"]
        feed["server_now_bjt"] = day + "T22:00:00+08:00"
        feed["warning"] = "模拟数据，仅供查看页面效果"
        legs = [dict(jc_match_num="周六01", league="英超", home_team="利物浦", away_team="富勒姆",
                     label="主胜", result="won", full_score="2:0"),
                dict(jc_match_num="周六02", league="德甲", home_team="多特蒙德", away_team="科隆",
                     label="主胜", result="lost", full_score="1:1")]
        feed["jc_parlay"] = {"by_date": {day: {"matched_onsale_matches": 8,
            "parlays": [dict(legs=legs, result="lost", combined_odds=2.48)]}}}
        feed["ww_win_dd"] = {"by_date": {day: {"picks": [dict(legs[0], display_odds=1.46, kickoff_bjt=day+"T19:30:00+08:00")]}}}
        matches = [dict(match_num=i+1, match_name="英超", home_team=f"主队 {i+1}", away_team=f"客队 {i+1}",
                        result=["3","1","0","3","1","3","1","3"][i] if i<8 else "",
                        full_score=["2:1","0:0","0:1","2:1","0:0","2:1","0:0","2:1"][i] if i<8 else "") for i in range(14)]
        # 四张样票各 128 注。前两场的单选不同，便于核对切票与整套复制。
        slips = [dict(selections=[[a], [b], ["3", "0"]] + [["3", "1"]] * 6,
                      bets=128, stake_yuan=256, p_pred=prob)
                 for a, b, prob in (("3", "1", 0.1682), ("3", "0", 0.1236),
                                    ("1", "1", 0.0777), ("1", "0", 0.0573))]
        feed["zc_lottery"] = {"next_preview": dict(draw_num="模拟", eta_bjt=day+"T22:30:00+08:00"),
                              "issues": [dict(draw_num="示例", status="recommended", matches=matches,
            rj9=dict(selected_indices=list(range(9)), slips=slips, p_pred=0.4268),
            sfc14=dict(selections=[["3","1"]]*11+[["0"]]*3,bets=2048,stake_yuan=4096,p_pred=0.0682),
            settlement=dict(settled_matches=8,all_finished=False)),
            dict(draw_num="示例已开奖", status="recommended",
                 matches=[dict(match_num=i+1, match_name="英超", home_team=f"主队 {i+1}", away_team=f"客队 {i+1}",
                               result=("0" if i in (0, 10, 11) else "3"), full_score=("0:1" if i in (0, 10, 11) else "2:1")) for i in range(14)],
                 rj9=dict(selected_indices=list(range(9)), slips=slips, p_pred=0.4268),
                 sfc14=dict(selections=[["3", "1"]] * 11 + [["3"]] * 3, bets=2048, stake_yuan=4096, p_pred=0.0682),
                 settlement=dict(settled_matches=14, all_finished=True, official=True,
                                 rj9_hits=0, rj9_max_hits=8, rj9_payout_yuan=0, rj9_prize_yuan=1852,
                                 sfc_first_hits=0, sfc_second_hits=0, sfc14_match_hits=11, sfc_payout_yuan=0,
                                 sfc_first_prize_yuan=1280000, sfc_second_prize_yuan=18400))]}
        return feed

    return preview


def mount_studio_app(app: FastAPI) -> FastAPI:
    """在魔搭 sdk=gradio 容器内挂载原生 Gradio 壳，全屏内嵌 /board 看板。"""
    import gradio as gr

    # Gradio 6 移除 Blocks(css=...)，样式直接内联到 gr.HTML 以兼容 Gradio 4/5/6。
    # 锁定外层与内嵌 iframe 精确填满视口（去掉 min-height:920px），避免手机端底栏被撑出视口外。
    html = (
        "<style>"
        "html,body,gradio-app,.gradio-container,.main,.wrap,.contain,.gap{"
        "margin:0!important;padding:0!important;max-width:100%!important;width:100%!important;"
        "height:100%!important;min-height:0!important;overflow:hidden!important;"
        "}"
        "footer,.built-with,.show-api{display:none!important;}"
        "</style>"
        '<iframe src="/board" title="赛事数据统计看板" '
        'style="position:fixed;inset:0;width:100%;height:100%;border:0;display:block;"></iframe>'
    )
    with gr.Blocks() as demo:
        gr.HTML(html)
    return gr.mount_gradio_app(app, demo, path="/")


def main() -> None:
    import uvicorn
    load_env()
    port = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "7860")
    try:
        import gradio  # noqa: F401
        has_gradio = True
    except ImportError:
        has_gradio = False
    app = mount_studio_app(create_app(include_root=False)) if has_gradio else create_app(include_root=True)
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
