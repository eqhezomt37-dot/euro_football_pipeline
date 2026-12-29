"""FastAPI 看板服务与纯网页前端的离线验收。"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
from types import ModuleType

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]


def studio():
    return importlib.import_module("web_studio.app")


def make_feed():
    return {"schema_version": 1, "current_sales_date": "2026-12-04", "picks": [{"pick_id": "private-pick"}]}


def test_index_is_static_safe_and_has_four_tabs(monkeypatch):
    monkeypatch.delenv("VIEWER_PASSWORD", raising=False)
    client = TestClient(studio().create_app())
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert response.headers["cache-control"] == "no-cache"
    html = response.text
    for tab in ("主任 2串1", "任9 · 任14", "全维足球", "历史回顾"):
        assert tab in html
    assert "早盘稳选" in html and "临场多维" in html
    assert "赢全+1 / 赢半+0.5" in html
    assert 'data-recap-range="all"' in html and ">累计</button>" in html
    assert "<svg" in html
    assert "fonts.googleapis.com" not in html and "fonts.gstatic.com" not in html
    assert "https://" not in html and "gradio" not in html.lower()
    assert "🪈" not in html
    assert "private-pick" not in html
    app_src = (ROOT / "web_studio" / "app.py").read_text(encoding="utf-8")
    assert '"min-height:920px' not in app_src and "min-height:920px;" not in app_src


def test_index_contains_member_board_sections_and_desensitized_display(monkeypatch):
    import re
    monkeypatch.delenv("VIEWER_PASSWORD", raising=False)
    html = TestClient(studio().create_app()).get("/").text
    html_no_b64 = re.sub(r'data:image/[^"]+', "", html)
    for text in (
        "早盘稳选", "19:00 定稿", "临场多维", "赛前 15 分复核",
        "★ 重点", "赛前 15 分", "已撤回",
        "早盘初筛", "双轮确认", "已复核", "仅初筛", "仅临场",
    ):
        assert text in html
    assert "★ 早盘稳选" not in html
    forbidden = (
        "亚盘", "欧赔", "外盘", "盘口", "赔率", "水位", "稳胆", "博弈",
        "竞彩", "推单", "出单", "跟单", "推荐", "不推", "仓位", "轻仓", "重仓",
        "1u", "0.5u", "1.5u", "VIP", "今日主推", "临场角球", "每单", "0单",
        "高胜率", "高回报", "高收益", "稳赚", "必红", "包中",
    )
    assert not [word for word in forbidden if word in html_no_b64], f"前端包含脱敏禁用词: {[w for w in forbidden if w in html_no_b64]}"
    assert "[0,1,2].map(offset=>" in html
    assert "[0,1,2,3].map(offset=>" not in html
    assert "波次已扫" not in html and "波</" not in html
    assert "已更新 ${done}/${total}" not in html
    assert "赛前 20 分钟" not in html and "赛前20分" not in html


def test_health_and_feed_cache_force_and_headers(monkeypatch):
    monkeypatch.delenv("VIEWER_PASSWORD", raising=False)
    reads = []

    def reader():
        reads.append(1)
        return make_feed()

    cache = studio().FeedCache(reader=reader)
    client = TestClient(studio().create_app(cache))
    assert client.get("/healthz").json() == {"status": "ok"}
    first = client.get("/api/feed")
    second = client.get("/api/feed")
    forced = client.get("/api/feed?force=1")
    assert first.status_code == second.status_code == forced.status_code == 200
    assert first.headers["cache-control"] == "no-store"
    assert first.json()["schema_version"] == 1
    assert first.json()["auth_required"] is False
    assert first.json()["server_now_bjt"].endswith("+08:00")
    assert len(reads) == 2


def test_feed_cache_keeps_last_success_on_remote_errors_and_recovers():
    responses = [
        make_feed(),
        {"_error": "读取魔搭数据超时", "schema_version": 1, "picks": []},
        TimeoutError("network timeout"),
        {"schema_version": 1, "picks": [{"pick_id": "recovered"}]},
    ]

    def reader():
        value = responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    cache = studio().FeedCache(reader=reader)
    original = cache.get()
    stale_error = cache.get(force=True)
    assert stale_error["picks"] == original["picks"]
    assert stale_error["stale"] is True and "超时" in stale_error["warning"]
    stale_timeout = cache.get(force=True)
    assert stale_timeout["picks"] == original["picks"]
    assert stale_timeout["stale"] is True and "TimeoutError" in stale_timeout["warning"]
    fresh = cache.get(force=True)
    assert fresh["picks"] == [{"pick_id": "recovered"}]
    assert "stale" not in fresh and "warning" not in fresh


def test_password_gate_login_cookie_logout_and_rate_limit(monkeypatch):
    monkeypatch.setenv("VIEWER_PASSWORD", "correct-password")
    client = TestClient(studio().create_app(studio().FeedCache(reader=make_feed)))
    denied = client.get("/api/feed")
    assert denied.status_code == 401
    assert denied.json() == {"error": "unauthorized", "auth_required": True}
    assert "private-pick" not in denied.text
    for _ in range(10):
        assert client.post("/api/login", json={"password": "wrong"}).status_code == 401
    assert client.post("/api/login", json={"password": "wrong"}).status_code == 429

    # 新客户端模拟另一个来源 IP，避免失败限流影响正确口令验证。
    login_client = TestClient(studio().create_app(studio().FeedCache(reader=make_feed)))
    login = login_client.post("/api/login", json={"password": "correct-password"})
    assert login.status_code == 200
    cookie_header = login.headers["set-cookie"].lower()
    assert "httponly" in cookie_header and "samesite=lax" in cookie_header
    assert login_client.get("/api/feed").status_code == 200
    assert login_client.post("/api/logout").status_code == 200
    assert login_client.get("/api/feed").status_code == 401


def test_default_reader_download_timeout_returns_error(monkeypatch, tmp_path):
    monkeypatch.delenv("LOCAL_FEED_PATH", raising=False)
    monkeypatch.setenv("MODELSCOPE_TOKEN", "token")
    monkeypatch.setenv("FEED_REPO_ID", "private/dataset")
    monkeypatch.setattr(studio(), "DATA_TIMEOUT", 0.01)
    modelscope = ModuleType("modelscope")
    hub = ModuleType("modelscope.hub")
    downloader = ModuleType("modelscope.hub.file_download")

    def wait_forever(**kwargs):
        import time
        time.sleep(0.15)
        return str(tmp_path / "never-read.json")

    downloader.dataset_file_download = wait_forever
    monkeypatch.setitem(sys.modules, "modelscope", modelscope)
    monkeypatch.setitem(sys.modules, "modelscope.hub", hub)
    monkeypatch.setitem(sys.modules, "modelscope.hub.file_download", downloader)
    feed = studio().default_reader()
    assert "超时" in feed["_error"]


def test_requirements_and_cache_schema_validation():
    studio_module = studio()
    requirements = (ROOT / "web_studio" / "requirements.txt").read_text(encoding="utf-8")
    assert "gradio" not in requirements.lower()
    assert "modelscope" in requirements.lower()
    assert "fastapi" in requirements.lower()
    assert "uvicorn" in requirements.lower()
    try:
        studio_module.FeedCache(reader=lambda: {"schema_version": 2}).get()
    except ValueError as error:
        assert "schema_version" in str(error)
    else:
        raise AssertionError("FeedCache 必须拒绝不匹配的 schema_version")


def test_frontend_escapes_api_values_and_exposes_requested_fields():
    html = (ROOT / "web_studio" / "index.html").read_text(encoding="utf-8")
    for field in ("daily_status", "early_score", "live_score", "outcome", "server_now_bjt"):
        assert field in html
    assert "detailsMarkup" not in html and "核价参考" not in html and "盘口来源" not in html
    assert "function escapeHtml" in html
    assert "fonts.googleapis.com" not in html
    assert json.loads((ROOT / "web_studio" / "example_feed.json").read_text(encoding="utf-8"))["schema_version"] == 1


def test_frontend_has_five_column_results_and_mobile_cards():
    html = (ROOT / "web_studio" / "index.html").read_text(encoding="utf-8")
    for heading in ("比赛", "模型方向", "模型评分", "状态", "赛果"):
        assert f"<th>{heading}</th>" in html
    assert "水 ${fmtNum" not in html
    assert "[hidden]{display:none!important}" in html
    for phrase in ("命中", "走水", "未中", "待出赛果"):
        assert phrase in html
    assert 'grid-template-areas:"time status" "teams actual" "market outcome" "drawer drawer"' in html
    assert ".mobile-recommend" in html and ".mobile-model" in html
    outcomes = {pick["outcome"] for pick in json.loads((ROOT / "web_studio" / "example_feed.json").read_text(encoding="utf-8"))["picks"]}
    assert {"win", "push", "loss"} <= outcomes


def test_frontend_uses_plain_statuses_and_separates_cancelled_picks():
    html = (ROOT / "web_studio" / "index.html").read_text(encoding="utf-8")
    for phrase in ("双轮确认", "临场新晋", "早盘初筛", "预计 ", "已确认", "待复核", "仅初筛", "仅临场", "已撤回"):
        assert phrase in html
    for old_label in ("维持确认", "变线确认", "临场新增", "信号撤回", "反向撤回", "状态 / 力度", "1u 标准", "0.5u 轻仓"):
        assert old_label not in html
    assert "cancelledRowMarkup" in html and "directionMarkup(p)" in html
    assert 'class="cancelled-card"' in html and 'data-action="cancelled"' in html
    assert "state.showCancelled" in html
    assert "cancelledResultMarkup" in html
    assert 'background:#e0e7ff;color:#3730a3' in html
    assert 'background:#e0f2fe;color:#0369a1' in html
    assert 'background:#f1f5f9;color:#475569' in html
    assert '.delta.flat{background:#f1f5f9;color:#64748b}' in html
    assert all(f".result-{kind}" in html for kind in ("win", "push", "loss", "neutral"))
    assert 'const map={win:"win",half_win:"win",push:"push",half_loss:"loss",loss:"loss"}' in html
    assert 'white-space:nowrap' in html and '特殊赛况待结' in html and '特殊赛况' in html
    assert 'const isHcap=["主","客"].includes(String(p.side||""))||/让/.test(String(p.market||""))||p.early_line<0||line<0' in html
    assert 'if(isHcap&&p.early_line*line<0)tag="反让"' in html
    assert 'Number((Math.abs(line)-Math.abs(p.early_line)).toFixed(2))' in html
    assert 'Number((line-p.early_line).toFixed(2))' in html


def test_frontend_has_status_board_guides_footer_and_complete_example_feed():
    html = (ROOT / "web_studio" / "index.html").read_text(encoding="utf-8")
    for phrase in (
        'class="site-footer"', "本站仅作赛事数据统计，不构成任何决策建议",
        "主任 2串1", "任9 · 任14", "全维足球", "历史回顾",
        "早盘稳选", "临场多维", "五大联赛方向模型",
        "<b>现役模型</b><code>jc_big5_v34_lin_avg_55f / Rule-B",
        "<b>现役模型</b><code>zc_leadgen_v34_5feat_oof / Top50%",
        "<b>早盘模型</b><code>ww_win_dd_v34_ens_55f",
        "<b>临场模型</b><code>big5.v34_clean-v3.4.0 / route_b_layered",
    ):
        assert phrase in html
    feed = json.loads((ROOT / "web_studio" / "example_feed.json").read_text(encoding="utf-8"))
    assert html.count(">19:00 定</i>") == 2
    # 顶栏只展示可用入口，已封公众号只在弹窗中提示。
    social_pills = html.split('class="social-pills">', 1)[1].split("</div>", 1)[0]
    assert social_pills.count("data-follow") == 2
    assert "有米记单</span>" in social_pills and "快手 · 唯一私信</span>" in social_pills
    assert "公众号" not in social_pills and "<small>" not in social_pills
    follow_modal = html.split('id="followShade">', 1)[1].split('id="refreshToast"', 1)[0]
    copy_targets = [part.split('"', 1)[0] for part in follow_modal.split('data-copy="')[1:]]
    assert copy_targets == ["有米记单", "站长情报站"]
    assert follow_modal.index("快手 · 唯一私信处") < follow_modal.index("公众号 · 已封（请转快手联系）")
    assert '<button class="follow-ch-btn" disabled>已封</button>' in follow_modal
    assert "最稳" not in html and "搏冷" not in html and "核心主票" not in html
    statuses = {pick["track_status"] for pick in feed["picks"]}
    assert {"confirmed", "line_shifted", "added", "early_only", "attenuated", "cancelled", "reversed"} <= statuses
    assert all("early_score" in pick and "live_score" in pick for pick in feed["picks"])
    assert all("early_at_bjt" in day and "live_at_bjt" in day for day in feed["daily_status"].values())
    outcomes = {pick["outcome"] for pick in feed["picks"]}
    assert {"win", "push", "loss"} <= outcomes
    assert 'id="topNextRefresh">19:00 早场 · 赛前 15min 临场' in html
    assert "红色命中" not in html and "深灰未中" not in html and "走水" in html
    import re
    html_no_b64 = re.sub(r'data:image/[^"]+', "", html)
    sensitive = ("推荐", "推单", "不推", "轻仓", "1u", "0.5u", "仓位")
    assert not [word for word in sensitive if word in html_no_b64], "前端仍包含脱敏禁用词"
    assert "[0,1,2].map(offset=>" in html and "[0,1,2,3].map" not in html
    assert "dayLabel(" not in html
    assert "formatActualText" in html and "⚽" in html and "🚩" in html and "🟨" in html
    assert "if(state.feed?.server_now_bjt||state.serverNow)return serverDay" in html
    settled = [pick for pick in feed["picks"] if pick.get("outcome")]
    assert all(pick.get("actual_text") and ":" in pick["actual_text"] and any(e in pick["actual_text"] for e in ("⚽", "🚩", "🟨")) for pick in settled)
    shifted = next(pick for pick in feed["picks"] if pick["track_status"] == "line_shifted")
    assert shifted["early_line"] == -1.0 and shifted["live_line"] == -0.5
    assert shifted["line_delta"] == 0.5 and shifted["side"] == "客"
    assert not [word for word in sensitive if any(word in pick.get("track_reason", "") for pick in feed["picks"])]


def test_frontend_script_executes_render_without_runtime_errors():
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    assert node is not None, "离线验收需要 node 执行前端脚本运行时检查"
    html = (ROOT / "web_studio" / "index.html").read_text(encoding="utf-8")
    match = re.search(r"<script>([\s\S]*?)</script>", html)
    assert match is not None
    feed_path = (ROOT / "web_studio" / "example_feed.json").as_posix()
    harness = f"""
const fs = require("fs");
const vm = require("vm");
const elems = new Map();
let clickHandler = null;
let windScrolls = 0;
const makeEl = (id) => ({{
  id, textContent: "", innerHTML: "", className: "", hidden: false, value: "",
  style: {{}}, dataset: {{}}, attributes: {{}},
  classList: {{ values: new Set(), toggle(k,on) {{ if(on===undefined) on=!this.values.has(k); on?this.values.add(k):this.values.delete(k); }}, add(k) {{ this.values.add(k); }}, remove(k) {{ this.values.delete(k); }}, contains(k) {{ return this.values.has(k); }} }},
  setAttribute(k, v) {{ this.attributes[k] = v; }},
  addEventListener() {{}},
  closest() {{ return null; }},
  scrollIntoView() {{ if(id==="winddInline")windScrolls++; }},
  querySelectorAll() {{ return []; }},
}});
const ids = [
  "dates", "dimensions", "statusSelect", "fbPulsePill", "cancelledCard",
  "mainSection", "winddInline", "parlayBody", "parlayDates", "lotteryBody",
  "recapBody", "recapSeries", "recapRange", "updated", "topNextRefresh",
  "logout", "warnBar", "guide", "guideToggle", "refresh", "loginShade",
  "loginForm", "password", "loginError", "mobileNav", "followShade", "noticeShade", "refreshToast",
];
for (const id of ids) elems.set(id, makeEl(id));
const doc = {{
  body: makeEl("body"),
  documentElement: {{ scrollHeight: 1200 }},
  getElementById(id) {{ if (!elems.has(id)) elems.set(id, makeEl(id)); return elems.get(id); }},
  querySelector(sel) {{ return makeEl(sel); }},
  querySelectorAll() {{ return []; }},
  addEventListener(name,handler) {{ if(name==="click")clickHandler=handler; }},
}};
const sandbox = {{
  document: doc,
  window: {{ location: {{ hash: "" }}, innerHeight: 800, scrollY: 0, addEventListener() {{}}, scrollTo() {{}} }},
  localStorage: {{ getItem(k) {{ return this[k]||null; }}, setItem(k,v) {{ this[k]=v; }} }},
  fetch: async () => ({{ ok: true, status: 200, json: async () => ({{}}) }}),
  setInterval() {{ return 0; }}, clearInterval() {{}}, setTimeout() {{ return 0; }}, clearTimeout() {{}},
  Intl, Date, Math, Number, String, Array, Object, Boolean, JSON, Map, Set, RegExp, console,
}};
sandbox.window.self = sandbox.window;
sandbox.window.top = sandbox.window;
sandbox.globalThis = sandbox;
const code = {json.dumps(match.group(1))} + "\\nthis.__test = {{ state, render, resultPill, loadMoreRecapDetail, acceptFeed, chooseDate, fetchFeed, closeNotice, maybeShowNotice }};";
const script = new vm.Script(code);
const ctx = vm.createContext(sandbox);
script.runInContext(ctx);
const sample = JSON.parse(fs.readFileSync({json.dumps(feed_path)}, "utf8"));
ctx.__test.state.feed = sample;
ctx.__test.state.selectedDate = sample.current_sales_date;
ctx.__test.render();
const memberFeed = {{
  schema_version: 1,
  current_sales_date: "2026-12-11",
  server_now_bjt: "2026-12-11T21:36:00+08:00",
  warning: "远程读取超时，当前展示最近缓存",
  slot: "live",
  next_refresh: {{ label: "下波临场复核 03:15" }},
  daily_status: {{
    "2026-12-11": {{ early_state: "done_picks", early_pick_count: 2, live_review_state: "in_progress" }},
  }},
  picks: [
    {{ pick_id: "e1", section: "big5", sales_date: "2026-12-11", slot: "early", track_status: "early_only", signal_track: "main", league: "英超", matchup: "A vs B", kickoff_bjt: "2026-12-11T22:00:00+08:00", market: "全场进球", market_dim: "goal", side: "大", line: 2.5, early_score: 1.9, board_score: null, is_vip: false }},
    {{ pick_id: "l1", section: "big5", sales_date: "2026-12-11", slot: "live", track_status: "confirmed", signal_track: "main", league: "西甲", matchup: "C vs D", kickoff_bjt: "2026-12-11T21:00:00+08:00", market: "全场罚牌", market_dim: "card", side: "小", line: 4.5, early_score: 1.85, live_score: 1.95, board_score: 95.0, is_vip: true }},
  ],
  ww_win_dd: {{ by_date: {{ "2026-12-11": {{ scanned: 4, picks: [] }} }} }},
  addons_recap: {{
    football_settled: [
      {{ pick_id: "h1", sales_date: "2026-10-01", outcome: "win" }},
      {{ pick_id: "h2", sales_date: "2026-12-05", outcome: "win" }},
      {{ pick_id: "h3", sales_date: "2026-12-06", outcome: "half_win" }},
    ],
    zc_lottery: {{ settled: 2, rj9_settled: 2, sfc14_settled: 1, rj9_hit_issues: 1, sfc14_any_issues: 0, rj9_payout_yuan: 500, sfc14_payout_yuan: 0 }},
  }},
  zc_lottery: {{
    issues: [
      {{ draw_num: "26181", status: "recommended", rj9: {{ picks: [] }}, sfc14: null, settlement: {{ all_finished: true, rj9_payout_yuan: 500, sfc_payout_yuan: null }} }},
      {{ draw_num: "26180", status: "recommended", rj9: {{ picks: [] }}, sfc14: {{ picks: [] }}, settlement: {{ all_finished: true, rj9_payout_yuan: 0, sfc_payout_yuan: 0 }} }},
    ],
  }},
}};
ctx.__test.state.feed = memberFeed;
ctx.__test.state.selectedDate = "2026-12-11";
ctx.__test.render();
if (!elems.get("warnBar").textContent.includes("最近缓存")) throw new Error("warnBar ignored warning");
const mainHtml = elems.get("mainSection").innerHTML;
if (!mainHtml.includes("★ 重点")) throw new Error("V3.4 confirmed live focus badge missing");
if (!mainHtml.includes("临 95.0")) throw new Error("live board score missing for V3.4 focus pick");
if (!elems.get("recommendCount").textContent.includes("已确认 1 · 待复核 1 场")) throw new Error("missing reviewed progress count: " + elems.get("recommendCount").textContent);
if (mainHtml.includes("0.0%") || mainHtml.includes("—%")) throw new Error("broken p_unb placeholder");

// 1) 历史回顾 -> 临场多维（近 30 日）：应显示 赢全+1 / 赢半+0.5、宽幅 640、延平至 12-11 且仅 2 个更新日圆点（12-11 无点）
ctx.__test.state.recapSeries = "football";
ctx.__test.state.recapRange = "30";
ctx.__test.render();
const recap30 = elems.get("recapBody").innerHTML;
if (!recap30.includes("赢全+1 / 赢半+0.5")) throw new Error("missing 赢全+1 / 赢半+0.5");
if (!recap30.includes('viewBox="0 0 640 188"')) throw new Error("chart not widened to 640");
if (!recap30.includes("12-11")) throw new Error("chart did not extend to today 12-11");
const circleCount30 = (recap30.match(/<circle /g) || []).length;
if (circleCount30 !== 2) throw new Error("expected 2 circles (update days only), got " + circleCount30);
if (recap30.includes("3 场")) throw new Error("30d range should exclude 10-01 record");

// 2) 历史回顾 -> 临场多维（累计 all）：顶部 KPI 统计全量 3 场，但明细默认仅渲染近 30 天（2 场），加载更多后补齐 10-01
ctx.__test.state.recapRange = "all";
ctx.__test.state.recapDetailDays = 30;
ctx.__test.state.recapDetailOpen = false;
ctx.__test.render();
const recapAll = elems.get("recapBody").innerHTML;
if (!recapAll.includes("3 <small")) throw new Error("all range should include full history (3 matches)");
if (!recapAll.includes('data-action="recap-more"') || !recapAll.includes("还剩 1 场")) throw new Error("all range detail should paginate older records beyond 30d: " + recapAll);
if (recapAll.includes('acc-day-dt">10-01</span>')) throw new Error("older 10-01 detail should stay collapsed before loading more");
ctx.__test.loadMoreRecapDetail();
const recapAllExpanded = elems.get("recapBody").innerHTML;
if (!recapAllExpanded.includes('acc-day-dt">10-01</span>') || recapAllExpanded.includes('data-action="recap-more"')) throw new Error("loadMoreRecapDetail should reveal 10-01 and clear button: " + recapAllExpanded);
if (!recapAllExpanded.includes('<details class="acc-day-list hist" open>')) throw new Error("loadMoreRecapDetail should keep details open");

// 3) 历史回顾 -> 早盘稳选：应使用 cols-3 避免 4 格留白
ctx.__test.state.recapSeries = "windd";
ctx.__test.render();
if (!elems.get("recapBody").innerHTML.includes("kpi-metrics cols-3")) throw new Error("windd recap missing cols-3");

// 4) 历史回顾 -> 任9 · 任14：独立分母且 sfc14=null 应显示轮空
ctx.__test.state.recapSeries = "lottery";
ctx.__test.render();
const recapZc = elems.get("recapBody").innerHTML;
if (!recapZc.includes("2 期") || !recapZc.includes("1 期")) throw new Error("lottery recap did not separate rj9/sfc14 denominators");
if (!recapZc.includes("轮空")) throw new Error("sfc14=null should render as 轮空");
const issue={{draw_num:"26182",status:"skipped_chaotic",matches:[{{match_num:1,result:"1",full_score:"2:2"}},{{match_num:2,result:"*"}}],
  ref_selections:[["3"],["1"]],settlement:{{all_finished:true,prize_tier_label:"未中奖"}}}};
memberFeed.zc_lottery={{issues:[issue],next_preview:{{draw_num:"26183",eta_bjt:"2026-12-12T19:05+08:00"}}}};
ctx.__test.render();
const lottery=elems.get("lotteryBody").innerHTML;
if(lottery.includes("1 平局")||lottery.includes("红色命中")||!lottery.includes('aria-label="未中平">平</span>')||!lottery.includes('zc-box sel-miss">胜</span>')||!lottery.includes('zc-box ">负</span>')||!lottery.includes("官方全对")||lottery.includes("× 1")||lottery.includes("未中奖")||!lottery.includes("result result-loss"))throw new Error("轮空赛果异常");
if(elems.get("mSubLottery").textContent!=="19:05 定")throw new Error("定稿时间不准确");
if(!lottery.includes("已确认 1 场 · 命中 0 场"))throw new Error("官方全对混入参考命中");
for(const [kind,tone] of Object.entries({{won:"win",half_win:"win",void:"push",push:"push",lost:"loss",half_loss:"loss",neutral:"neutral"}})){{
  if(!ctx.__test.resultPill(kind,"0").includes('result-'+tone+'"')||!ctx.__test.resultPill(kind,"0").includes(">0</span>"))throw new Error("结果样式不一致");
}}
delete issue.ref_selections;
issue.matches[0].probs=[0.9,0.05,0.05];
ctx.__test.render();
if(!elems.get("lotteryBody").innerHTML.includes("本期无整套方案")||elems.get("lotteryBody").innerHTML.includes("zc-grid-table"))throw new Error("轮空无参考时不应渲染参考表");
issue.status="recommended";
issue.sfc14={{selections:[["1"],["3"]]}};
issue.settlement={{all_finished:true,official:false,sfc_first_hits:1}};
ctx.__test.render();
if(!elems.get("lotteryBody").innerHTML.includes("预计命中")||!elems.get("recapBody").innerHTML.includes("待开奖"))throw new Error("提前结算");
issue.settlement.official=true;
ctx.__test.render();
if(!elems.get("recapBody").innerHTML.includes("待公布奖金"))throw new Error("奖金待定被当作未中");
// 同一批比赛方向变化也应上报，时间戳和预告变化不单独提醒。
const visit=tab=>{{ctx.__test.state.activeTab=tab;ctx.__test.render()}};
visit("football");visit("lottery");visit("recap");visit("parlay");
memberFeed.picks[0].side="小";
memberFeed.picks[1].outcome="win";
memberFeed.zc_lottery.next_preview.draw_num="26184";
ctx.__test.render();
if(elems.get("badgeFootball").textContent!=="1"||elems.get("mBadgeRecap").textContent!=="1"||!elems.get("badgeLottery").hidden)throw new Error("未读变更计数错误");
visit("football");visit("recap");visit("parlay");
memberFeed.updated_at_bjt="2026-12-11T21:37:00+08:00";
ctx.__test.render();
if(!elems.get("mBadgeFootball").hidden||!elems.get("badgeRecap").hidden)throw new Error("已读后重复提醒");
issue.sfc14.p_pred=0.0682;
issue.rj9={{selected_indices:[0],p_pred:0.4268,slips:[{{selections:[["3"]],p_pred:0.1682,bets:1,stake_yuan:2}},{{selections:[["1"]],bets:1,stake_yuan:2}}]}};
ctx.__test.state.zcMode="rj9";
ctx.__test.render();
if(elems.get("mBadgeLottery").textContent!=="1")throw new Error("同一期多票应只提醒一次");
visit("lottery");
const tickets=elems.get("lotteryBody").innerHTML;
if(!tickets.includes("：胜")||!tickets.includes("42.68%")||!tickets.includes("16.82%")||!tickets.includes("¥4")||tickets.includes("注")||!tickets.includes("zc-segment miss")||!tickets.includes("复制整套")||!tickets.includes("zc-diff"))throw new Error("整套信息不完整");
ctx.__test.state.zcSlipIdx=1;
ctx.__test.render();
if(!elems.get("lotteryBody").innerHTML.includes("zc-segment hit")||!elems.get("lotteryBody").innerHTML.includes("任9 第2票")||!elems.get("badgeLottery").hidden)throw new Error("切票异常");
ctx.__test.state.zcMode="sfc14";
ctx.__test.render();
if(!elems.get("lotteryBody").innerHTML.includes("6.82%")||elems.get("lotteryBody").innerHTML.includes("42.68%"))throw new Error("玩法概率混用");
if(!elems.get("lotteryBody").innerHTML.includes("zc-segment special"))throw new Error("官方全对格异常");
issue.settlement={{all_finished:false,settled_matches:2}};
issue.matches[0].result="0";
ctx.__test.render();
if(!elems.get("lotteryBody").innerHTML.includes('aria-label="未中负">负</span>')||!elems.get("lotteryBody").innerHTML.includes("仍可中二等奖"))throw new Error("单错奖级异常");
issue.matches[1].result="1";
ctx.__test.render();
if(!elems.get("lotteryBody").innerHTML.includes("已无获奖机会"))throw new Error("双错奖级异常");
delete issue.sfc14.p_pred;
ctx.__test.render();
if(elems.get("lotteryBody").innerHTML.includes("模型估计"))throw new Error("缺少概率时不得补值");
// 5) 已开奖未命中：任9 / 任14 行右侧应展示当期官方奖金额度 + 命中场数（如 8/9、11/14），全部期次表亦展示命中场数
const settledMiss={{
  draw_num:"26183",status:"recommended",
  matches:Array.from({{length:14}},(_,i)=>({{match_num:i+1,result:i===0||i===10||i===11?"0":"3"}})),
  rj9:{{selected_indices:[0,1,2,3,4,5,6,7,8],slips:[{{selections:Array.from({{length:9}},()=>["3"]),bets:1,stake_yuan:2}}]}},
  sfc14:{{selections:Array.from({{length:14}},()=>["3"])}},
  settlement:{{all_finished:true,official:true,rj9_hits:0,rj9_payout_yuan:0,rj9_prize_yuan:1852,sfc_first_hits:0,sfc_second_hits:0,sfc_payout_yuan:0,sfc_first_prize_yuan:1280000,sfc_second_prize_yuan:18400}},
}};
memberFeed.zc_lottery={{issues:[settledMiss]}};
ctx.__test.state.selectedZcDraw="26183";
ctx.__test.state.recapSeries="lottery";
ctx.__test.render();
const lotMissHtml=elems.get("lotteryBody").innerHTML;
const recapMissHtml=elems.get("recapBody").innerHTML;
if(!lotMissHtml.includes("当期 ¥1,852")||!lotMissHtml.includes("<b>8</b><i>/</i><em>9</em>"))throw new Error("任9未命中缺少当期奖金或命中场数: "+lotMissHtml);
if(!lotMissHtml.includes("一等 ¥128万")||!lotMissHtml.includes("二等 ¥1.8万")||!lotMissHtml.includes("<b>11</b><i>/</i><em>14</em>"))throw new Error("任14未命中缺少官方奖金或命中场数: "+lotMissHtml);
if(!recapMissHtml.includes("<b>8</b><i>/</i><em>9</em>")||!recapMissHtml.includes("<b>11</b><i>/</i><em>14</em>"))throw new Error("全部期次开奖表缺少命中场数: "+recapMissHtml);
memberFeed.jc_parlay={{by_date:{{"2026-12-12":{{parlays:[{{result:"lost",combined_odds:2.4,legs:[{{home_team:"卡利亚里",away_team:"威尼斯",label:"让负(-1)",full_score:"0:0",result:"won"}},{{home_team:"伊普斯维奇",away_team:"纽卡斯尔联",label:"让胜(+1)",full_score:"0:3",result:"lost"}}]}}]}}}}}};
ctx.__test.state.recapSeries="parlay";
ctx.__test.render();
const parlayRecapHtml=elems.get("recapBody").innerHTML;
if(!parlayRecapHtml.includes('hist-outcome loss">未中</b>')||parlayRecapHtml.includes("#098254"))throw new Error("2串1未中配色未统一为黑色: "+parlayRecapHtml);

// 6) 日期自动跟随只在用户未主动浏览历史日时生效。
const dayFeed=(date,clock)=>{{const calendar=new Date(date+"T00:00:00Z");if(clock<"12:00")calendar.setUTCDate(calendar.getUTCDate()+1);return {{current_sales_date:date,server_now_bjt:calendar.toISOString().slice(0,10)+"T"+clock+":00+08:00",picks:[],daily_status:{{}}}}}};
ctx.__test.acceptFeed(dayFeed("2026-12-09","11:59"));
if(ctx.__test.state.selectedDate!=="2026-12-09"||!ctx.__test.state.followCurrentDate)throw new Error("initial day should follow current sales date");
ctx.__test.acceptFeed(dayFeed("2026-12-11","12:01"));
if(ctx.__test.state.selectedDate!=="2026-12-11")throw new Error("following date did not move after 12:00");
ctx.__test.chooseDate("2026-12-08");
ctx.__test.acceptFeed(dayFeed("2026-12-12","12:05"));
if(ctx.__test.state.selectedDate!=="2026-12-08"||ctx.__test.state.followCurrentDate)throw new Error("manual history date was overwritten");
ctx.__test.chooseDate("2026-12-12");
ctx.__test.acceptFeed(dayFeed("2026-12-13","12:03"));
if(ctx.__test.state.selectedDate!=="2026-12-13"||!ctx.__test.state.followCurrentDate)throw new Error("choosing latest day did not restore follow mode");

// 7) 主任空状态仅给有 Feed 内容的栏目入口，早盘入口跳转并定位内嵌区域。
const emptyFeed={{
  current_sales_date:"2026-12-13",server_now_bjt:"2026-12-13T20:00:00+08:00",picks:[],
  daily_status:{{"2026-12-13":{{early_state:"done_empty",fixture_count:4}}}},
  ww_win_dd:{{by_date:{{"2026-12-13":{{picks:[{{home_team:"A",away_team:"B"}}]}}}}}},
  jc_parlay:{{by_date:{{"2026-12-13":{{parlays:[],matched_onsale_matches:4}}}}}},
  zc_lottery:{{issues:[
    {{draw_num:"26180",status:"recommended",rj9:{{selected_indices:[0],slips:[{{selections:[["3"]]}}]}},sfc14:null,settlement:{{all_finished:true}}}},
    {{draw_num:"26182",status:"recommended",rj9:{{selected_indices:[0],slips:[{{selections:[["3"]]}}]}},sfc14:null}},
  ]}},
}};
ctx.__test.acceptFeed(emptyFeed);ctx.__test.state.selectedDate="2026-12-13";ctx.__test.render();
const emptyParlay=elems.get("parlayBody").innerHTML;
if(!emptyParlay.includes("早盘稳选 · 1 场")||!emptyParlay.includes("任9 · 26182 期")||emptyParlay.includes("26180")||emptyParlay.includes("全维足球 ·"))throw new Error("empty state links did not match available sections or showed a finished issue: "+emptyParlay);
if(!elems.get("mainSection").innerHTML.includes('data-open-tab="football" data-open-windd="1"'))throw new Error("main empty state missing early section jump");
const availableFeed={{...emptyFeed,picks:[{{pick_id:"fb",section:"big5",sales_date:"2026-12-13",track_status:"early_only"}}]}};
ctx.__test.acceptFeed(availableFeed);ctx.__test.state.selectedDate="2026-12-13";ctx.__test.render();
if(!elems.get("parlayBody").innerHTML.includes("全维足球 · 1 场有效信号"))throw new Error("available football content missing its entry");
const openEvent={{target:{{closest(sel){{return sel==="[data-open-tab]"?{{dataset:{{openTab:"football",openWindd:"1"}}}}:null;}}}}}};
clickHandler(openEvent);
if(ctx.__test.state.activeTab!=="football"||windScrolls!==1)throw new Error("early section jump did not open football and scroll to inline area");

// 8) 复核摘要与单场时间从服务器时钟和开球时间推算。
const reviewFeed={{
  current_sales_date:"2026-12-13",server_now_bjt:"2026-12-13T20:00:00+08:00",
  daily_status:{{"2026-12-13":{{live_review_state:"in_progress"}}}},
  picks:[
    {{pick_id:"soon",section:"big5",sales_date:"2026-12-13",track_status:"early_only",kickoff_bjt:"2026-12-13T20:23:00+08:00",market_dim:"goal"}},
    {{pick_id:"now",section:"big5",sales_date:"2026-12-13",track_status:"attenuated",kickoff_utc:"2026-12-13T12:00:00Z",market_dim:"goal"}},
  ],
}};
ctx.__test.acceptFeed(reviewFeed);ctx.__test.state.selectedDate="2026-12-13";ctx.__test.render();
const reviewHtml=elems.get("mainSection").innerHTML;
if(!reviewHtml.includes("约 8 分钟后更新")||!reviewHtml.includes("正在复核"))throw new Error("per-match review timing missing: "+reviewHtml);
if(elems.get("recommendCount").textContent!=="已确认 0 · 待复核 2 场")throw new Error("review totals missing from left summary");
if(elems.get("waveReceipt").textContent!=="下次约 20:08（1 场）")throw new Error("right summary should only show next estimated wave: "+elems.get("waveReceipt").textContent);
reviewFeed.picks.forEach(p=>p.track_status="confirmed");ctx.__test.render();
if(elems.get("waveReceipt").textContent!=="")throw new Error("next review summary should be blank when nothing is pending");

// 9) 公告的所有关闭操作均持久化；刷新后不再打开。
elems.get("noticeShade").classList.add("show");
ctx.__test.closeNotice();
if(sandbox.localStorage.zz_notice_dismissed_v20261211!=="1"||elems.get("noticeShade").classList.contains("show"))throw new Error("notice close did not persist read state");
ctx.__test.maybeShowNotice();
if(elems.get("noticeShade").classList.contains("show"))throw new Error("read notice reopened");
for(const selector of ["#noticeOk","#noticeClose","#noticeDismiss"]){{
  sandbox.localStorage.setItem("zz_notice_dismissed_v20261211","0");
  clickHandler({{target:{{closest(sel){{return sel===selector?{{}}:null;}}}}}});
  if(sandbox.localStorage.zz_notice_dismissed_v20261211!=="1")throw new Error("notice action did not save read state: "+selector);
}}
sandbox.localStorage.setItem("zz_notice_dismissed_v20261211","0");
const noticeShade=elems.get("noticeShade");
clickHandler({{target:noticeShade}});
if(sandbox.localStorage.zz_notice_dismissed_v20261211!=="1")throw new Error("shade close did not save read state");
const workingStorage=sandbox.localStorage;
sandbox.localStorage={{getItem(){{throw new Error("blocked")}},setItem(){{throw new Error("blocked")}}}};
ctx.__test.closeNotice();ctx.__test.maybeShowNotice();
if(!elems.get("noticeShade").classList.contains("show"))throw new Error("storage exception should not stop notice display");
elems.get("noticeShade").classList.remove("show");sandbox.localStorage=workingStorage;

// 10) 手动刷新比较更新时间与核心内容，并给出成功/无变化反馈。
const refreshFeed={{current_sales_date:"2026-12-13",server_now_bjt:"2026-12-13T20:00:00+08:00",updated_at_bjt:"2026-12-13T20:00:00+08:00",picks:[],daily_status:{{}}}};
ctx.__test.acceptFeed(refreshFeed);
let nextRefresh={{...refreshFeed,updated_at_bjt:"2026-12-13T20:01:00+08:00",picks:[{{pick_id:"new",sales_date:"2026-12-13",section:"big5",track_status:"added"}}]}};
ctx.fetch=async()=>({{ok:true,status:200,json:async()=>nextRefresh}});
await ctx.__test.fetchFeed(true);
if(!elems.get("refreshToast").textContent.includes("已更新 · 20:01"))throw new Error("changed feed refresh did not show update");
let contentOnlyRefresh={{...nextRefresh,picks:[...nextRefresh.picks,{{pick_id:"second",sales_date:"2026-12-13",section:"big5",track_status:"early_only"}}]}};
ctx.fetch=async()=>({{ok:true,status:200,json:async()=>contentOnlyRefresh}});
await ctx.__test.fetchFeed(true);
if(!elems.get("refreshToast").textContent.includes("已更新 · 20:01"))throw new Error("core content version was ignored when timestamp stayed the same");
ctx.fetch=async()=>({{ok:true,status:200,json:async()=>contentOnlyRefresh}});
await ctx.__test.fetchFeed(true);
if(!elems.get("refreshToast").textContent.includes("当前已是最新 · 20:01"))throw new Error("unchanged feed refresh did not show current status");
ctx.fetch=async()=>{{throw new Error("offline")}};
await ctx.__test.fetchFeed(true);
if(!elems.get("refreshToast").textContent.includes("刷新失败"))throw new Error("failed refresh did not show failure");

"""
    harness = harness.replace('const fs = require("fs");', 'const fs = require("fs");\n(async()=>{')
    harness += '\n})().catch(err=>{console.error(err);process.exitCode=1});\n'
    proc = subprocess.run([node, "-"], input=harness, capture_output=True, text=True, encoding="utf-8", check=False)
    assert proc.returncode == 0, f"前端 JS 运行检查失败：{proc.stderr}\n{proc.stdout}"


def test_preview_is_separate_from_live():
    client = TestClient(studio().create_preview())
    assert "/api/replay" in client.get("/replay").text
    assert TestClient(studio().create_app()).get("/api/replay").status_code == 404
    assert "/api/demo" in client.get("/demo").text
    assert "/api/demo" not in client.get("/board").text
    assert "模拟数据" in client.get("/api/demo").json()["warning"]
    assert TestClient(studio().create_app()).get("/api/demo").status_code == 404


def test_full_cumulative_history_exceeds_365_days(tmp_path):
    """后端历史累计不再截断 365 天，430 天前的全维、早盘稳选与主任 2 串 1 均完整下发。"""
    import sqlite3
    from datetime import date, datetime
    from app import publish_to_modelscope as pub

    picks_dir = tmp_path / "picks"
    snaps = tmp_path / "snapshots"
    picks_dir.mkdir()
    snaps.mkdir()
    old_day = "2025-10-01"  # 距 2026-12-13 超过 430 天
    today = date(2026, 12, 13)
    now = datetime(2026, 12, 13, 20, 0, tzinfo=pub.BJT)

    # 写 1 场 430+ 天前的已结算临场主线记录（带主库比分）
    db = tmp_path / "hist.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, kickoff_utc TEXT, fetched_at TEXT, "
            "status TEXT, home_goals INTEGER, away_goals INTEGER, home_corners INTEGER, away_corners INTEGER, "
            "home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER, raw_json TEXT)"
        )
        conn.execute(
            "INSERT INTO fixtures VALUES (90001,'2025-10-01T18:00:00Z','2025-10-01T21:00:00Z','finished',3,1,5,4,2,2,0,0,'{}')"
        )
    (snaps / f"live_{old_day}.csv").write_text(
        "match_id,fixture_id,kickoff_utc,league,matchup,market,market_key,side_tag,line,hk_odds,score,decision_type,stake_units\n"
        "90001,90001,2025-10-01T18:00:00Z,英超,A vs B,全场大小球,goal_line,over,2.5,0.90,1.90,official_pick,1.0\n",
        encoding="utf-8-sig",
    )
    (snaps / f"ww_win_dd_{old_day}.json").write_text(
        json.dumps({"picks": [{"home_team": "A", "away_team": "B", "label": "主胜", "result": "won", "pnl_u": 0.6}]}),
        encoding="utf-8",
    )
    (snaps / f"jc_parlay_{old_day}.json").write_text(
        json.dumps({"parlays": [{"result": "won", "combined_odds": 2.4, "legs": []}]}),
        encoding="utf-8",
    )

    feed = pub.build_feed(
        "live",
        now=now,
        picks_dir=picks_dir,
        snapshots=snaps,
        target_day=today,
        db_path=db,
    )
    fb_dates = {p["sales_date"] for p in feed["addons_recap"]["football_settled"]}
    assert old_day in fb_dates
    assert old_day in feed["ww_win_dd"]["by_date"]
    assert old_day in feed["jc_parlay"]["by_date"]
