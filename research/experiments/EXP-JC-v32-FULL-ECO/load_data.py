"""一次性提取竞彩/传足可用的真早盘，数据库连接严格只读。"""
from __future__ import annotations

from contextlib import closing
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
from core.common import BIG5_LEAGUES, FIVEDOLLAR_CUPS, FIVEDOLLAR_INTL, FIVEDOLLAR_LEAGUES
from core.common import NON_BIG5_LEAGUES, open_readonly_db
from core.zc_history import pull_external
from core.zc_elo import _normal_elo, pull_elo  # 既有 Elo 缺失审计通过本模块调用名称归一化
from core.team_lookup import loose_key, name_key, translate_name

HERE = Path(__file__).resolve().parent
MAIN_DB = ROOT / "data/europe_football.sqlite3"
LOTTERY_DB = ROOT / "data/jingcai_lottery.sqlite3"
BJT = "Asia/Shanghai"
MIN_15 = pd.Timedelta(minutes=15)
H19 = pd.Timedelta(hours=19)
H12 = pd.Timedelta(hours=12)
DOMAIN = {
    **{FIVEDOLLAR_LEAGUES[name]: "M1" for name in BIG5_LEAGUES},
    **{FIVEDOLLAR_LEAGUES[name]: "M2" for name in NON_BIG5_LEAGUES},
    **dict.fromkeys(FIVEDOLLAR_CUPS.values(), "M3"),
    **dict.fromkeys(FIVEDOLLAR_INTL.values(), "M4"),
}
JC_LEAGUE_DOMAIN = {
    **dict.fromkeys(("英格兰超级联赛", "意大利甲级联赛", "西班牙甲级联赛", "德国甲级联赛", "法国甲级联赛"), "M1"),
    **dict.fromkeys(("英格兰冠军联赛", "意大利乙级联赛", "西班牙乙级联赛", "德国乙级联赛",
                     "法国乙级联赛", "荷兰甲级联赛", "葡萄牙超级联赛"), "M2"),
    **dict.fromkeys(("欧洲冠军联赛", "欧罗巴联赛", "欧洲协会联赛", "英格兰足总杯", "英格兰联赛杯",
                     "西班牙国王杯", "德国杯", "意大利杯", "法国杯"), "M3"),
    **dict.fromkeys(("欧洲国家联赛", "世界杯预选赛", "世界杯", "欧洲杯", "欧洲杯预选赛", "美洲杯", "非洲杯",
                     "非洲杯预选赛", "亚洲杯", "国际赛", "CONCACAF Nations League"), "M4"),
}
# 沿用历史体彩桥接的官译补丁。其余名称走项目已维护的球队对照表。
NAME_PATCH = {
    "皇马": "皇家马德里", "巴萨": "巴塞罗那", "马竞": "马德里竞技",
    "巴黎圣曼": "巴黎圣日耳曼", "巴黎圣日尔曼": "巴黎圣日耳曼", "国米": "国际米兰",
    "维拉": "阿斯顿维拉", "巴伦西亚": "瓦伦西亚", "纽卡斯尔": "纽卡斯尔联",
    "热刺": "托特纳姆热刺", "拜仁": "拜仁慕尼黑", "多特": "多特蒙德", "莱比锡红牛": "莱比锡RB",
    "莱比锡": "莱比锡RB", "门兴": "门兴格拉德巴赫", "尤文": "尤文图斯",
    "云达不来梅": "云达不莱梅", "不来梅": "云达不莱梅", "伍尔弗汉普顿": "狼队", "伍尔弗": "狼队",
    "南安普敦": "南安普顿", "布赖顿": "布莱顿", "莱切斯特城": "莱斯特城", "莱切斯特": "莱斯特城",
    "马洛卡": "马略卡", "巴利亚多利德": "巴拉多利德", "巴利亚多": "巴拉多利德", "维戈塞尔塔": "塞尔塔",
    "基尔": "荷尔斯泰因基尔", "埃尔沃斯堡": "埃尔弗斯贝格", "埃沃斯堡": "埃尔弗斯贝格",
    "弗洛西诺内": "弗罗西诺内", "弗洛西诺": "弗罗西诺内", "萨勒尼塔纳": "Salernitana",
    "萨勒尼塔": "Salernitana", "阿雅克肖": "AC Ajaccio", "圣旺红星": "红星",
}
# 扩池主库中的英文名与主任全称。每行仅收录可唯一确认的同队异名；
# 明确不把国家队 U20/U23 名称折叠到成年队。
BRIDGE_NAMES = """
里斯本竞技|Sporting|葡萄牙体育
吉马良斯|Guimaraes
埃斯托里尔|Estoril
吉维森特|Gil Vicente
阿罗卡|FC Arouca
法马利康|Famalicao
卡萨皮亚|Casa Pia
里奥阿维|Rio Ave
摩雷伦斯|Moreirense
圣克拉拉|Santa Clara
阿马多拉|Estrela Amadora
博阿维斯塔|Boavista
维兹拉|Vizela
沙维什|Chaves
阿维斯SAD|AVS
波尔蒂芒尼斯|Portimonense
马里迪莫|Maritimo
葡萄牙国民|Nacional
法伦斯|SC Farense
阿尔维卡|Alverca
通德拉|Tondela
费雷拉|Pacos Ferreira
维塞乌|Academico Viseu
乌德勒支|乌得勒支|FC Utrecht
SBV精英|鹿特丹精英|Excelsior
瓦尔韦克|RKC
布雷达|NAC
维迪斯|Vitesse
埃门|FC Emmen
阿尔梅勒城|Almere City|Almere City FC
不伦瑞克|布伦瑞克|Eintracht Braunschweig
明斯特普鲁士|普鲁士明斯特|SC Preussen Munster
韦恩|韦恩威斯巴登|Wehen SV
德累斯顿|德累斯顿迪纳摩|Dynamo Dresden
阿纳西|阿讷西|Annecy
波城FC|波城|Pau
卡昂|Caen
奎维利鲁昂|US Quevilly
瓦朗谢纳|Valenciennes
波尔多|Bordeaux
尼姆|Nimes
尼奥尔|Niort
孔卡诺|Concarneau
加的夫城|卡迪夫城|Cardiff
哈德斯菲尔德|Huddersfield
罗瑟汉姆|Rotherham
牛津联|Oxford Utd
雷克斯汉姆|雷克瑟姆|Wrexham
谢菲尔德星期三|Sheff Wed
维冈竞技|Wigan
普利茅斯|Plymouth
朴次茅斯|朴茨茅斯|Portsmouth
格拉斯哥流浪者|Rangers
卡拉巴赫|FK Qarabag
哥本哈根|FC Copenhagen
萨尔茨堡|FC Salzburg
费伦茨瓦罗斯|Ferencvarosi TC
谢里夫|Sheriff Tiraspol
马尔默|Malmo FF
莫尔德|Molde
年轻人|Young Boys
卢多戈雷茨|Ludogorets Razgrad
塞萨洛尼基|PAOK Salonika
海法马卡比|Maccabi Haifa
赫根|BK Hacken
赫尔辛基|HJK Helsinki
布加勒斯特星|FCSB
埃尔夫斯堡|Elfsborg
巴塞尔|Basel
亨克|Genk
沙姆洛克流浪|Shamrock Rovers
基辅迪纳摩|Dynamo Kiev|Dynamo Kyiv
克拉克斯维克|KI Klaksvik|KÍ Klaksvík
佐加顿斯|Djurgarden
哈茨|Hearts
新圣徒|The New Saints
兹林尼斯基|Zrinjski Mostar
维也纳快速|Rapid Vienna
谢尔本|Shelbourne
华沙军团|Legia Warsaw
里耶卡|HNK Rijeka
奥林匹亚|Olimpija Ljubljana
阿伯丁|Aberdeen
塞尔维特|Servette
贝尔格莱德游击|Partizan Belgrade
克卢日|CFR Cluj
锡尔克堡|Silkeborg IF
奥胡斯|AGF Aarhus
雷克雅未克维京人|Vikingur Reykjavik
里加足球学校|Rigas FS
阿斯塔纳|FC Astana
苏黎世|FC Zurich
琴斯托霍瓦|Rakow Czestochowa
贝雷达比历克|Breidablik
安特卫普|Antwerp
圣加仑|St Gallen
色格拉布鲁日|Cercle Brugge
明斯克迪纳摩|Dinamo Minsk
希腊人竞技|Apoel Nicosia
洛桑|Lausanne Sports
奥洛穆茨|Sigma Olomouc
萨姆松体育|Samsunspor
利马索尔阿波罗|Apollon Limassol
特尔纳瓦斯巴达|Spartak Trnava
博莱斯拉夫|Mlada Boleslav
第聂伯罗特警|Dnipro-1
拉恩|Larne
阿尔马维尔诺亚|Noah
佩特罗库|CS Petrocub
埃里温凤凰|Pyunik Yerevan
锡瓦斯体育|Sivasspor
巴奇卡托波拉|FK Backa Topola|TSC
奥地利维也纳|FK Austria Vienna
哈姆伦斯巴达人|Hamrun Spartans
奥林匹亚科斯|Olympiakos
巴西|Brazil
阿根廷|Argentina
日本|Japan
乌拉圭|Uruguay
澳大利亚|Australia
韩国|South Korea
哥伦比亚|Colombia
中国|China PR
厄瓜多尔|Ecuador
巴拉圭|Paraguay
智利|Chile
沙特阿拉伯|Saudi Arabia
摩洛哥|Morocco
委内瑞拉|Venezuela
乌兹别克斯坦|Uzbekistan
伊拉克|Iraq
美国|USA
卡塔尔|Qatar
爱尔兰|Rep of Ireland
玻利维亚|Bolivia
加拿大|Canada
约旦|Jordan
秘鲁|Peru
印度尼西亚|Indonesia
伊朗|Iran
墨西哥|Mexico
阿联酋|United Arab Emirates
塞内加尔|Senegal
突尼斯|Tunisia
科特迪瓦|Ivory Coast
巴林|Bahrain
加纳|Ghana
埃及|Egypt
尼日利亚|Nigeria
南非|South Africa
阿曼|Oman
喀麦隆|Cameroon
阿尔及利亚|Algeria
泰国|Thailand
巴拿马|Panama
吉尔吉斯斯坦|Kyrgyzstan
越南|Vietnam
塔吉克斯坦|Tajikistan
哥斯达黎加|Costa Rica
科威特|Kuwait
新加坡|Singapore
刚果(金)|DR Congo
马来西亚|Malaysia
新西兰|New Zealand
中国香港|Hong Kong
佛得角|Cape Verde
马里|Mali
巴勒斯坦|Palestine
菲律宾|Philippines
叙利亚|Syria
印度|India
黎巴嫩|Lebanon
库拉索|Curacao
牙买加|Jamaica
土库曼斯坦|Turkmenistan
坦桑尼亚|Tanzania
安哥拉|Angola
赤道几内亚|Equatorial Guinea
苏丹|Sudan
布基纳法索|Burkina Faso
莫桑比克|Mozambique
安道尔|Andorra
赞比亚|Zambia
孟加拉国|Bangladesh
巴基斯坦|Pakistan
加蓬|Gabon
乌干达|Uganda
津巴布韦|Zimbabwe
科摩罗|Comoros
贝宁|Benin
海地|Haiti
博茨瓦纳|Botswana
苏里南|Suriname
新喀里多尼亚|New Caledonia
洪都拉斯|Honduras
也门|Yemen
缅甸|Myanmar
毛里塔尼亚|Mauritania
几内亚比绍|Guinea-Bissau
冈比亚|Gambia
纳米比亚|Namibia
马尔代夫|Maldives
捷克|Czech Republic
土耳其|Turkey
朝鲜|North Korea
"""
EXACT_NAMES = {
    name_key(name): name_key(group[0])
    for line in BRIDGE_NAMES.strip().splitlines() if (group := line.split("|"))
    for name in group
}


def utc(values):
    return pd.to_datetime(values, utc=True, format="mixed", errors="coerce")


def week_clock(kickoff):
    """v31 销售日按北京时间 12:00 切日，周中和周末停售分别为 22:00/23:00。"""
    local = kickoff.dt.tz_convert(BJT)
    day = (local - H12).dt.normalize()
    cutoff = day + H19
    sale_stop = day + pd.to_timedelta(np.where(day.dt.weekday.ge(5), 23, 22), unit="h")
    return day, cutoff.dt.tz_convert("UTC"), sale_stop.dt.tz_convert("UTC")


def calendar_season(day):
    start = day.dt.year - day.dt.month.lt(7)
    return (start % 100).astype("Int64").astype("string").str.zfill(2) + "/" + (
        (start + 1) % 100
    ).astype("Int64").astype("string").str.zfill(2)


@lru_cache(maxsize=None)
def team_key(value):
    cleaned = re.sub(r"\s+", "", str(value or ""))
    direct = EXACT_NAMES.get(name_key(cleaned))
    if direct:
        return direct
    translated = re.sub(r"\s+", "", str(translate_name(cleaned) or cleaned))
    canonical = name_key(NAME_PATCH.get(cleaned, NAME_PATCH.get(translated, translated)))
    return EXACT_NAMES.get(canonical, canonical) or loose_key(cleaned)


def bridge_missing(menu, fixtures):
    """复用双队名与日期规则。仅唯一最佳匹配；比分另行审计，避免按赛果筛桥。"""
    reference = fixtures[["main_fixture_id", "domain_main", "kickoff_utc", "main_home", "main_away"]].copy()
    reference["home_key"] = reference.main_home.fillna("").map(team_key)
    reference["away_key"] = reference.main_away.fillna("").map(team_key)
    # 同时匹配主库 UTC/BJT 日期，容许公开日期显示因时区差一天。
    reference["utc_day"] = reference.kickoff_utc.dt.tz_localize(None).dt.normalize()
    reference["bjt_day"] = reference.kickoff_utc.dt.tz_convert(BJT).dt.tz_localize(None).dt.normalize()
    pending = menu.loc[menu.main_fixture_id.isna() & menu.in_scope]
    answers = []
    for suffix in ("_all", ""):
        search = pending[["source_key", "reported_day", "domain"]].copy()
        search["home_key"] = pending[f"home_team{suffix}"].fillna("").map(team_key)
        search["away_key"] = pending[f"away_team{suffix}"].fillna("").map(team_key)
        search = search.loc[search.home_key.ne("") & search.away_key.ne("")]
        found = search.merge(reference, on=["home_key", "away_key"])
        found = found.loc[found.domain.isna() | found.domain.eq(found.domain_main)].copy()
        gap = np.minimum((found.reported_day - found.utc_day).abs(), (found.reported_day - found.bjt_day).abs())
        found = found.loc[gap.le(pd.Timedelta(days=1))].assign(gap=gap)
        winners = found.loc[found.gap.eq(found.groupby("source_key").gap.transform("min"))]
        winners = winners.loc[~winners.source_key.duplicated(keep=False)]
        answers.append(winners[["source_key", "main_fixture_id"]].assign(
            supplement="all_name_cn" if suffix else "abbr_name_cn"
        ))
        # 全称有候选但不唯一时，简称无法充分消歧。
        pending = pending.loc[~pending.source_key.isin(found.source_key)]
    return pd.concat(answers, ignore_index=True)


def attach_bridge(menu, bridge, fixtures, source):
    stored = bridge.loc[bridge.source_type.eq(source), ["source_key", "main_fixture_id", "match_method"]]
    menu = menu.merge(stored, on="source_key", how="left", validate="one_to_one")
    # 域不一致的旧桥接，以及主库已取消或移除的比赛均不可复用。
    fixt_domain = menu.main_fixture_id.map(fixtures.set_index("main_fixture_id").domain_main)
    keep = fixt_domain.notna() & (menu.domain.isna() | menu.domain.eq(fixt_domain))
    menu["main_fixture_id"] = menu.main_fixture_id.where(keep & menu.in_scope).astype("Int64")
    menu["bridge_method"] = ("stored:" + menu.match_method).where(menu.main_fixture_id.notna())
    supplement = bridge_missing(menu, fixtures).set_index("source_key")
    menu["main_fixture_id"] = menu.main_fixture_id.fillna(menu.source_key.map(supplement.main_fixture_id)).astype("Int64")
    menu["bridge_method"] = menu.bridge_method.fillna("supplement:" + menu.source_key.map(supplement.supplement))
    menu = menu.merge(fixtures, on="main_fixture_id", how="left", validate="many_to_one")
    menu["domain"] = menu.domain.fillna(menu.domain_main)
    menu["score_verified"] = (
        menu.home_goals.notna() & menu.away_goals.notna()
        & menu.home_goals.eq(menu.main_home_goals) & menu.away_goals.eq(menu.main_away_goals)
    )
    return menu.drop(columns=["in_scope", "domain_main", "match_method", "main_home_goals", "main_away_goals"])


def attach_jc_quotes(jc, history):
    """同玩法取 19:00 前首末条完整真盘，序号解决同秒重复，历史行保留自身让球。"""
    quotes = history.merge(jc[["match_id", "cutoff_utc", "early_excluded", "is_cancel"]], on="match_id")
    quotes["ts"] = (pd.to_datetime(quotes.update_time_bjt, format="mixed", errors="coerce")
                    .dt.tz_localize(BJT).dt.tz_convert("UTC"))
    odds = quotes[["h", "d", "a"]]
    usable = (np.isfinite(odds) & odds.gt(1.0)).all(axis=1)
    usable &= quotes.pool_code.eq("HAD") | (
        quotes.goal_line.notna() & quotes.goal_line.ne(0) & quotes.goal_line.mod(1).eq(0)
    )
    quotes = quotes.loc[usable & quotes.ts.le(quotes.cutoff_utc) & ~quotes.early_excluded & ~quotes.is_cancel]
    quotes = quotes.sort_values(["match_id", "pool_code", "ts", "seq_idx"], kind="stable")
    for raw_pool, pool in (("HAD", "had"), ("HHAD", "hhad")):
        data = quotes.loc[quotes.pool_code.eq(raw_pool), ["match_id", "h", "d", "a", "goal_line", "ts"]]
        for name, keep in (("open", "first"), ("cutoff", "last")):
            best = data.drop_duplicates("match_id", keep=keep).rename(
                columns={col: f"{name}_{pool}_{col}" for col in ("h", "d", "a", "ts")}
            ).rename(columns={"goal_line": "goal_line" if keep == "last" else "open_hhad_line"})
            if pool == "had":
                best = best.drop(columns="goal_line" if keep == "last" else "open_hhad_line")
            jc = jc.merge(best, on="match_id", how="left", validate="one_to_one")
    return jc


def _load():
    with closing(open_readonly_db(MAIN_DB)) as main, closing(open_readonly_db(LOTTERY_DB)) as lottery:
        fixtures = pd.read_sql_query(
            """SELECT fixture_id AS main_fixture_id, league_id, kickoff_utc, home_team AS main_home,
                      away_team AS main_away, home_goals AS main_home_goals, away_goals AS main_away_goals
               FROM fixtures WHERE status='finished'""", main)
        fixtures["domain_main"] = fixtures.league_id.map(DOMAIN)
        fixtures = fixtures.loc[fixtures.domain_main.notna()].copy()
        fixtures["kickoff_utc"] = utc(fixtures.kickoff_utc)
        fixtures["main_fixture_id"] = fixtures.main_fixture_id.astype("int64")
        bridge = pd.read_sql_query("SELECT source_type,source_key,main_fixture_id,match_method FROM lottery_fixture_bridge", lottery)
        # 官方 sectionsNo999 对应 90 分钟赛果，以兑奖 HAD 标志交叉核验。
        jc = pd.read_sql_query(
            """SELECT match_id,match_date,match_num_str,league_name,home_team,home_team_all,away_team,away_team_all,
                      home_goals,away_goals,is_cancel,betting_single_had,betting_single_hhad,win_flag,
                      (SELECT r.value->>'$.combination' FROM json_each(j.result_list_json) r
                       WHERE r.value->>'$.code'='HAD' LIMIT 1) AS official_had_result
               FROM jc_matches j""", lottery)
        jc["is_cancel"] = jc.is_cancel.fillna(0).astype(bool)
        jc["domain"] = jc.league_name.map(JC_LEAGUE_DOMAIN)
        jc["in_scope"] = jc.domain.notna()
        jc["source_key"] = jc.match_id.astype("int64").astype(str)
        jc["reported_day"] = pd.to_datetime(jc.match_date)
        jc = attach_bridge(jc, bridge, fixtures, "jc")
        days, jc["cutoff_utc"], jc["sale_stop_utc"] = week_clock(jc.kickoff_utc)
        reported_tag = jc.match_num_str.str.slice(1, 2).map(dict(zip("一二三四五六日", range(7))))
        jc["sale_weekday_mismatch"] = reported_tag.notna() & days.notna() & reported_tag.ne(days.dt.weekday)
        jc["early_excluded"] = jc.kickoff_utc.notna() & (
            jc.kickoff_utc.lt(jc.cutoff_utc + MIN_15) | jc.cutoff_utc.gt(jc.sale_stop_utc)
        )
        days = days.fillna(jc.reported_day.dt.tz_localize(BJT))
        jc["season"] = calendar_season(days)
        jc["decision_date"] = days.dt.strftime("%Y-%m-%d")
        difference = jc.home_goals - jc.away_goals
        expected = np.select([difference.gt(0), difference.lt(0)], ["H", "A"], default="D")
        official_outcome = jc.official_had_result.where(jc.official_had_result.isin(("H", "D", "A")), jc.win_flag)
        jc["official_score_conflict"] = official_outcome.isin(("H", "D", "A")) & official_outcome.ne(expected)
        # 同一主库比赛若公开页撤票后重售，只保留唯一可确认的结算菜单。
        # 已取消菜单不参与冲突计算，原始菜单行仍在覆盖审计中。
        valid_id = jc.main_fixture_id.where(~jc.is_cancel & ~jc.sale_weekday_mismatch)
        jc["bridge_duplicate"] = valid_id.notna() & valid_id.duplicated(keep=False)
        history = pd.read_sql_query(
            """SELECT match_id,pool_code,update_time_bjt,seq_idx,goal_line,h,d,a
               FROM jc_odds_history WHERE pool_code IN ('HAD','HHAD')""", lottery)
        history["match_id"] = history.match_id.astype("int64")
        jc = attach_jc_quotes(jc, history)

        zc = pd.read_sql_query(
            """SELECT z.draw_num,z.match_num,z.match_name AS league_name, z.start_time,i.sale_end_time,
                      z.home_team,z.home_team_all,z.away_team,z.away_team_all,z.home_goals,z.away_goals,
                      z.draw_num || ':' || z.match_num AS source_key
               FROM zc_issue_matches z JOIN zc_issues i ON i.draw_num=z.draw_num""", lottery)
        zc["reported_day"] = pd.to_datetime(zc.start_time, format="mixed", errors="coerce").dt.normalize()
        zc["domain"] = None
        zc["in_scope"] = True
        zc = attach_bridge(zc, bridge, fixtures, "zc")
        sale_end = pd.to_datetime(zc.sale_end_time, format="mixed", errors="coerce").dt.tz_localize(BJT).dt.tz_convert("UTC")
        eligible_limit = sale_end.where(sale_end.lt(zc.kickoff_utc - MIN_15), zc.kickoff_utc - MIN_15)
        eligible_limit = eligible_limit.where(sale_end.notna())
        local = eligible_limit.dt.tz_convert(BJT)
        days = (local - H19).dt.normalize()
        zc["cutoff_utc"] = (days + H19).dt.tz_convert("UTC")
        zc["season"] = calendar_season(days)
        zc["decision_date"] = days.dt.strftime("%Y-%m-%d")
        zc["sale_end_utc"] = sale_end
        chosen_jc = jc.loc[~jc.is_cancel & ~jc.early_excluded & ~jc.sale_weekday_mismatch & ~jc.bridge_duplicate]
        union = pd.concat([chosen_jc, zc], ignore_index=True)
        start = time.monotonic()
        external = pull_external(main, union)
        print(f"批量外盘快照 {len(external):,} 个场次/截点，用时 {time.monotonic()-start:.1f}s", flush=True)
        elo = pull_elo(main, union)

    keys = ["main_fixture_id", "cutoff_utc"]
    external = external.merge(elo, on=keys, how="left", validate="one_to_one")
    jc = jc.merge(external, on=keys, how="left", validate="many_to_one")
    zc = zc.merge(external, on=keys, how="left", validate="many_to_one")
    # 输出保留所有原始行，缺桥接的主库 ID 采用 nullable 64 位整型。
    for data in (jc, zc):
        data["main_fixture_id"] = data.main_fixture_id.astype("Int64")
        quote_ts = [c for c in data if c.endswith("_ts")]
        assert all((data[c].isna() | data[c].le(data.cutoff_utc)).all() for c in quote_ts)
        has_price = data[quote_ts].notna().any(axis=1)
        assert data.loc[has_price, "cutoff_utc"].le(data.loc[has_price, "kickoff_utc"] - MIN_15).all()
        assert data.loc[~data.domain.eq("M4"), "national_elo_diff"].isna().all()
        assert data.loc[data.domain.eq("M4"), "club_elo_diff"].isna().all()
    return jc, zc


def load_inputs(*, refresh=False):
    """复用同一批只读输入，让单窗和全量共用数据库快照。"""
    cache = HERE / "input"
    paths = [cache / f"{name}.parquet" for name in ("jc", "zc")]
    if not refresh and all(path.is_file() for path in paths):
        return tuple(pd.read_parquet(path) for path in paths)
    jc, zc = _load()
    cache.mkdir(exist_ok=True)
    for frame, path in zip((jc, zc), paths):
        temp = path.with_suffix(".tmp")
        try:
            frame.to_parquet(temp, index=False)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return jc, zc


def self_check():
    """覆盖 12:00 切日、19:00 字面等号、开球间隔/停售边界和首末有效历史点。"""
    dt = pd.Series(pd.to_datetime(["2024-01-05 11:14:59Z", "2024-01-05 11:15:00Z",
                                  "2024-01-06 03:59:59Z", "2024-01-06 04:00:00Z"], utc=True))
    day, cutoff, stop = week_clock(dt)
    assert day.dt.strftime("%Y-%m-%d").tolist() == ["2024-01-05"] * 3 + ["2024-01-06"]
    assert dt.ge(cutoff + MIN_15).tolist() == [False, True, True, False]
    assert stop.dt.tz_convert(BJT).dt.hour.tolist() == [22, 22, 22, 23]
    jc = pd.DataFrame({"match_id": [2**32 + 1], "cutoff_utc": cutoff.iloc[[1]].array,
                       "early_excluded": [False], "is_cancel": [False]})
    hist = pd.DataFrame({"match_id": [2**32 + 1] * 4, "pool_code": ["HAD"] * 4,
                         "update_time_bjt": ["2024-01-05 12:13:00", "2024-01-05 18:55:00",
                                             "2024-01-05 19:00:00", "2024-01-05 19:00:01"],
                         "seq_idx": [0, 1, 2, 3], "goal_line": [0.0] * 4,
                         "h": [2.5, 2.1, 2.0, 2.4], "d": [3.2, np.nan, 3.2, 3.2], "a": [2.9] * 4})
    result = attach_jc_quotes(jc, hist).iloc[0]
    assert result.open_had_h == 2.5 and result.cutoff_had_h == 2.0 and pd.isna(result.cutoff_hhad_h)


if __name__ == "__main__":
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        assert kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x4000)
    self_check()
    if "--test-only" not in sys.argv:
        jc, zc = load_inputs(refresh="--refresh" in sys.argv)
        for source, data in (("JC", jc), ("ZC", zc)):
            print(f"{source}: {len(data):,} 行；桥接 {data.main_fixture_id.notna().sum():,}；真 1X2 {data.ww_h.notna().sum():,}",
                  flush=True)
            print(data.groupby(["domain", "season"], dropna=False).agg(
                rows=("source_key", "size"), bridge=("main_fixture_id", "count"), ww=("ww_h", "count"),
                club_elo=("club_elo_diff", "count"), national_elo=("national_elo_diff", "count")).to_string(), flush=True)
