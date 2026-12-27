"""只画 Stage-4 轻量回执；不读模型/底表，不重算选单。示例：python -B 本脚本 --help。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, ft2font, pyplot as plt, ticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "receipts" / "stage4_champion_attrib"
CHARTS = HERE.parents[2] / "artifacts" / "m4_pred_arch" / "charts_stage4_attrib"
CLOCKS = {"Early": "早盘 19:00", "J1": "临场 J1 终盘代理", "T20": "临场严格 T−20"}
VIEWS = ["L6d", "L6c", "L3c", "L7d", "Lfh", "L1c"]
COLORS = {"V34_FULL": "#182949", "DUAL_eq": "#007e70", "B04_B": "#699e8a", "B04_C_xgb": "#ad722b",
          "S_blend50": "#9b4082", "L6d": "#407ab0", "L6c": "#ba5952", "L1c": "#6d5d9e"}
MK = {"goal": "进球", "corner": "角球", "card": "牌"}
FILENAMES = [
    "S4_01_coverage_unbeaten_curve", "S4_02_coverage_water_and_dd_curve", "S4_03_v34_six_views_corr_heatmap",
    "S4_04_v34_views_market_season_matrix", "S4_05_market_high_ev_reliability", "S4_06_v34_unique_winners_funnel",
    "S4_07_fixture_candidates_and_implicit_weights", "S4_08_pred_policy_2x2_matrix",
    "S4_09_v34_v4_gap_attribution", "S4_10_arch_capability_and_priority_matrix",
]


def chinese_font(font):
    """不允许退回不支持中文的字体产生十张方框图。--font 接受文件或已安装的字体名。"""
    choices = [font] if font else ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans CJK JP",
                                    "Source Han Sans CN", "PingFang SC", "WenQuanYi Zen Hei", "Arial Unicode MS"]
    for name in choices:
        try:
            path = (str(name) if Path(name).is_file() else
                    font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False))
            if not all(ft2font.FT2Font(path).get_char_index(ord(c)) for c in "时钟进球归因"):
                continue
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
        except (ValueError, RuntimeError, OSError):
            continue
    raise ValueError("未找到可显示中文的字体；用 --font 指定中文 .ttf/.ttc/.otf 文件")


def notice(ax, msg="本切片无可比观测"):
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(.5, .5, msg, ha="center", va="center", transform=ax.transAxes, color="#586674", fontsize=10)


def sheet(rows, cols, title, subtitle, *, size=None):
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=size or (13, 3.5 * rows + 1.7))
    fig.subplots_adjust(top=1 - .95 / fig.get_figheight(), bottom=.64 / fig.get_figheight(),
                        hspace=.62, wspace=.37, left=.092, right=.97)
    fig.text(.055, 1 - .18 / fig.get_figheight(), title, va="top", fontsize=18, weight="bold", color="#172f45")
    fig.text(.055, 1 - .58 / fig.get_figheight(), subtitle, va="top", fontsize=9.2, color="#52677a")
    return fig, axes


def heat(ax, df, title, *, vmin=None, vmax=None, fmt=".2f", cmap="RdBu_r", labels=None, angle=0):
    ax.set_title(title)
    arr = df.to_numpy(dtype=float)
    if not arr.size or not np.isfinite(arr).any():
        notice(ax)
        return
    vmax = max(.001, np.nanmax(np.abs(arr))) if vmax is None else vmax
    vmin = -vmax if vmin is None else vmin
    ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(df.columns)), df.columns, rotation=angle, ha="right" if angle else "center")
    ax.set_yticks(range(len(df.index)), df.index)
    ax.tick_params(axis="both", length=0, labelsize=8)
    for (i, j), value in np.ndenumerate(arr):
        label = ("—" if not np.isfinite(value) else format(value, fmt)) if labels is None else labels[i][j]
        frac = (value-vmin)/(vmax-vmin)
        dark = (frac < .17 or frac > .83) if cmap == "RdBu_r" else frac > .67
        ax.text(j, i, label, ha="center", va="center", fontsize=8, color="white" if dark else "#263a46")


def coverage(df, risk=False):
    rows = ("water_per_pick", "maxdd_w") if risk else ("before", "after")
    fig, axes = sheet(2, 3, "覆盖率提高时，单手实水与最大回撤如何变化？" if risk else "放宽高分区后，还能留下多少不败机会？",
        "来源：R1 冻结 OOF｜样本：各模型同钟高分合约；横轴为 Top 覆盖百分比（对数刻度）｜不混合 J1 与 T−20。"
        + (" 同场去重后；回撤从零本金起算。" if risk else " 上排按行，下排每场保留一手；不败含走盘。"))
    for row, key in enumerate(rows):
        for col, (clock, title) in enumerate(CLOCKS.items()):
            ax = axes[row, col]
            g = df.loc[(df.clock == clock) & (df.dedup == ("after" if risk else key))]
            metric = key if risk else "unbeaten"
            for model, sub in g.groupby("model", sort=False):
                sub = sub.sort_values("coverage_pct")
                ax.plot(sub.coverage_pct, sub[metric], marker=".", label=model, color=COLORS.get(model), lw=1.6)
            ax.set_title(title + " · " + (("单手实水" if row == 0 else "最大回撤") if risk else ("去重前" if row == 0 else "去重后")))
            if g.empty:
                notice(ax); continue
            arr = sorted(g.coverage_pct.dropna().unique())
            ax.set_xscale("log"); ax.set_xticks(arr, [f"{x:g}" for x in arr]); ax.set_xlabel("覆盖率（%）")
            ax.set_ylabel(("实水 / 手" if row == 0 else "实水回撤") if risk else "不败率")
            if not risk:
                ax.yaxis.set_major_formatter(ticker.PercentFormatter(1))
            ax.grid(alpha=.2)
    handles = {}
    for ax in axes.flat:
        h, l = ax.get_legend_handles_labels(); handles.update(dict(zip(l, h)))
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(8,len(handles)), frameon=False, fontsize=8)
    return fig


def corrs(df):
    fig, axes = sheet(2, 3, "六种视角，是重复信号还是互补错误？",
        "来源：R2 两套同钟共同池｜样本：六视角合约对齐行｜预测用 Spearman、标准化残差用 Pearson；Top 5% 输单用集合 Jaccard，空集不作零。")
    for r, clock in enumerate(("Early", "J1")):
        for k, (token, caption) in enumerate((("spearman", "预测相关"), ("resid", "标准化残差相关"), ("jaccard", "高分错误重叠"))):
            sub = df[(df.clock == clock) & df.metric.str.contains(token, case=False, regex=False)]
            a = sub.pivot(index="view_a", columns="view_b", values="value").reindex(index=VIEWS, columns=VIEWS)
            heat(axes[r,k], a, CLOCKS[clock]+" · "+caption, vmin=0 if k == 2 else -1, vmax=1,
                 cmap="Blues" if k == 2 else "RdBu_r")
    return fig


def view_matrix(df):
    fig, axes = sheet(2, 2, "哪些视角的全池排序转化成了高分区收益？",
        "来源：R2｜样本：两套同钟共同池，列为市场或赛季的边际切片，不是二者交叉｜左：全池 Rank IC；右：等量 Top-K 入选后实水 / 手。")
    df = df[df.category.astype(str).isin([*MK,"2023-24","2024-25","2025-26"])].copy()
    df["per_pick"] = df.water / df.selected_n.where(df.selected_n > 0)
    cols = [*MK,"2023-24","2024-25","2025-26"]
    for r, clock in enumerate(("Early", "J1")):
        sub = df[df.clock == clock]
        order = list(dict.fromkeys([*VIEWS, *sub.model.unique()]))
        for i, m in enumerate(("ic", "per_pick")):
            a = sub.pivot(index="model", columns="category", values=m).reindex(index=order, columns=cols).rename(columns=MK)
            limit = df[m].abs().max()
            heat(axes[r,i], a, CLOCKS[clock]+" · "+("Rank IC" if i==0 else "单手实水"), vmax=max(.001,limit))
    return fig


def reliability(df):
    fig, axes = sheet(1, 3, "高预测 EV 是否兑现为同等的实际 Unit？",
        "来源：R3 DUAL_eq 可靠性回执｜样本：每个市场与来源层内的分桶合约｜点为桶均值、点面积随 n 增长；空心圈为最高十分位，点虚线为理想校准。")
    for i, (clk, title) in enumerate(CLOCKS.items()):
        ax = axes[0,i]; g = df[df.clock == clk]
        groups = ["mcat", "is_star"] if "is_star" in g else ["mcat"]
        for key, sub in g.groupby(groups, sort=False):
            market, *star = key if isinstance(key,tuple) else (key,)
            if market not in MK:
                continue
            sub = sub.sort_values("mean_ev")
            derived = bool(star) and str(star[0]).lower() in {"1","true","1.0","derived","star"}
            desc = (("派生" if derived else "原生") if star else "全来源")
            c = {"goal":"#087c72","corner":"#b76532","card":"#405d9a"}[market]
            ax.plot(sub.mean_ev,sub.avg_unit,ls="--" if derived else "-",color=c,label=MK[market]+desc)
            ax.scatter(sub.mean_ev,sub.avg_unit,s=8 + 32*np.sqrt(sub.n/max(sub.n.max(),1)) if len(sub) else 8,
                       color=c,alpha=.8,marker="s" if derived else "o")
            if len(sub):
                tail = sub[sub["bin"].eq(sub["bin"].max())]
                ax.scatter(tail.mean_ev, tail.avg_unit, s=105, facecolors="none", edgecolors=c, linewidths=1.3)
        ax.set_title(title)
        if not ax.has_data():
            notice(ax); continue
        lim = ax.get_xlim(); ax.plot(lim,lim,":",color="gray")
        ax.set_xlabel("预测均值 EV_unit"); ax.set_ylabel("实际均值 Unit"); ax.grid(alpha=.18)
        ax.legend(fontsize=7,frameon=False,ncol=2)
    return fig


def winners(c, membership, rejection):
    fig, axes = sheet(2, 2, "只被 V3.4 选中的盈利机会，哪些视角曾给出高分？",
        "来源：R2 C 类视角与 H04 拦截回执（若提供）｜左：C 盈利单，柱=均值 z、标注=进入视角前 5% 比例｜右：历史 H04 全部 C 首个拒因，非同一盈利子集，不等于因果损失。")
    for r,(clock,tag) in enumerate((("Early","early_P19_g0.70"),("J1","live_j1_P19_g0.60"))):
        ax=axes[r,0]; sub=c[c.clock==clock].set_index("view").reindex(VIEWS)
        vals=sub.mean_z
        ax.set_title(CLOCKS[clock]+" · 盈利子集视角贡献")
        if not vals.notna().any():
            notice(ax)
        else:
            ax.barh(VIEWS,vals,color="#317f85"); ax.axvline(0,lw=.8,color="black"); ax.invert_yaxis()
            ax.set_xlabel(f"平均标准分（盈利机会 n={sub.n.max():g}）")
            for j,(_,v) in enumerate(sub.iterrows()):
                if pd.notna(v.top5_rate) and pd.notna(v.mean_z):
                    ax.annotate(f"{v.top5_rate:.0%}",(v.mean_z,j),xytext=(3,1),textcoords="offset points",fontsize=8)
            ax.margins(x=.2)
        right=axes[r,1]; right.set_title(CLOCKS[clock]+" · V4 筛选去向")
        gates = rejection.get(tag,{}).get("gates",{})
        if gates:
            labels={"1_absent_or_illegal_in_v4_pool":"缺池 / 非法","2_blocked_by_water_gate":"水门",
                    "3a_blocked_by_ev_le_0.02":"最低 EV","3b_blocked_by_q25_threshold":"历史分位数",
                    "4a_blocked_by_earlier_wave_cap_exhausted":"前波容量耗尽","4b_blocked_by_same_wave_rank_cap":"同波排序",
                    "4_blocked_by_daily_cap_rank":"日容量 / 排序"}
            keys=sorted(gates); bars=right.barh([labels.get(k,k) for k in keys],[gates[k]["n"] for k in keys],color="#ab713b")
            right.bar_label(bars,fontsize=8); right.invert_yaxis(); right.set_xlabel("全部独有场数（含输单）；首个拦截关口"); right.margins(x=.12)
        else:
            rows=membership[membership.clock==clock]
            if rows.mcat.astype(str).str.lower().eq("all").any():
                rows=rows[rows.mcat.astype(str).str.lower().eq("all")]
            counts=rows.groupby("group").n.sum()
            if counts.empty:
                notice(right,"无成员集 / 拦截回执")
            else:
                labels={"both":"共同选","v34_only":"仅 V3.4 选","v4_only":"仅 V4 选","neither":"均未选"}
                bars=right.barh([labels.get(x,x) for x in counts.index],counts,color="#8b9eac")
                right.bar_label(bars,fontsize=8)
                right.set_xlabel("同钟逐合约计数；缺逐关回执，拒因未识别"); right.margins(x=.14)
    return fig


def fixture(fix, markets):
    fig,axes=sheet(1,2,"按合约行等权，不等于按比赛等权",
        "来源：R4 Dev 训练表｜时钟：Early 与严格 T−20 分开｜左：一场有多少行；右：合约行份额与均匀合法五态基线损失份额（不是梯度份额）。")
    qs=["min","p10","p25","p50","p75","p90","max"]
    left,right=axes[0]
    for clock, sub in fix.groupby("clock"):
        y=sub.set_index("metric").value.reindex(qs)
        if y.notna().any():
            left.plot(qs,y,marker="o",label=CLOCKS.get(clock,clock))
    left.set_title("比赛层 · 候选行数分位"); left.set_ylabel("合约行 / 场")
    if left.has_data():
        left.legend(frameon=False); left.grid(alpha=.18)
    else:
        notice(left)
    sub=markets[markets.dimension.isin(["mcat","is_star"])]
    for j,(clock,g) in enumerate(sub.groupby("clock")):
        tags=[MK.get(str(v),str(v)) if dim=="mcat" else
              ("派生" if str(v).lower() in {"1","true","1.0","derived","star"} else "原生")
              for dim,v in zip(g.dimension,g.category)]
        x=np.arange(len(tags))+.34*j
        bars=right.bar(x,g.row_share,width=.30,alpha=.72,label=CLOCKS.get(clock,clock)+" 行占比")
        right.scatter(x,g.loss_share,marker="D",s=32,color=bars[0].get_facecolor(),edgecolor="black",
                      linewidths=.6,label=CLOCKS.get(clock,clock)+" 损失占比")
        right.set_xticks(np.arange(len(tags))+.17,tags)
    right.set_title("训练合同 · 各分母独立（市场 / 来源）"); right.yaxis.set_major_formatter(ticker.PercentFormatter(1))
    if right.has_data():
        right.legend(frameon=False,fontsize=8)
    else:
        notice(right)
    return fig


def factor_rows(df,clock):
    if df.empty:
        return {}
    track = {"Early":"EARLY_1900_COMMON_POOL","J1":"LIVE_J1_COMMON_CLOCK"}[clock]
    sub = df[df.track.eq(track) & df.cell.isin(list("ABCD"))]
    if sub.cell.duplicated().any():
        raise ValueError(f"H02 同一时钟/单元不唯一：{track}")
    return {r.cell:r for r in sub.itertuples()}


def factorial(df):
    fig, axes=sheet(1,3,"保持报价时钟一致，交叉更换预测与策略",
        "来源：R3 转存 H02｜样本：共同池自然选单，格内为总实水 w / 手数 n；V4 分数进入 V3.4 资格层时做因果频率适配，不是原阈值直套。")
    all_water=pd.to_numeric(df.water_total,errors="coerce") if not df.empty else pd.Series(dtype=float)
    vmax=max([.001,*all_water[np.isfinite(all_water)].abs()])
    for i,(clk,title) in enumerate(CLOCKS.items()):
        ax=axes[0,i]; ax.set_title(title)
        if clk=="T20":
            notice(ax,"BLOCKED\nV3.4 缺严格 T−20 历史权重\n不得用 J1 或跨钟结果填格"); continue
        rows=factor_rows(df,clk)
        if not rows:
            notice(ax,"待补：未提供同钟 2×2 回执"); continue
        arr=np.full((2,2),np.nan); labels=[["缺证"]*2 for _ in range(2)]
        for k,row in rows.items():
            r,c=divmod("ABCD".index(k),2); arr[r,c]=row.water_total; labels[r][c]=f"{row.water_total:+.2f} w\nn={row.n:g}"
        heat(ax,pd.DataFrame(arr,index=["V3.4 预测","V4 预测"],columns=["V3.4 策略","V4 策略"]),
             title,vmin=-vmax,vmax=vmax,labels=labels)
    return fig


def attribution(df):
    fig,axes=sheet(1,3,"哪些差异可以量化，哪些不能归给单一机制？",
        "来源：H02 同钟 2×2｜样本：四格自然选单、总实水 w｜A=旧×旧、B=旧×新、C=新×旧、D=新×新；为既有 Dev 条件对照，不是独立因果贡献。")
    for i,clk in enumerate(("Early","J1")):
        ax=axes[0,i]; ax.set_title(CLOCKS[clk]+" · 条件对照")
        rows=factor_rows(df,clk)
        if set(rows)!=set("ABCD"):
            notice(ax,"待补：同钟四格不全，不作差"); continue
        a,b,c,d=[float(rows[k].water_total) for k in "ABCD"]
        vals=[c-a,b-a,d-c-b+a,d-a]
        bars=ax.barh(["换预测｜旧策略","换策略｜旧预测","二者交互","对角总差"],vals,color=["#2e7c86","#547caa","#ab713b","#788591"])
        ax.bar_label(bars,fmt="%+.1f",padding=2,fontsize=8); ax.axvline(0,color="gray",lw=.8); ax.margins(x=.3)
        ax.invert_yaxis(); ax.set_xlabel("实水差额 w；交互 = D−C−B+A")
    ax=axes[0,2]; ax.set_title("未识别 ≠ 零"); notice(ax,"严格 T−20 的 V3.4 同钟反事实：缺权重\n\n特征、家族、融合各自净贡献：未独立隔离\n\n不把资产缺口或相关性画成加法瀑布")
    return fig


def priority(cov,views,reli,fix,mirror):
    fig,axes=sheet(1,1,"下一步先检查什么，而不是先训练什么？",
                "来源：R1–R5 回执｜样本：每行单列时钟与统计对象；描述差别不代表显著优效｜本阶段 0 fits，剩余 17 fits 冻结。",size=(13,5.5))
    def one(df, filters, col):
        for field,val in filters.items():
            df=df[df[field].eq(val)]
        if len(df)!=1 or not np.isfinite(df.iloc[0][col]):
            return "待核"
        return f"{df.iloc[0][col]:.3f}"
    lines=[
      ["R1 · 高分辨识","T−20 / DUAL_eq / 去重后 Top 5% 不败率",one(cov,dict(clock="T20",model="DUAL_eq",dedup="after",coverage_pct=5),"unbeaten"),"先锁共同分母，再比较尾部质量"],
      ["R2 · 互补性","J1 / L6d / 牌盘 Rank IC",one(views,dict(clock="J1",model="L6d",category="card"),"ic"),"按市场、赛季检查反号与失效"],
      ["R3 · 跨市场标尺","T−20 / EV 分桶最大绝对均值偏差","待核","复核样本量、分桶支持与尾端偏差"],
      ["R4 · 行权重","T−20 / 候选数最高一成比赛的行份额",one(fix,dict(clock="T20",metric="top10_share"),"value"),"先诊断隐含比赛权重，不重赋权"],
      ["R5 · 对偶投影","T−20 / DUAL_eq 镜像前→后 LL"," → ".join(one(mirror,dict(clock="T20",model="DUAL_eq",variant=v),"ll") for v in ("original","mirror")),"先看合法性、配对区间及业务指标"],
    ]
    r=reli[reli.clock.eq("T20")]
    if not r.empty:
        gap=(r.avg_unit-r.mean_ev).abs().max()
        if np.isfinite(gap):
            lines[2][2]=f"{gap:.3f}"
    ax=axes[0,0]; ax.axis("off")
    t=ax.table(cellText=lines,colLabels=["证据域","观测口径","回执读数","下一步（不代表晋级）"],
               colWidths=[.135,.34,.14,.385],cellLoc="left",colLoc="left",bbox=[0,.08,1,.88])
    t.auto_set_font_size(False); t.set_fontsize(10)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor("white"); cell.set_facecolor("#254859" if r==0 else ("#edf3f3" if r%2 else "#f8fafb"))
        if r==0:
            cell.get_text().set_color("white")
    return fig


def plot_all(out_dir=OUT,chart_dir=CHARTS,font=None):
    src,dst=Path(out_dir),Path(chart_dir)
    summary=json.loads((src/"s4_summary.json").read_text(encoding="utf-8-sig"))
    requested=("r1_coverage","r1_membership","r2_corr","r2_views","r2_c","r3_reliability","r4_fixture","r4_market","r5_mirror")
    data={name:pd.read_csv(src/(name+".csv"),encoding="utf-8-sig") for name in requested}
    blocked=" ".join(map(str,summary.get("blocked",[])))
    fp=src/"r3_factorial.csv"; fact=pd.read_csv(fp,encoding="utf-8-sig") if "H02 2×2 local receipt absent" not in blocked and fp.exists() and fp.stat().st_size>5 else pd.DataFrame()
    jp=src/"r2_rejection.json"; gates=json.loads(jp.read_text(encoding="utf-8-sig")) if "H04 C rejection-stage receipt absent" not in blocked and jp.exists() else {}
    cov,corr,view,rel,fx=(data[k] for k in ("r1_coverage","r2_corr","r2_views","r3_reliability","r4_fixture"))
    if "model" in rel:
        rel=rel[rel.model.eq("DUAL_eq")]
    if "dimension" in rel:
        rel=rel[rel.dimension.eq("mcat+is_star")]
    if "is_star" in rel:
        rel=rel[rel.is_star.notna()].copy()
    builders=(lambda:coverage(cov),lambda:coverage(cov,True),lambda:corrs(corr),lambda:view_matrix(view),
              lambda:reliability(rel),lambda:winners(data["r2_c"],data["r1_membership"],gates),
              lambda:fixture(fx,data["r4_market"]),lambda:factorial(fact),lambda:attribution(fact),
              lambda:priority(cov,view,rel,fx,data["r5_mirror"]))
    dst.mkdir(parents=True,exist_ok=True); paths=[]
    with plt.rc_context({"font.family":chinese_font(font),"axes.unicode_minus":False,"font.size":9,
                         "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"}):
        for index,(stem,builder) in enumerate(zip(FILENAMES,builders),1):
            fig=builder()
            try:
                path=dst/(stem+".png")
                fig.savefig(path,dpi=300,metadata={"Description":f"Stage-4 / {summary.get('status','未注明')} / {stem}"})
                paths.append(path)
                print(f"[{index}/10] {path.name}",flush=True)
            finally:
                plt.close(fig)
    return paths


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir",type=Path,default=OUT,help="Stage-4 分析引擎的 JSON/CSV 输出目录")
    p.add_argument("--chart-dir",type=Path,default=CHARTS)
    p.add_argument("--font",help="中文字体路径或已安装的字体名")
    opts=p.parse_args()
    plot_all(opts.out_dir,opts.chart_dir,opts.font)
