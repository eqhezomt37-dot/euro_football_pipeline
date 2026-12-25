"""纯合成盘口、时钟与双边原报价；不读取任何业务资产。"""
import json
import numpy as np
import pandas as pd
import pytest

from products.settlement import SCORE_UNIT, settle
from scripts import eval_m3_batch4 as e
from scripts import kaggle_m3_batch4_runner as r


@pytest.fixture(scope="module")
def data():
    rows=[]
    for m in range(24):
        for j,market in enumerate(sorted(r.base.ALL20)):
            k=("hcap" if "asian" in market else "team_total" if market.startswith(("home_","away_")) else "total")
            star = k=="team_total" or market=="corner_asian_half"
            ln = (0. if k=="hcap" else 2.) + (m%4)*.25
            a,b = .82+(m%4)*.02, .95-(m%3)*.02
            fact = (m+j)%5 if k!="hcap" else (m+j)%5-2
            for first in (True,False):
                side = ("home" if first else "away") if k=="hcap" else ("over" if first else "under")
                line = -ln if not first and k=="hcap" else ln
                val = -fact if not first and k=="hcap" else fact
                u = SCORE_UNIT[settle(val,-line if k=="hcap" else line,"under" if side=="under" else "over")]
                kick = pd.Timestamp("2023-08-15T17:00Z" if m>=16 else "2023-01-15T17:00Z")
                rows.append(dict(match_id=np.int64(2**32+m),market_key=market,market=market,side=side,side_tag=side,
                    line=line,kind=k,is_star=int(star),hk_odds=a if first else b,opp_hk_odds=b if first else a,
                    is_half=int("half" in market or "h1" in market),unit=u,y_unb=int(u>=0),opening_covered=True,
                    kickoff_utc=kick,label_available_at=kick+pd.Timedelta(hours=3),_decision=kick-pd.Timedelta(minutes=20),
                    season="2023-24" if m>=16 else "2022-23",pool_tag="Derived_Star" if star else "Real_Asian",
                    price_origin="model_derived" if star else "observed",quote_bookmaker="frozen",quote_timing="same",
                    mcat="card" if "card" in market else "corner" if "corner" in market else "goal",league="A",season_round=m+1))
    f=pd.DataFrame(rows)
    cols=r.base.load_config()["tracks"]["big5_early"]["full_features"]
    for j,c in enumerate(cols):
        f[c]=np.sin(np.arange(len(f))*.025+j)
    return f


def cfg():
    cfg = r.base.load_config()
    for v in cfg["models"].values():
        if "n_estimators" in v:
            v["n_estimators"]=2
    cfg["models"]["lightgbm"]["min_child_samples"]=2
    cfg["models"]["xgboost"]["min_child_weight"]=1
    cfg["windowing"]["min_train_rows"]=10
    return cfg


def test_geometry_oriented_quarters_and_eighths():
    f=pd.DataFrame(dict(kind=["total"]*6+["hcap"]*2,side=["over","under","over","under","over","over","home","away"],
                        line=[2.25,2.25,2.75,2.5,0.,1.125,-.25,.25],is_star=[0,0,0,0,0,1,0,0]))
    assert r.geometry(f)[2].tolist()==[19,25,25,17,20,17,19,25]
    with pytest.raises(ValueError):
        r.geometry(f.assign(is_star=0))


@pytest.mark.parametrize("exp",r.GROUPS["b02_legal5"])
def test_legal_heads_real_fits(exp,data):
    c=cfg(); cols=c["tracks"]["big5_early"]["full_features"]
    train,valid=data.iloc[:640],data.iloc[640:]
    model,n=r.fit_seed(train,exp,cols,c,7,"xgboost" if exp.endswith("xgb") else "lightgbm","cpu")
    p=model(valid); mask=r.geometry(valid)[2][:,None] & (1<<np.arange(5))
    assert n>0 and (p[mask==0]==0).all() and (p>=0).all()
    np.testing.assert_allclose(p.sum(1),1,atol=1e-14,rtol=0)


def test_continuous_prior_signed_side_and_missing_source(data):
    f=r.contract_quotes(data)
    out=r.market_features(f)
    assert np.isfinite(out.to_numpy()).all()
    ps=out[r.MP].to_numpy()
    assert not ps[(r.geometry(f)[2][:,None] & (1<<np.arange(5)))==0].any()
    np.testing.assert_allclose(ps[::2],ps[1::2,::-1],rtol=0,atol=1e-8)
    paid=ps@r.UNITS.clip(0); lost=ps@(-r.UNITS).clip(0)
    np.testing.assert_allclose(paid/(paid+lost),(1+f.opp_hk_odds)/(2+f.hk_odds+f.opp_hk_odds),atol=1e-8)
    assert (out.switch_distance.between(0,.125)).all()
    raw=f.loc[f.is_star.eq(1)].head(2).copy()
    raw["eff_line"]=raw.line+.02
    enrich=r.enrich(raw,"B03_E_replace_skew")
    np.testing.assert_allclose(enrich.mkt_water_skew,.02)
    with pytest.raises(ValueError,match="missing same-key opposite"):
        r.with_opposites(data.iloc[:1].drop(columns=["opp_hk_odds"]))
    with pytest.raises(ValueError,match="disagrees"):
        r.with_opposites(data.head(2).assign(opp_hk_odds=3.))
    with pytest.raises(ValueError,match="missing identified"):
        r.contract_quotes(data.loc[data.kind.eq("hcap")])


@pytest.mark.parametrize("model",["lightgbm","xgboost"])
@pytest.mark.parametrize("exp",r.GROUPS["b04_prior"])
def test_prior_added_exactly_once(model,exp,data):
    # 零学习率使残差严格为零；此时推理必须等于市场先验。
    c=cfg(); c["models"][model]["learning_rate"]=1.e-12
    cols=c["tracks"]["big5_early"]["full_features"]
    f=r.contract_quotes(data)
    tr,va=f.iloc[:640], f.iloc[640:]
    pred,n=r.fit_seed(tr,exp,cols,c,42,model,"cpu")
    enriched=r.enrich(va,exp); p=pred(enriched)
    if exp.startswith("B04_C"):
        tr_y = np.searchsorted(r.UNITS, tr.unit)
        expected = r.causal_hist_freq_prior_fn(tr_y, r.geometry(tr)[2])(enriched)
    else:
        expected=enriched[r.MP].to_numpy()
        expected=expected if exp.startswith("B04_B") else expected[:,2:].sum(1)
    assert n==1
    np.testing.assert_allclose(p,expected,atol=1e-6,rtol=0)


@pytest.mark.parametrize("exp",["C08_odds_noise_aug","C08_feat_dropout_aug"])
def test_augmentation_conserves_fixture_weight_and_never_mutates(data,exp):
    f=r.contract_quotes(data)
    tr,va=f.iloc[:80],f.iloc[80:120]
    train_copy,valid_copy=tr.copy(),va.copy()
    cols=cfg()["tracks"]["big5_early"]["full_features"]
    aug,w=r.augment(tr,cols,exp,42)
    np.testing.assert_allclose(aug.assign(w=w).groupby("match_id").w.sum(),tr.groupby("match_id").size())
    pd.testing.assert_frame_equal(tr,train_copy); pd.testing.assert_frame_equal(va,valid_copy)
    assert not aug.iloc[len(tr):][cols].reset_index(drop=True).equals(tr[cols].reset_index(drop=True))


def test_signed_cli_fold_grid_no_repeat_fit_and_tamper(tmp_path,data,monkeypatch):
    c=cfg(); lane="big5_early"; exp="B02_C_grid_split_lgbm"
    # 只跑首窗；测试缩小合成池规模，不缩减 52 种扰动。
    subset=data.loc[(data.season=="2022-23")|data.match_id.eq(2**32+16)]
    path=tmp_path/c["tracks"][lane]["data_file"]
    subset.to_parquet(path,index=False); c["tracks"][lane]["data_sha256"]=r.base.file_sha(path)
    out=tmp_path/"out"
    orig=r.fit_seed; calls=[]
    def counted(*a,**kw):
        calls.append(1)
        return orig(*a,**kw)
    monkeypatch.setattr(r,"fit_seed",counted)
    kwargs=dict(track=lane,exps=[exp],seeds=[42],smoke=True,eval_perturb=True)
    key=f"{lane}_{exp}"
    rec=r.run(tmp_path,out,c,**kwargs)[key]
    assert rec["status"]=="DONE",rec
    assert len(calls)==1
    pred=pd.read_parquet(out/rec["oof_file"])
    assert pred.match_id.dtype==np.dtype("int64") and pred.match_id.min()>2**31
    artifact=out/f"{key}_perturb.json"
    assert artifact.read_bytes().startswith(b"\xef\xbb\xbf") and r.base.file_sha(artifact)==rec["perturb_sha256"]
    report=json.loads(artifact.read_text("utf-8-sig")); rows=report["rows"]
    assert len(rows)==52 and {(i["mode"],i["delta"]) for i in rows}=={(m,d) for m in r.MODES for d in r.DELTAS}
    assert all({"prob_mad","prob_p95","prob_p99","ev_unit_drift","spearman","top25_overlap","candidate_jaccard",
                "selection_flip_rate","selection_retention","pure_unit_delta","water_net_delta"}<=row.keys() for row in rows)
    assert all(z["prob_mad"]==0 and z["water_net_delta"]==0 and z["top25_overlap"]==1 for z in rows if z["delta"]==0)
    assert r.run(tmp_path,out,c,resume=True,**kwargs)[key]["status"]=="SKIPPED_REUSE" and len(calls)==1
    artifact.write_text("{}")
    assert r.run(tmp_path,out,c,resume=True,**kwargs)[key]["status"]=="FAILED"


def test_15_experiments_one_signed_window_and_missing_quote_block(tmp_path,data):
    c=cfg(); lane="big5_early"; path=tmp_path/c["tracks"][lane]["data_file"]
    data.to_parquet(path,index=False); c["tracks"][lane]["data_sha256"]=r.base.file_sha(path)
    results=r.run(tmp_path,tmp_path/"all",c,track=lane,seeds=[42],smoke=True)
    assert len(results)==sum(map(len,r.GROUPS.values()))==17
    assert all(v["status"]=="DONE" for v in results.values()),results
    # 单边且无同源快照，不能猜反侧，但不依赖双边水位的轨继续正常。
    data.drop(columns=["opp_hk_odds","quote_bookmaker","quote_timing"]).to_parquet(path,index=False)
    c["tracks"][lane]["data_sha256"]=r.base.file_sha(path)
    results=r.run(tmp_path,tmp_path/"partial",c,track=lane,seeds=[42],smoke=True,
                  exps=["B03_F_combo_lgbm","B02_C_grid_split_lgbm","C08_reg_strong","C08_feat_dropout_aug"])
    assert results[f"{lane}_B03_F_combo_lgbm"]["status"]=="BLOCKED"
    assert sum(v["status"]=="DONE" for v in results.values())==3


def test_pair_perturb_is_coherent_and_updates_source_features(data):
    f=r.contract_quotes(data)
    for mode in r.MODES:
        p=r.shock(f.head(80),mode,.03,42)
        np.testing.assert_array_equal(p.hk_odds[::2].to_numpy(),p.opp_hk_odds[1::2].to_numpy())
        np.testing.assert_array_equal(p[["line","match_id","unit"]],f.iloc[:80][["line","match_id","unit"]])
        assert not p.water_edge_eff.equals(f.iloc[:80].water_edge_eff)
    rate=r.perturb_metrics(f.head(80),f.head(80),np.full(80,.5),np.full(80,.5))
    assert rate["ev_unit_drift"] is None and rate["spearman"] is None


def test_external_quote_sidecar_exact_keys_clock_and_content_hash(tmp_path,data):
    c=cfg(); lane="big5_early"; lc=c["tracks"][lane]
    raw=data.drop(columns=["opp_hk_odds","quote_bookmaker","quote_timing"])
    path=tmp_path/lc["data_file"]; raw.to_parquet(path,index=False)
    sha=lc["data_sha256"]=r.base.file_sha(path)
    f=r.base.prepare(raw,lane,c)
    q=f[r.base.KEY+["hk_odds","price_origin"]].copy()
    q["decision_at"]=q["quote_at_utc"]=f._decision
    q["quote_bookmaker"]="fixture-source"; q["snapshot_id"]="source-record"
    opposite=data.set_index(r.base.KEY,verify_integrity=True).opp_hk_odds
    q["opp_hk_odds"]=opposite.reindex(pd.MultiIndex.from_frame(q[r.base.KEY])).to_numpy()
    qp=tmp_path/f"{lane}_quotes.parquet"; mp=tmp_path/"quotes_manifest.json"
    def sign(frame):
        frame.to_parquet(qp,index=False)
        r.batch.save_json(mp,{"tracks":{lane:{"data_sha256":sha,"clock":lc["clock"],"quotes_sha256":r.base.file_sha(qp)}}})
        return r.base.file_sha(mp)
    kw=dict(track=lane,exps=["B04_B_5state_init_score"],seeds=[42],smoke=True,quote_dir=tmp_path)
    digest=sign(q.iloc[::-1])
    with pytest.raises(ValueError,match="manifest SHA"):
        r.run(tmp_path,tmp_path/"invalid",c,quote_manifest_sha256="0"*64,**kw)
    rec=next(iter(r.run(tmp_path,tmp_path/"ok",c,quote_manifest_sha256=digest,**kw).values()))
    assert rec["status"]=="DONE" and rec["identity"]["quote_sidecar"]["manifest_sha256"]==digest
    for changed,reason in ((q.iloc[:-1],"exact same key"),(q.assign(hk_odds=9.),"frozen selected price"),
                           (q.assign(quote_at_utc=q.decision_at+pd.Timedelta("1s")),"after authorized clock")):
        sign(changed)
        with pytest.raises(ValueError,match=reason):
            r.attach_quotes(f,qp,r.base.file_sha(qp),lc["clock"])


def test_clean_runner_eval_single_window_and_tamper(tmp_path, data, monkeypatch):
    c = cfg()
    lane, other = "big5_early", "big5_live"
    lc = c["tracks"][lane]
    clean_path = tmp_path / "big5_early_dev_clean.parquet"
    data.to_parquet(clean_path, index=False)
    clean_bytes = clean_path.read_bytes()
    clean_sha = r.base.file_sha(clean_path)
    frozen_sha = lc["data_sha256"]
    prefix = "output/v4/kaggle_research_pack/"
    own_key, other_key = (prefix + c["tracks"][key]["data_file"] for key in (lane, other))
    mp = tmp_path / "manifest.json"
    manifest = {
        "original_sha256": {own_key: frozen_sha, other_key: c["tracks"][other]["data_sha256"]},
        "tracks": {lane: {"file": clean_path.name, "sha256": clean_sha}},
    }
    r.batch.save_json(mp, manifest)
    out = tmp_path / "runner"
    kwargs = dict(track=lane, exps=["B02_C_grid_split_lgbm"], seeds=[42], smoke=True, clean_manifest=mp)
    rec = next(iter(r.run(tmp_path, out, c, **kwargs).values()))
    assert rec["status"] == "DONE", rec
    identity = rec["identity"]["clean_manifest"]
    assert identity == dict(lane=lane, original_sha256=frozen_sha, clean_sha256=clean_sha,
                            clean_file=clean_path.name, manifest_sha256=r.base.file_sha(mp))
    path = out / rec["oof_file"]

    # 合成测试只替换冻结配置入口，runner、CLI 和逐字节验真走真实路径。
    monkeypatch.setattr(e.ev.frozen, "load_config", lambda path: c)
    report = e.main(["--oof-dir", str(out), "--out-dir", str(tmp_path / "eval"), "--clean-manifest", str(mp)])
    assert report["tracks"][lane]["cells"][rec["exp_id"]]["receipt"]["clean_manifest"] == identity
    with pytest.raises(ValueError, match="requires --clean-manifest"):
        e._load(path, c)

    clean_path.write_bytes(clean_bytes + b"tamper")
    with pytest.raises(ValueError, match="clean input SHA-256 mismatch"):
        r.run(tmp_path, out, c, **kwargs)
    with pytest.raises(ValueError, match="clean input SHA-256 mismatch"):
        e._load(path, c, mp)
    clean_path.write_bytes(clean_bytes)

    mp.write_bytes(mp.read_bytes() + b" ")
    with pytest.raises(ValueError, match="manifest SHA-256"):
        e._load(path, c, mp)

    # 冻结 SHA 出现在清单的另一轨，不能为本轨授权。
    manifest["original_sha256"] = {own_key: "b" * 64, other_key: frozen_sha}
    r.batch.save_json(mp, manifest)
    with pytest.raises(ValueError, match="original_sha256"):
        r.run(tmp_path, out, c, **kwargs)
    with pytest.raises(ValueError, match="original_sha256"):
        e._load(path, c, mp)

    manifest["original_sha256"][own_key] = frozen_sha
    manifest["tracks"][lane]["file"] = "big5_live_dev_clean.parquet"
    r.batch.save_json(mp, manifest)
    with pytest.raises(ValueError, match="track file"):
        r.run(tmp_path, out, c, **kwargs)
    with pytest.raises(ValueError, match="track file"):
        e._load(path, c, mp)


def test_handicap_total_features_isolate_future_quotes(data):
    earlier = data.season.eq("2022-23")
    later_quote = ~earlier & data.kind.eq("total")
    frame = data.copy()
    frame.loc[later_quote, ["hk_odds", "opp_hk_odds"]] = 1.35
    before_rows = r.contract_quotes(data).loc[earlier]
    after_rows = r.contract_quotes(frame).loc[earlier]
    before, after = r.market_features(before_rows), r.market_features(after_rows)
    pd.testing.assert_frame_equal(before, after, check_exact=True)

    c = cfg()
    exp = "B03_B_cont_lambda"
    cols = c["tracks"]["big5_early"]["full_features"] + r.extra(exp)
    prepared = r.enrich(before_rows, exp, before)
    pred, _ = r.fit_seed(before_rows, exp, cols, c, 42, "lightgbm", "cpu", prepared)
    np.testing.assert_array_equal(pred(prepared), pred(r.enrich(after_rows, exp, after)))

    # 有同场全场进球盘时，只为半场进球让盘使用折半代理；两者都缺则阻断。
    first = data.match_id.eq(data.match_id.iloc[0])
    missing_half = data.loc[~(first & data.market.eq("goal_line_half"))]
    contracted = r.contract_quotes(missing_half)
    goal = contracted.loc[first & contracted.market.eq("goal_line") & contracted.side.eq("over")]
    half_handicap = contracted.loc[first & contracted.market.eq("asian_handicap_half")]
    np.testing.assert_allclose(half_handicap.market_total_mean, r.market_features(goal).market_lambda.iloc[0] * 0.5)
    missing = first & data.market.isin(["goal_line", "goal_line_half"])
    for quotes in (data, frame):
        with pytest.raises(ValueError, match="BLOCKED: missing identified"):
            r.contract_quotes(quotes.loc[~missing])


def test_disk_cache_corrupt_rejection_and_version_isolation(tmp_path, data, monkeypatch):
    """内容寻址磁盘缓存必须拒绝损坏/篡改文件，并在版本/代码哈希变更时严格隔离。"""
    cache_dir = tmp_path / "disk_cache"
    monkeypatch.setenv("M3_BATCH4_CACHE_DIR", str(cache_dir))
    r._PREP_CACHE.clear()
    r._SHOCK_CACHE.clear()

    c = cfg()
    lane = "big5_early"
    subset = data.loc[(data.season == "2022-23") | data.match_id.eq(2**32 + 16)]
    path = tmp_path / c["tracks"][lane]["data_file"]
    subset.to_parquet(path, index=False)
    c["tracks"][lane]["data_sha256"] = r.base.file_sha(path)

    # 1) 冷缓存首次运行并落盘缓存文件
    out_cold = tmp_path / "out_cold"
    rec_cold = r.run(
        tmp_path, out_cold, c, track=lane, exps=["B03_F_combo_xgb"],
        seeds=[42, 1024], smoke=True, eval_perturb=True,
    )[f"{lane}_B03_F_combo_xgb"]
    assert rec_cold["status"] == "DONE", rec_cold
    cache_files = sorted(cache_dir.glob("*.cache"))
    assert len(cache_files) >= 2

    # 2) 清空进程内缓存走热磁盘缓存，结果必须逐字节一致
    r._PREP_CACHE.clear()
    r._SHOCK_CACHE.clear()
    out_warm = tmp_path / "out_warm"
    rec_warm = r.run(
        tmp_path, out_warm, c, track=lane, exps=["B03_F_combo_xgb"],
        seeds=[42, 1024], smoke=True, eval_perturb=True,
    )[f"{lane}_B03_F_combo_xgb"]
    assert rec_warm["status"] == "DONE"
    assert rec_warm["oof_sha256"] == rec_cold["oof_sha256"]
    assert rec_warm["perturb_sha256"] == rec_cold["perturb_sha256"]

    # 3) 破坏所有磁盘缓存（截断、篡改魔数、翻转载荷字节），必须安全拒绝并重算得到一致结果
    for idx, cf in enumerate(cache_files):
        raw = cf.read_bytes()
        if idx % 3 == 0:
            cf.write_bytes(raw[:16])  # 截断
        elif idx % 3 == 1:
            cf.write_bytes(b"BADMAGIC" + raw[8:])  # 魔数错误
        else:
            cf.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))  # 载荷校验和篡改
    r._PREP_CACHE.clear()
    r._SHOCK_CACHE.clear()
    out_corrupt = tmp_path / "out_corrupt"
    rec_corrupt = r.run(
        tmp_path, out_corrupt, c, track=lane, exps=["B03_F_combo_xgb"],
        seeds=[42, 1024], smoke=True, eval_perturb=True,
    )[f"{lane}_B03_F_combo_xgb"]
    assert rec_corrupt["status"] == "DONE"
    assert rec_corrupt["oof_sha256"] == rec_cold["oof_sha256"]
    assert rec_corrupt["perturb_sha256"] == rec_cold["perturb_sha256"]

    # 4) 版本隔离：修改 schema 版本号后，旧缓存键不可命中且生成新的独立缓存文件
    before_names = {p.name for p in cache_dir.glob("*.cache")}
    monkeypatch.setattr(r, "_DISK_CACHE_SCHEMA_VERSION", "b4cache-v2-isolated")
    r._PREP_CACHE.clear()
    r._SHOCK_CACHE.clear()
    out_v2 = tmp_path / "out_v2"
    rec_v2 = r.run(
        tmp_path, out_v2, c, track=lane, exps=["B03_F_combo_xgb"],
        seeds=[42, 1024], smoke=True, eval_perturb=True,
    )[f"{lane}_B03_F_combo_xgb"]
    assert rec_v2["status"] == "DONE"
    assert rec_v2["oof_sha256"] == rec_cold["oof_sha256"]
    after_names = {p.name for p in cache_dir.glob("*.cache")}
    assert len(after_names - before_names) >= 2

