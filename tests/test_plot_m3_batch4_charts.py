"""Only synthetic receipts; exercise the CLI output contract, not a real run."""
import codecs
import json
from pathlib import Path
import struct
import tempfile

import pytest

from scripts import plot_m3_batch4_charts as charts


def put(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8-sig")
    return str(path)


def test_complete_receipts_to_png_and_original_chart_data():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        local = {"hk_bins":[{"hk_upper":.8,"count":1},{"hk_upper":.9,"count":3}],
                 "recommendations":[{"n":4,"unit_per_pick":.25}],
                 "decomposition":[{"comparison":"new - ref","quantity_unit":-2,"quality_unit":3,"delta_unit":1}],
                 "floor_sweep":[{"floor":.76,"n":4,"unit_sum":1,"water_sum":.5,"water_dd":.8}],
                 "capacity":[{"cap":3,"n":4,"unit_sum":1,"unit_per_pick":.25}],
                 "thresholds":[{"threshold_rule":v,"n":4,"unit_sum":1,"water_sum":.5} for v in ("global","market")]}
        eval_tables = {
            "reliability":[{"outcome":o,"pred":.25,"observed":.5,"n":4} for o in ("UNB","FL","HL","P","HW","FW")],
            "ev_deciles":[{"decile":i,"predicted_ev":i/20,"realized_unit":i/30,"n":3} for i in range(1,11)],
            "lift_gains":[{"fraction":.25,"lift":1.1,"gain":.275,"n":4}],
            "legal_mass":[{"market":"goals","line_grid":"quarter","illegal_mass":.1,"n":4,"illegal_mass_histogram":[{"upper":0,"count":2},{"upper":1,"count":2}]}],
            "legal_comparison":[{"metric":"ordered_rps","original":.3,"legal":.28,"n":4}],
            "market_model":[{"outcome":"UNB","market_brier":.25,"model_brier":.20,"n":4}],
            "season":[{"season":"2024-25","unit_sum":1,"water_sum":.5,"n":4}],
            "pareto":[{"exp_id":eid,"rank_ic":ic,"top25_unit":u,"pareto":on,"n":4}
                      for eid,ic,u,on in (("A",.2,1,True),("B",.1,0,False))]}
        common = {"track":"big5_live","exp_id":"A"}
        zero_path = put(root/"zero.json",dict(common,scope="frozen_policy",causal=False,chart_rows=local))
        ticks_path = put(root/"ticks.json",{"tick_bins":[{"horizon":h,"change_upper":.01,"count":5}
                                      for h in ("adjacent","1m","3m","5m","10m")]})
        cells = {k: {"receipt":{"oof_sha256":k*64, "data_sha256":"d"*64}, "L0_scope":{"n":103,"denominator_sha256":"e"*64},
                     "L3_selection":{"top25":{"unit_sum":u}}} for k,u in (("A",1),("B",0))}
        eval_path = put(root/"eval.json",dict(common,chart_rows=eval_tables, tracks={"big5_live":{"cells":cells}}))
        for eid,overlap in (("A",.9),("B",.8)):
            rows = [{"mode":"both_same","delta":delta,"window_id":w,"prob_mad":.05,"prob_p95":.10,"prob_p99":.15,
                     "ev_unit_drift":None,"top25_overlap":overlap,"selection_retention":.7,"candidate_jaccard":.6,
                     "selection_flip_rate":.1,"pure_unit_delta":dx,"water_net_delta":-1,"n":n}
                    for delta in (0.0,.01) for w,dx,n in (("w1",0,3),("w2",-.5,100))]
            put(root/f"{eid}_perturb.json",dict(common,exp_id=eid,scope="offline_window_top25",oof_sha256=eid*64,rows=rows))
        out = root/"charts"
        idx = charts.main(["--zero-retrain-json",zero_path,"--ticks-json",ticks_path,"--eval-json",eval_path,
                           "--perturb-dir",str(root),"--out-dir",str(out)])
        assert not idx["skipped"]
        assert set(idx["charts"]) == set(charts.SPECS)
        def payload(family):
            return charts.read((out/idx["charts"][family][0]).with_suffix(".json"))
        for paths in idx["charts"].values():
            for path in paths:
                png = (out/path).read_bytes()
                assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png)>6000
                assert struct.unpack(">I",png[16:20])[0] >= 1800
                side = (out/path).with_suffix(".json")
                assert side.read_bytes().startswith(codecs.BOM_UTF8)
                d = charts.read(side)
                assert d["rows"] and d["series"]
                assert set(("source","config","N","scope","metric","equal_volume","causal")) <= d["metadata"].keys()
        assert payload("hk_cdf")["series"][0]["y"] == [.25,1.]
        assert len(payload("tick_changes")["series"]) == 5
        assert len(payload("five_state_reliability")["series"]) == 5
        assert payload("illegal_mass_histogram")["series"][0]["y"] == [.5,.5]
        assert payload("market_increment")["series"][0]["y"] == pytest.approx([.05])
        assert payload("perturb_unit")["series"][0]["y"] == [-.25,-.25]  # windows equally weighted, not rows
        assert "ev_unit_drift" not in {s["metric"] for s in payload("perturb_drift")["series"]}
        assert payload("quantity_waterfall")["series"][0]["bottom"] == [0,-2,0]
        assert all(len(r["shock_window_keys"])==2 for r in payload("robust_pareto")["rows"])
        assert len(payload("robust_pareto")["metadata"]["source"]) == 3
        assert charts.read(out/"chart_index.json") == idx


def test_missing_groups_and_incomplete_inputs_are_not_zero(tmp_path):
    out = tmp_path/"out"
    idx = charts.main(["--out-dir",str(out),"--eval-json",str(tmp_path/"missing")])
    assert not idx["charts"] and set(idx["skipped"]) == set(charts.SPECS)
    ev = put(tmp_path/"eval.json", {"chart_rows":{"reliability":[{"outcome":"FW","pred":.2,"observed":None}]}})
    idx = charts.main(["--out-dir",str(out),"--eval-json",ev])
    assert "five_state_reliability" in idx["skipped"] and not list(out.glob("*.png"))


def test_unmatched_perturb_scenarios_cannot_be_a_front():
    data = {"original_effect":[{"track":"a","exp_id":e,"top25_unit":2,"receipt":{"oof_sha256":"x","denominator_sha256":"e"*64},"_source":"e"} for e in ("X","Y")],
            "perturbation":[{"track":"a","exp_id":e,"mode":"x","delta":.1,"window_id":w,"top25_overlap":.5,"_source":"p","n":3}
                            for e,w in (("X","w1"),("Y","w2"))]}
    assert charts.robust_points(data) == []
    data["perturbation"].append(data["perturbation"][0])
    with pytest.raises(ValueError,match="duplicate"):
        charts.robust_points(data)


def test_invalid_histogram_counts_and_dishonest_decomposition_are_not_plotted(tmp_path):
    for table, rows, msg in [
        ("hk_bins",[{"hk_upper":.8,"count":-1}],"histogram"),
        ("decomposition",[{"comparison":"a","quantity_unit":1,"quality_unit":2,"delta_unit":4}],"reconcile")]:
        path = put(tmp_path/"input.json",{table:rows})
        with pytest.raises(ValueError,match=msg):
            charts.main(["--out-dir",str(tmp_path/"out"),"--zero-retrain-json",path])



def test_robust_comparison_rejects_unbound_oof_and_bad_bin_denominator(tmp_path):
    data = {"original_effect":[{"track":"a","exp_id":"X","top25_unit":2,"receipt":{"oof_sha256":"owner-reviewed"},
                                "_source":"eval"}],
            "perturbation":[{"track":"a","exp_id":"X","mode":"x","delta":.1,"window_id":"w","top25_overlap":.5,
                             "_source":"perturb","n":3,"_oof_sha256":"wrong"}]}
    with pytest.raises(ValueError,match="OOF digest"):
        charts.robust_points(data)
    path = put(tmp_path/"ev.json",{"chart_rows":{"legal_mass":[{"n":2,"illegal_mass_histogram":[{"upper":0,"count":1}]}]}})
    with pytest.raises(ValueError,match="histogram/denominator"):
        charts.main(["--out-dir",str(tmp_path/"out"),"--eval-json",path])
