"""TT-S 便携包：验证 Dev 严格 T-20 字节，只在本地生成，不上传。"""
from pathlib import Path
import json
import subprocess
import sys
import zipfile
from importlib.metadata import version

from scripts.v34_phase1b import admitted, t, OUT, DATA, OLD, PENDING, selected_windows


from scripts.v34_phase1b_contract import T_PATH


def build():
    r=admitted(OUT)
    src=DATA/T_PATH
    anchor=OLD/t.SMOKE/"TT-S.parquet"
    t.check(t.sha_file(src)==r["t_source_sha256"] and t.sha_file(anchor)==r["reused"][t.SMOKE]["group_sha256"]["TT-S"],
            "source/anchor changed")
    # 全部T数据为Dev，且无额外暴露季；检查后才能打包整文件。未包含双头OOF、J1混合母表或生产资产。
    import pyarrow.parquet as pq
    seasons=set(pq.read_table(src,columns=["season"]).column(0).unique().to_pylist())
    t.check(seasons<=set(t.DEV) and seasons,"non-Dev source in bundle")
    dirs=("model/core/","model/configs/","prediction/","dataprep/","infrastructure/","products/")
    fixed={"model/__init__.py","model/pipelines/__init__.py","model/pipelines/paths.py","model/registry/__init__.py",
           "scripts/v34_phase1a_train.py","scripts/v34_phase1a_control.py","scripts/v34_phase1a_d_native.py",
           "scripts/v34_phase1b_contract.py","scripts/v34_phase1b.py",
           "research/experiments/EXP-V33-ODDS-SHIFT/run_j1_36w_oof.py",
           "research/experiments/EXP-V33-ODDS-SHIFT/run_odds_shift_36w.py",
           "scripts/__init__.py"}
    code=[str(p).replace("\\","/") for p in subprocess.check_output(["git","ls-files","*.py"],cwd=t.ROOT,text=True).splitlines()]
    code=[p for p in code if p in fixed or p.startswith(dirs)]
    from datetime import datetime
    suffix=datetime.now().strftime("%Y%m%d_%H%M%S")
    # 保留上一个本地包与其哈希；新一版用新名，避免覆盖任何已检数据。
    dest=OUT/f"tt_s_bundle_{suffix}.zip";tmp=dest.with_suffix(".tmp");assert not dest.exists() and not tmp.exists()
    imports=("numpy","pandas","scipy","scikit-learn","lightgbm","xgboost","pyarrow","psutil","threadpoolctl")
    versions={k:version(k) for k in imports}
    manifest={"status":"LOCAL_PACKAGE_ONLY","contract":r["contract_sha256"],"python":sys.version.split()[0],
              "packages":versions,"dev_seasons":sorted(seasons),"files":{p:t.sha_file(t.ROOT/p) for p in code},
              "source_sha256":t.sha_file(src),"anchor_sha256":t.sha_file(anchor),
              "shards":{str(i):list(selected_windows(None,f"{i}/5")) for i in range(1,6)}}
    with zipfile.ZipFile(tmp,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in code:z.write(t.ROOT/p,p)
        z.write(src,T_PATH);z.write(anchor,"phase1b_anchor/TT-S.parquet")
        z.write(OUT/"preflight_31w_receipt.json","artifacts/v4_phase1b_live31w/preflight_31w_receipt.json")
        z.writestr("requirements-tt-s.txt","\n".join(f"{k}=={v}" for k,v in versions.items())+"\n")
        z.writestr("bundle_manifest.json",json.dumps(manifest,indent=2))
    tmp.replace(dest)
    manifest.update(zip_bytes=dest.stat().st_size,raw_t_bytes=src.stat().st_size,sha256=t.sha_file(dest),zip=str(dest),
                    raw_code_bytes=sum((t.ROOT/p).stat().st_size for p in code))
    t.json_write(OUT/"cloud_bundle_receipt.json",manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k!="files"},ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    build()
