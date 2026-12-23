# M2.08 原生模型族适配器与确定性序列化实证

日期：2026-12-20（北京时间）；工作树：`D:\euro_football_pipeline`；分支：`refactor/v4-clean-architecture`。

## 1. 结论

- **M2.08 `PASS`**：已在 `v4/model_adapters.py` 落地 Logistic、Ridge、LightGBM、XGBoost、CatBoost 五族单线程确定性适配器及无 pickle 可校验 JSON artifact 序列化/加载接口，并在 `v4/engine.py` 为 `FittedRun` 补齐可选 `save_artifacts()` 钩子（保持 `Engine.fit` 签名与返回契约兼容）。
- **真数据三季 760 行切片复现**：在冻结 Early Parquet 的英超亚盘三季切片（2022-23 / 2023-24 / 2024-25，各 760 行，排除 `2026-27`）上，LightGBM、Logistic、Ridge 固定 seed `37` 独立拟合两次，均实现 `fit_sha` 完全一致、artifact 文件字节 SHA-256 完全一致、规范参数摘要 SHA-256 完全一致，raw score、sigmoid 验收概率及重载预测最大绝对误差均为 `0.0`。
- **边界守卫**：单测覆盖同 seed 数值/字节一致、不同 seed artifact SHA 不同、重载误差 `0.0`、任意字节篡改拒绝加载及 Ridge round-trip；未修改现役 `model/`、`active.json` 或生产 SQLite。

## 2. 冻结输入与运行环境

- 冻结数据集：`model/artifacts/datasets/big5_v32_early1900_dataset.parquet`（SHA-256 `1c7a4d2e68be943c74ee920cf367545917e4cdc38bdf233249e6f61cc0a744af`）。
- 切片口径：`league == "英超"` 且 `market_key == "asian_handicap"`，43 列 `V3_3_EARLY_CLEAN` 特征，`match_id` 全程 Polars `Int64`；三段 slice SHA-256 与 [M2 下半场验收](../engineering/20261220_m2_part2_local_verification.md) 冻结值一致：
  - 2022-23 train（760 行）：`bb56523b1d70f5d9dd3d65ea05844af332ca01374692fe723fb900828a800cc1`
  - 2023-24 cal-tail（760 行）：`bc99b9b9a04607732c00ca9384bb0a55c1ea937075fbc47234beea4b17ed30cc`
  - 2024-25 predict（760 行）：`3b81cf4b94fd75521a06316e2f2095a38f7b762d52dda44f3a8a7d1bc3940749`
- 环境与线程控制：Python `3.12.4`、scikit-learn `1.5.1`、LightGBM `4.5.0`、XGBoost `2.0.3`、CatBoost `1.2.3`、Polars `1.44.2`、PyArrow `14.0.2`、NumPy `1.26.4`；全程 `python -B -u`、`PYTHONDONTWRITEBYTECODE=1`、四线程环境变量为 `1`（`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`）。

## 3. 英超三季 760 行切片复现表（seed = 37）

| 模型族 | 两次 `fit_sha`（一致） | 两次 artifact 字节 SHA-256（一致） | 规范参数 SHA-256（一致） | raw 最大误差 | 概率最大误差 | 重载最大误差（两次） | 两次拟合耗时 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| LightGBM | `5b531ce897c89573b3ecb01c626aa23591f8a610e05f52bc7482c9e0330bfbba` | `e4048315c5bc6abb80ad8c41f9b37d1502cdbf675faeab33bcd1bfa1abbf8d54` | `d85fe27d2ee335d47d83455d56b3a43394a1d82b46f52e69fc5d0945fc9b0c8f` | 0.0 | 0.0 | 0.0 / 0.0 | 1.696 s |
| Logistic | `4265bfd191155c564424448ad981f8e64a785efba6a953ca8ba347b262969853` | `431b484e4dbd2521676bf3dd3c77824ff68fc4ac20e6149d51ce494a648e5cbd` | `ed2bd62347d5b89b6ea708343a8d23dd5701c96470e5173a96cde97fd9abc037` | 0.0 | 0.0 | 0.0 / 0.0 | 0.321 s |
| Ridge | `4313918dacc0172e62ccbd4d411da0c706a7455853307714f07c1b3bfe095bd0` | `134d6560ebadd03efe4e684b8d42f83a5e0ca273ba7bc1f7e936fbef08efc38f` | `ff7e70f408a26817883f84205ae602ee642c518cdf183556cee494d394b03e49` | 0.0 | 0.0 | 0.0 / 0.0 | 0.206 s |

注：概率最大误差按固定 `sigmoid(raw)` 映射作确定性一致性校验，不代表业务概率校准结论。

## 4. 回归与缓存核验

- `python -B -u -m pytest -p no:cacheprovider tests/test_v4_model_adapters.py tests/test_v4_engine.py tests/test_v4_executor.py tests/test_render_v4_board.py tests/test_doc_contract.py -q`：**63 passed**。
- `python -B -u -m v4 doctor`：`CONFIG_OK_ONLY`。
- `v4/`、`tests/`、`scripts/` 下零 `__pycache__` / `.pytest_cache` 残留。
