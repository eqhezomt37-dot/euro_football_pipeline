# 球探角球 Open/Close 补充资产

- 生成日期：2026-12-19。
- 范围：19/20–26/27 五大联赛，40 个赛季×联赛组合；仅纳入完赛比赛。
- 输入：主库 data/europe_football.sqlite3，使用 open_readonly_db 只读；未修改数据库。
- 输出：output/v4/corner_overlay_20261219_r1/ 下 40 个赛季×联赛文件，以及 big5_corner_overlay_all.parquet。
- 来源优先级：有效 5Dollar Bet365 盘口优先；主源缺失时从 Titan raw_json 按市场和阶段读取，固定优先 36*，其次 Crow*，再其他公司，只选优先级最高的一组并保留 bookmaker 字段，不比较报价线值或赔率。
- 标准化：fixture_id 使用 Polars Int64；Titan 港水加 1 转十进制；Titan 全场让角线反号，总角线保持原方向。每行保留 source、bookmaker、phase、raw_line、原始水位及格式。
- 半场大小角：Titan 原始 JSON half_ou 实际同时保存 Open 与 Close，输出每个阶段补 101 条 36*、1 条 Crow*。原表的结构化列仅含 Close。
- 时间边界：Open/Close 是源盘口阶段，不含准确报价时间。decision_snapshot_eligible 均为 false，不可直接当作 19:00 或 T-20。
- 去重与排除：依据 match_links.duplicate_api_ids 将别名报价折叠到 canonical api_id；24/25 西甲错挂季前赛 fixture_id=4267814228 仅从导出排除，数据库保留原状。

## 覆盖核对

- 五大 8 季×40 组的完赛分母经别名折叠、排除错挂比赛后为 13,068 场。合并文件覆盖 13,067 场。
- 唯一全缺报价赛事为 21/22 西甲 fixture_id=4040354208。Bet365 只有滚球盘口，Titan 无记录，故三个角球市场均无 Open/Close。
- 合并文件 78,382 行，fixture_id/market/phase 重复键 0；fixture_id 类型为 Int64。

| 市场 | 阶段 | 5Dollar | Titan 36* | Titan Crow* | Titan 合计 | 无报价赛事 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| corner_asian | open | 10660 | 635 | 1764 | 2399 | 9 |
| corner_asian | close | 10660 | 635 | 1764 | 2399 | 9 |
| corner_line | open | 12971 | 94 | 1 | 95 | 2 |
| corner_line | close | 12971 | 94 | 1 | 95 | 2 |
| corner_line_half | open | 12964 | 101 | 1 | 102 | 2 |
| corner_line_half | close | 12964 | 101 | 1 | 102 | 2 |

## 资产 SHA-256

路径相对仓库根目录；包括 40 个分赛季联赛 Parquet 与最后一行的合并文件。

| 路径 | 字节数 | SHA-256 |
| --- | ---: | --- |
| output/v4/corner_overlay_20261219_r1/19-20_德甲.parquet | 19257 | a97c7aac751e136d47ed150692943de63b99e0178f55e3bcb013d35340cff85b |
| output/v4/corner_overlay_20261219_r1/19-20_意甲.parquet | 22207 | b511fc5f926c60031badf40de379d64353769cf7a06ca472029bc331fd953882 |
| output/v4/corner_overlay_20261219_r1/19-20_法甲.parquet | 19236 | aae0e0e6e1aab0b575fef8c27b5c824a398f2362d83cc3883020c15386569975 |
| output/v4/corner_overlay_20261219_r1/19-20_英超.parquet | 22579 | 9b6c4b57142440b221bf501c9b9d384413b0aedd62fa6db530a00cf5ba47583b |
| output/v4/corner_overlay_20261219_r1/19-20_西甲.parquet | 21706 | 91276188c10a18b4a91e2811940749689972ac0c9d83098885d1913026c4ca7d |
| output/v4/corner_overlay_20261219_r1/20-21_德甲.parquet | 19091 | 7087d43a5554f49622a26e81aa4bf1be828fa1a17ac3bdfbae49f3f8db9b0e7f |
| output/v4/corner_overlay_20261219_r1/20-21_意甲.parquet | 22255 | 850231f3797cea307a74274d0523798680f6126ada5fdc4c153b30dd1cbd563f |
| output/v4/corner_overlay_20261219_r1/20-21_法甲.parquet | 22898 | 9754d9c67b669bcb1f6a461fa714c7a9868a5bdbcebe53113fc3d6a25f189d2c |
| output/v4/corner_overlay_20261219_r1/20-21_英超.parquet | 22216 | 2652450159ebdea911fc1b042afc5c9c728129d401213997aabfe8c57c055c0e |
| output/v4/corner_overlay_20261219_r1/20-21_西甲.parquet | 22474 | f2c6db925e86509bab39b6e7c6ae578b2eb7dd4b137bae6027f7e62b1baf6275 |
| output/v4/corner_overlay_20261219_r1/21-22_德甲.parquet | 18304 | 23028def7256b2f8c81f4033b8416fc66dbb9625631acd6423e2afabdf7199ca |
| output/v4/corner_overlay_20261219_r1/21-22_意甲.parquet | 21720 | 52ad5ede93929570fdc907d8591b66863dd6df165880213b5355b72af20eb7a3 |
| output/v4/corner_overlay_20261219_r1/21-22_法甲.parquet | 21738 | c4af760a07c3564663ba96590f98c8b4f2494ed10957b3375a093d8ad120c1f2 |
| output/v4/corner_overlay_20261219_r1/21-22_英超.parquet | 21102 | e36981573ca802a218a8bbb47f484679d2ea56c90273cc578829e73f340bcbce |
| output/v4/corner_overlay_20261219_r1/21-22_西甲.parquet | 21622 | 7ac8a20e0acb40e8dba24ad2d05bfb6002e1e709c42e40cab1a6a4a13379d3e8 |
| output/v4/corner_overlay_20261219_r1/22-23_德甲.parquet | 18539 | bf5e97da0f0138f06318a98c07db7deff65fea9de3b9d4b678319f8b99572509 |
| output/v4/corner_overlay_20261219_r1/22-23_意甲.parquet | 21660 | ca6161e262577de03027bd964b7d9510f8109727992bd70e94019ec0efc37330 |
| output/v4/corner_overlay_20261219_r1/22-23_法甲.parquet | 20969 | fa9e5a7df7ab589f9bb85022a897234143346d2528cfaf5238e007d941d359e3 |
| output/v4/corner_overlay_20261219_r1/22-23_英超.parquet | 21853 | f9520956d2402b1e981b6b5b37036c370f4049471d2f9939e7a3b1d194252839 |
| output/v4/corner_overlay_20261219_r1/22-23_西甲.parquet | 22259 | 4364e6ffcf6d9e4b0627303591c5f8d5ebff6adf846e363a236521db693de6ff |
| output/v4/corner_overlay_20261219_r1/23-24_德甲.parquet | 19276 | da95f3181b49f6392440c66848ffe750d3631cd288cdc7ea4d4bbb42a04ff928 |
| output/v4/corner_overlay_20261219_r1/23-24_意甲.parquet | 22661 | 194b432cf54e89f28e585c1958a0a6a8e5056c024e8a20ca50b888149ebabc34 |
| output/v4/corner_overlay_20261219_r1/23-24_法甲.parquet | 18779 | 57eb27aeb85d135e2b8f77920427a1fc8249137e179d080ca2ec5c468cb64a84 |
| output/v4/corner_overlay_20261219_r1/23-24_英超.parquet | 22233 | 391bc2161c5c2834854281caefaa5324fcc0b75a01eb9de79ef91f01acc6ec01 |
| output/v4/corner_overlay_20261219_r1/23-24_西甲.parquet | 22244 | eb9888df2489b15e4ed064b32dfb3b3ae663dc75fa4400cb7875782dae45accc |
| output/v4/corner_overlay_20261219_r1/24-25_德甲.parquet | 20286 | a05dcd23b3035bf4676c79121ecd59d271dfca84e390862bd806ee16b02f3a4a |
| output/v4/corner_overlay_20261219_r1/24-25_意甲.parquet | 24131 | f82dbc80de89a83ba558c2abc08f2a2d155af4920ca9ffd2d2ffc0a16b7a8197 |
| output/v4/corner_overlay_20261219_r1/24-25_法甲.parquet | 20543 | 712ef35665e549cec881e3fb9a2ba898d41c8f3bc76a2c5053cf9ac696f0683c |
| output/v4/corner_overlay_20261219_r1/24-25_英超.parquet | 24141 | 9067e535d20ee9c526801e300101a98f6d9ef9ad477c620a1337bb3927f9bebc |
| output/v4/corner_overlay_20261219_r1/24-25_西甲.parquet | 23942 | 57173326b6f5443fa207a43e9ff453cc8c8b06addf1cf2bb52e48d6ef37830eb |
| output/v4/corner_overlay_20261219_r1/25-26_德甲.parquet | 20962 | 4a93b6caadbef59c521f2470e5876cd720561e6eda78c7c787507340efd87456 |
| output/v4/corner_overlay_20261219_r1/25-26_意甲.parquet | 24365 | 521eebe672bc22c5ee606362ff4f100973c61469752094381fd7c0fa2a0bece4 |
| output/v4/corner_overlay_20261219_r1/25-26_法甲.parquet | 20895 | ac4b4953735c2cab6bf9f61caa3a6e8ecdd7ebc1ce06c70648b9c7eb4f56e403 |
| output/v4/corner_overlay_20261219_r1/25-26_英超.parquet | 24259 | f2deded8996273fd46295637e75445a1706505f3c3f1c420f5dcd500fa7973e9 |
| output/v4/corner_overlay_20261219_r1/25-26_西甲.parquet | 24715 | ca560329c61df17e4f7a5b95a0f880e20f64fb23c7cfd512b0513dc959f836f6 |
| output/v4/corner_overlay_20261219_r1/26-27_德甲.parquet | 11321 | fa5b8b8b97b05b630b742a774e5cf6ac438162befceb719128b31db4435c64f4 |
| output/v4/corner_overlay_20261219_r1/26-27_意甲.parquet | 12654 | 268f7db61d8c0f7c377cb1800514ae32c119ec7255da2446b513363684f94b41 |
| output/v4/corner_overlay_20261219_r1/26-27_法甲.parquet | 11726 | 80d2e8e91d882684a2037fef7109aa6b9842735c8207508b054e5a505aac766e |
| output/v4/corner_overlay_20261219_r1/26-27_英超.parquet | 12349 | a606cbcfe80701ce44e0888dcf1b761fdfb556cbd31d8ad84f49f8713f22f984 |
| output/v4/corner_overlay_20261219_r1/26-27_西甲.parquet | 13026 | 266c236962237d613ee30e6acfbdc693b72ab2ac4f7e6b17abe8081f9640192a |
| output/v4/corner_overlay_20261219_r1/big5_corner_overlay_all.parquet | 565792 | 11f53a4c94b00124b42f82faffcda5f82257459e57d202b7780de283e4621419 |

## 验证

- python -B -m unittest discover -s tests -p 'test_v4_odds.py' -v：10/10 通过。
- 读取合并 Parquet，按 fixture_id/market/phase 检查重复键 0，并核对总行数、唯一比赛数及 ID 类型。
- 逐市场、逐阶段对照唯一赛事分母，分别统计 Bet365、Titan 36*、Titan Crow* 与无报价数量。
- 验证错挂 ID 4267814228 不在资产中；重复源 ID 折叠后不产生重复报价键。
