# M0.06 独立生产档案五线 A/A 对账

- 日期：2026-12-19。
- 范围：只读检查主仓 data/europe_football.sqlite3、data/jingcai_lottery.sqlite3、output/ 生产快照，并用当前 V4 v4/policy.py 尝试独立重放。
- SQLite 均以 sqlite3.connect("file:<绝对路径>?mode=ro", uri=True) 打开；未写数据库、未触碰补库进程。本次仅创建本报告。
- 状态口径：VERIFIED 表示所需生产输入、选单及结果均可逐键复现；PARTIAL 表示可重放子集一致、其余有明确证据阻塞；BLOCKED 表示缺少生产票面、输入或官方结果，不能形成有效逐键 A/A。未重放项不计为差异或一致。

## 1. 生产档案库存

| 档案 | 数量 | 时间范围 | 备注 |
| --- | ---: | --- | --- |
| v2_forecasts | 4,880 | 2026-12-02 11:14:05–2026-12-13 10:56:17 UTC | track 全部为 early；无 Live 预测档案 |
| v2_quotes | 4,880 | 2026-12-02 11:01:05–2026-12-13 10:55:33 UTC | 已关联预测快照 |
| v2_decisions | 47 | 2026-12-02 11:15:04–2026-12-13 10:58:05 UTC | 28 条 official_pick、19 条 watchlist_only；6 条决策行 track 为空，所连预测仍为 Early |
| v2_settlements | 47 | 2026-12-04 08:59:11–2026-12-13 22:30:47 UTC | 47 条均有台账 unit |
| odds_snapshots | 2,465 | 2026-11-22 16:06:05–2026-12-13 19:40:33 UTC | 均标记赛季 2026-27 |
| lineup_snapshots | 4,174 | 2026-11-22 16:07:37–2026-12-13 19:40:25 UTC | 均标记赛季 2026-27 |
| fixtures | 42,488 | 2019-07-26–2026-12-07（开赛 UTC） | 主库可用常规时间终场及统计事实；近期覆盖止于 12-07 |

output/studio_feed/snapshots/ 有 10 个目标 CSV：

- Early：early_2026-12-02.csv 6 行、对应 _scores.csv 400 行；early_2026-12-03.csv 1 行；early_2026-12-04.csv 2 行、对应 _scores.csv 160 行。
- Live：live_2026-12-02.csv 7 行、对应 _scores.csv 400 行；live_2026-12-03.csv 1 行；live_2026-12-04.csv 3 行、对应 _scores.csv 160 行。
- 日期快照主 CSV 共 20 行；有分数快照的候选行共 1,120 行。没有找到其他日期的 Early/Live 行级快照。

其他产品档案：

- studio_feed/candidate_20261212/ww_win_dd_2026-12-11.json：picks=[]，扫描 4 场。
- studio_feed/lane_releases/releases/ww_win_dd/ww_win_dd_20261216_83c1dfec52_r1.json：状态 EMPTY，发布 payload 为空。
- studio_feed/candidate_20261212/jc_parlay_2026-12-11.json：状态 missing_data、匹配在售比赛 0、parlays=[]。
- studio_feed/candidate_20261212/zc_issue_26182.json：期号 26182，14 场；状态 skipped_chaotic，任9原因为 below_threshold，任14原因为 missing_data，无单场赛果/结算。
- studio_feed/candidate_20261212/audit/early_2026-12-11.json 留有 WW 5 项、JC 6 项候选资料；这是候选审计输入，不是正式票面。audit/zc_26182.json 留有 ZC 概率及门槛审计。
- 后续只读回流证据见 output/v4/m0-06-ecs-return/：48 个文件已与 ECS SHA-256 核对；新增 26183 同时包含候选审计、正式期档案及开奖结果，另有逐场键表和复放摘要 m0-06_20261212_ww_jc_keys.json。

## 2. 五线逐键／逐票 A/A

### Big5 Early

- 样本量：47 条主库决策及 47 条结算；包括 6 条早期决策 track 未填写的记录，关联预测档案仍标记 Early。
- 选单／票面逐键一致率：BLOCKED，未计算。Early CSV 是已输出单据，不是完整候选集；_scores.csv 虽有 560 个候选行，但仅 15 列，不含选单所需 round_no、池资格等完整字段。直接调用 run_big5_early_policy 时，主 CSV 因缺 round_no 失败；分数 CSV 也缺该字段。不能用选中单据反推全候选选单。
- 来源逐键连接：输出 CSV 使用 ESPN-* match_id，主库预测／决策使用 5Dollar-* ID，无法证明这些 CSV 与主库逐键对应；不把快照内已选行当作数据库档案的完整 A/A。
- 结算逐键一致率：初次检查 22/47 条可重算。在更新后的本地主库复验同一批 47 条决策，覆盖 45 场；用 v4.policy.settle_market_rows 核对 unit、玩法实际值和主客比分共 188 项，差异 0。
- 状态：PARTIAL。解除条件：保存与 v2_decisions 同源、同 match_id 的全候选逐行快照（包括策略资格字段、原分数和实际盘口），随后对全体重放选单。

### Big5 Live

- 样本量：主库 v2_forecasts / v2_decisions 中 Live 档案为 0；output 有 11 行 Live 已输出单据和 560 行分数候选快照。
- 选单／票面逐键一致率：BLOCKED，未计算。Live 快照不含 V4 selector 所需 round_no／完整资格上下文；主库没有 Live 决策键可对照。Live CSV 的 ESPN ID 也不能与 Early 主库的 5Dollar 档案互相替代。
- 结算逐键一致率：无主库 Live 决策／结算键，N/A；不是 0%。
- 差异：已验证的逐键差异 0；输入与对照缺失 11 条已输出单据，另有 0 条主库 Live 决策可供逐键核验。
- 状态：BLOCKED。解除条件：取得同一生产时点的 Live 全候选输入、Live 决策档案与对应结算，键及报价身份一致后重放。

### WW（ww_win_dd）

- 样本量：2026-12-12 有 2 条正式生产 picks；12-11 候选 JSON picks 为空，12-16 lane release 状态 EMPTY。另有 12-11 审计候选 5 项，但不是正式票。
- 选单／票面逐键一致率：12-12 档案 2/2 与同日审计候选经 run_ww_policy 复放完全一致，键、prob 和 display_odds 均一致。
- 结算逐键一致率：12-12 的 2/2 与 settle_ww_pick 重算一致：2:1 为 won / +0.45u，1:1 为 lost / -1u。
- 状态：PARTIAL。仅有一个日期的 2 条实票完成 A/A，不代表完整 WW 生产档案已覆盖；回流证据与键见 output/v4/m0-06-ecs-return/README.md 和 m0-06_20261212_ww_jc_keys.json。

### JC（jc_big5_2x1）

- 样本量：2026-12-12 有 1 张正式双腿票；12-11 候选 JSON 标记 missing_data、匹配在售比赛 0、parlays 为空。另有 12-11 审计候选 6 项，但不能替代票面。
- 选单／票面逐键一致率：12-12 票键 1031190480:hhad_a+3160732508:hhad_h 与同日审计候选经 run_jc_policy 复放一致，两腿 match_id、option、prob、odds 均一致。
- 结算逐键一致率：1/1 票与 settle_jc_ticket 重算一致：0:0、0:3，结果 lost / -1u。
- 状态：PARTIAL。仅有一个日期的 1 张实票完成 A/A，不代表完整 JC 生产档案已覆盖；回流证据与键见 output/v4/m0-06-ecs-return/README.md 和 m0-06_20261212_ww_jc_keys.json。

### ZC（zc_leadgen）

- 可复现样本：新增独立期号 26183，14 场。复放使用 V4 策略提交 cbaa16d 的 v4.policy.run_zc_policy / settle_zc_match、SHA-256 已核验的 zc_leadgen_base.joblib；摘要记录审计输入和正式期档案 SHA-256、冻结规则及结果；逐场结果见 output/v4/m0-06-ecs-return/zc_26183_match_keys.csv。规则为 rj9_budget=1024、最多 4 票、sfc14_budget=4096，全精度阈值分别为 0.35905 / 0.04111。
- 26183 选单／票面：14/14 场输入概率完整；任9四票完整 selections、任14 selections 与正式期档案一致。逐场预测概率、任9入选及各票命中、任14入选及命中键一致，差异 0。任9各票命中数为 7、8、6、6；任14命中 11 场。策略计算与正式开奖摘要相符：任9最高 8 中、奖金 0 元；任14 11 场命中、奖金 0 元。
- 26183 状态：该期 VERIFIED（仅限本期已存档选单和官方结算）。期号 26182 仍为单独的 BLOCKED 样本：第 12、13 场概率缺失，且当前存档状态为 skipped_chaotic；26183 不作为替代或补值，26182 不填造结果。ZC 跨样本总状态为 PARTIAL，须补齐 26182 自身的同一时点完整输入及可复放依据后再扩大结论。

## 3. 差异归因与总判定

- 已发现的可重放值差异：0 条。
- Big5 Early 47 条结算全部重算一致，初次检查仅覆盖其中 22 条。Big5 Early 的选单重放、Big5 Live、WW、JC、ZC 均未达到全量生产档案 A/A 条件。
- 五线总状态：Early PARTIAL；Live BLOCKED；WW（现有可复放子集 2 单）PARTIAL；JC（现有可复放子集 1 张双腿票）PARTIAL；ZC（26183 VERIFIED、26182 BLOCKED）PARTIAL。本报告不以 OOF、预测模型重建或其他期号候选补齐生产证据。
- 完成全五线 M0.06 的必要下一步是按各线解除条件保存完整的同键、同决策时点输入／正式票面及已成熟官方结果，再逐键、逐票复放；证据补齐前不宣称 M0.06 VERIFIED。
