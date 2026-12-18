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

## 2. 五线逐键／逐票 A/A

### Big5 Early

- 样本量：47 条主库决策及 47 条结算；包括 6 条早期决策 track 未填写的记录，关联预测档案仍标记 Early。
- 选单／票面逐键一致率：BLOCKED，未计算。Early CSV 是已输出单据，不是完整候选集；_scores.csv 虽有 560 个候选行，但仅 15 列，不含选单所需 round_no、池资格等完整字段。直接调用 run_big5_early_policy 时，主 CSV 因缺 round_no 失败；分数 CSV 也缺该字段。不能用选中单据反推全候选选单。
- 来源逐键连接：输出 CSV 使用 ESPN-* match_id，主库预测／决策使用 5Dollar-* ID，无法证明这些 CSV 与主库逐键对应；不把快照内已选行当作数据库档案的完整 A/A。
- 结算逐键一致率：具有主库终场比赛事实且 v4.policy.settle_market_rows 可从比赛统计重算的 22/22 条（100%）与台账 unit 一致，差异 0。其余 25/47 条未能独立重算，不是已发现差异：缺少匹配 fixtures 记录或该玩法所需完整终场统计（特别是半场统计／罚牌细节）；缺输入的记录不填造结果。
- 状态：PARTIAL。解除条件：保存与 v2_decisions 同源、同 match_id 的全候选逐行快照（包括策略资格字段、原分数和实际盘口），并补齐 25 条所需常规时间统计及牌事件事实；随后对全体重放选单与结算。

### Big5 Live

- 样本量：主库 v2_forecasts / v2_decisions 中 Live 档案为 0；output 有 11 行 Live 已输出单据和 560 行分数候选快照。
- 选单／票面逐键一致率：BLOCKED，未计算。Live 快照不含 V4 selector 所需 round_no／完整资格上下文；主库没有 Live 决策键可对照。Live CSV 的 ESPN ID 也不能与 Early 主库的 5Dollar 档案互相替代。
- 结算逐键一致率：无主库 Live 决策／结算键，N/A；不是 0%。
- 差异：已验证的逐键差异 0；输入与对照缺失 11 条已输出单据，另有 0 条主库 Live 决策可供逐键核验。
- 状态：BLOCKED。解除条件：取得同一生产时点的 Live 全候选输入、Live 决策档案与对应结算，键及报价身份一致后重放。

### WW（ww_win_dd）

- 样本量：正式生产 picks 0；12-11 候选 JSON picks 为空，12-16 lane release 状态 EMPTY。另有审计候选 5 项，但不是正式票。
- 选单／票面逐键一致率：BLOCKED，未计算；没有可核的正式 picks 与其时点候选。run_ww_policy 无法以审计候选代替生产票面。
- 结算逐键一致率：N/A；没有正式票可交给 settle_ww_pick。
- 差异：已验证逐键差异 0；未验证生产票 0（没有生成实票），缺少生产候选输入／票面及可结算结果档案。
- 状态：BLOCKED。解除条件：提供非空真实生产 ww_win_dd_*.json、逐场决策时点候选及对应常规时间终场比分，复放 run_ww_policy 和 settle_ww_pick。

### JC（jc_big5_2x1）

- 样本量：正式 parlay 0；12-11 候选 JSON 标记 missing_data、匹配在售比赛 0、parlays 为空。审计中有 6 项 JC 候选资料，但不能替代票面。
- 选单／票面逐键一致率：BLOCKED，未计算；缺少正式 2 串 1 票面与同一时点可用的全量候选。
- 结算逐键一致率：N/A；无票可调用 settle_jc_ticket。
- 差异：已验证逐腿／逐票差异 0；未验证生产票 0（无实票）；未核对腿数 0。
- 状态：BLOCKED。解除条件：提供非空真实 jc_parlay_*.json、其逐场候选及完整腿身份，再按官方最终比分调用 run_jc_policy／settle_jc_ticket。

### ZC（zc_leadgen）

- 样本量：生产候选期号 26182，14 场；官方彩票库 zc_issues 覆盖 836 期（22073–26180），zc_issue_matches 覆盖 11,704 场（2022-06-25–2026-12-10）。官方库没有 26182 期。
- 选单／票面逐键一致率：BLOCKED，未计算。审计概率 14 项中第 13 场为 None；按 v4.policy.run_zc_policy 的完整 14 场硬要求重放会因缺一场概率抛出 ValueError。候选档案记录任9未过 0.359 门槛、任14缺数据；缺失输入不推算补齐。
- 结算逐键一致率：BLOCKED，0/14 可对官方结果。候选 14 场 result 均为空；官方结果库未收录期号 26182，无法调用 settle_zc_match 作真实逐场对账。
- 差异：已验证选单／赛果差异 0；官方可匹配场次 0/14；记录的状态为 skipped_chaotic，与档案中的缺数据／低于门槛原因相符，但这不是策略重放通过。
- 状态：BLOCKED。解除条件：补齐同一时点的第 13 场概率及完整14场策略输入，并待官方期号 26182 的 3/1/0 结果入库后，逐期逐场调用 run_zc_policy 与 settle_zc_match 核对门槛、命中及票面。

## 3. 差异归因与总判定

- 已发现的可重放值差异：0 条。
- Big5 结算有 22 条可独立重算且全部一致；25 条因终场统计不全未判定。Big5 Early 的选单重放、Big5 Live、WW、JC、ZC 均未达到全量生产档案 A/A 条件。
- 五线总状态：Early PARTIAL；Live BLOCKED；WW BLOCKED；JC BLOCKED；ZC BLOCKED。本报告不以 OOF、预测模型重建或非生产候选补齐生产证据。
- 完成全五线 M0.06 的必要下一步是按各线解除条件保存完整的同键、同决策时点输入／正式票面及已成熟官方结果，再逐键、逐票复放；证据补齐前不宣称 M0.06 VERIFIED。
