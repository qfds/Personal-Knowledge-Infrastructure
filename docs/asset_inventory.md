# 知识资产管理与 Inventory 原型（阶段 3 M3-3 / M3-4）

规范：阶段 3.1 技术实施规范 v1.0 §4/§4.2/§4.3，锁定补充 A5/A6/B2。

## 模型（migration 003，additive）

四身份分离：`assets`（被发现的文件资产）/ `asset_locations`（全部历史
路径，当前路径唯一）/ `content_identities`（全量 SHA-256 内容身份）/
`document_versions`（系统认可版本，可引用 content identity，不丢原始
Location）。

A6 约束落库：Asset→Document 单列可空外键（一个 Asset 至多一个
Document）；多 Asset 可同 Content Identity；多 Asset 不必然同 Document
（内容相同不自动合并业务身份）；Document→多 Version 不变。

盘点表：`inventory_runs`（A5 扫描范围：根目录/规则版本/符号链接策略/
类型过滤/排除规则/起止/扫描器版本/期间变化数/双重完整性字段）、
`inventory_directory_status`、`inventory_errors`、`manifest_items`
（UNIQUE(run,path) 保证断点续扫不重复登记；DUPLICATE 必须
FULL_SHA256 的 DB CHECK）、`asset_state_events`（状态历史账本，与当前
状态账分开）。

回滚：`backend/db/migrations/003_asset_management_rollback.sql`
（只删 003 新建对象；回滚前备份；003 之后记录的盘点历史随之丢弃）。

## 对账（backend/app/assets.py）

- 状态互斥：单列 `current_state` + CHECK 枚举。恒等式：
  总数 = indexed + failed(含 inaccessible) + skipped + duplicate
  + pending(含未分类 discovered) + source_missing。
- B2 双重完整性独立统计：File Accounting（已发现文件全部有状态与
  去向，无未分类）与 Scan Scope（计划目录全部扫完、无失败/未完成、
  扫描期间无变化）；两者都满足才 `is_complete`。文件账平不证明目录
  账完整；期间变化 → `REQUIRES_RESCAN`，不宣布完整。
- 哈希纪律：size+mtime/抽样只作初筛（prescreen_key）；重复确认必须
  全量 SHA-256，应用层与 DB CHECK 双重拦截。

## 扫描器（backend/app/inventory_scan.py，只读）

```
python scripts/run_inventory.py --root D:\Archive --json-out report.json
python scripts/run_inventory.py --root <dir> --resume-run <run_id>
python scripts/run_inventory.py --root <dir> --follow-symlinks
python scripts/run_inventory.py --root <dir> --include-ext .docx,.pdf
```

- 只读：不改源文件、不入库 documents；只写资产/盘点表。
- 分类：路径+SHA 与 documents 一致 → INDEXED；全量 SHA 与本批已索引/
  先行条目一致 → DUPLICATE（canonical 优先已索引副本，post-pass
  纠正遍历顺序）；同路径内容变化 → PENDING + mismatch 标记；其余
  PENDING（未入库）；过滤 → SKIPPED；权限/消失 → INACCESSIBLE +
  error 记录；扫描中变化 → PENDING + REQUIRES_RESCAN。
- 异常：无权限目录、消失、软链/junction 循环（跟随模式检测祖先
  realpath；默认 record_only 记录 SKIPPED）、写入中文件，全部有
  `inventory_errors` 记录且阻断 COMPLETE。
- 断点续扫：同 run_id 重跑，已分类条目不重复登记不重复哈希。
- 移动/改名：内容身份唯一候选 + 旧路径已消失才推断同一资产，
  Location 历史保留；源消失仅在完整扫描且父目录 COMPLETE 时标记
  SOURCE_MISSING，不自动删知识。
- 与 documents 对账只报告：已入库/未入库/源缺失/同路径内容不一致。

## 测试

```
# 纯逻辑（无需 DB）
python -m unittest tests.test_assets
# DB 测试（scratch 库，库名须以 _test 结尾，schema.sql+003 已应用）
KNOWBASE_DB=postgresql://.../knowbase_m34_test KNOWBASE_ASSET_TEST_DB=1 \
  python -m unittest tests.test_assets tests.test_inventory_scan
# 合成压力（2000 文件多层目录，测完删临时树；拒绝非 _test 库）
KNOWBASE_DB=postgresql://.../knowbase_m34_test \
  python scripts/inventory_stress.py --files 2000
```

## 已知限制（实测）

- 逐文件多事务写入：2000 文件合成扫描约 268s（≈134ms/文件），
  归档目录 126 文件约 12–17s。小规模原型够用；十几万文件全量接入
  前必须批量写入/队列化（阶段 4–5 范围，§4.3 明确不做）。
- 权限异常用注入 scandir 构造验证；真实 ACL 拒绝未单独构造。
- 不做目录树前端、不自动入库、不自动合并重复业务身份。
