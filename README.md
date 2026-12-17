# KnowBase（原 PKI）— 个人知识基础设施

> 项目改名：PKI → KnowBase，避免与“公钥基础设施（Public Key Infrastructure）”混淆。

## 当前进度

| 阶段 | 状态 | 说明 |
|---|---|---|
| 设计评审 | ✅ 完成 | 发现命名冲突、Windows 10 LTSC 与 Docker Desktop 不兼容、无 GPU、E: 盘不存在等问题 |
| M0 数据盘点工具 | ✅ 完成 | `scripts/inventory.py`：只读扫描、流式 SHA256、签名识别、重复/版本检测、CSV/HTML/JSON 报告；自检通过 |
| M0 实际档案盘点 | ⏸ 待档案接入 | D 盘目前无任何文档（仅 OS/VM 文件）；需先确定档案位置 |
| M1 基础设施 | ✅ 完成 | WSL2 Ubuntu 24.04 + 原生 Docker Engine 29.10.2；PostgreSQL 18.7 + Qdrant v1.20.4 均健康 |
| M1 冷启动/重启 | ✅ 通过 | WSL shutdown 后 dockerd + compose 可恢复；`restart: unless-stopped` |
| M2–M4 闭环 | ✅ 跑通 | DOCX 解析→PG/Qdrant→BGE-M3+Reranker 混合检索→可配置 LLM 网关→Web UI；两样本已入库（206 向量） |
| M5 全量导入 | ⏸ 待扩展 | 当前仅 DOCX 解析；PDF/Excel/PPT/Email 解析器待后续实现 |

## 关键决策与环境事实

- **操作系统**：Windows 10 企业版 LTSC 2021（build 19044）。Docker Desktop 4.49+ 已停止支持 19044，且要求 22H2/19045。因此改用 **WSL2 内原生 Docker Engine**（开源、无许可限制、无 OS 版本阻断）。
- **硬件**：i7-6700T（4C8T）、16GB RAM、HD Graphics 530 核显（~2GB 共享显存）、两块 SATA SSD（C: 238GB/剩 110GB，D: 447GB/剩 352GB）。无独显 → 本地 LLM 不可行，问答以云端模型为主（L3 敏感文档走本地检索/小模型）。
- **原始档案**：D 盘当前为空；计划 `D:\KnowBaseArchive`。数据源以逻辑名绑定，路径可变、身份不变。
- **版本核对**：设计文档中多数版本在本环境实际可用——PG 18.7、Qdrant v1.20.4、Docker 29.10.2 均已验证运行。FastAPI/LiteLLM/Tika 等使用前仍需按实际安装核对。
- **PG18 注意**：镜像要求卷挂在 `/var/lib/postgresql`（而非 `/var/lib/postgresql/data`），compose 已按此修正。

## 使用说明

### 启动服务
```bat
knowbase\deploy\startup.bat
```
（可把快捷方式放入 `shell:startup` 实现登录自启；或手动执行）

### 服务地址（仅绑定 127.0.0.1）
- PostgreSQL: `127.0.0.1:5432`（库 knowbase / 用户 knowbase）
- Qdrant: `http://127.0.0.1:6333`（Dashboard: `/dashboard`）

### 数据盘点（M0）
```bat
python knowbase\scripts\inventory.py --root "D:\KnowBaseArchive" --config knowbase\config\project.yaml --out knowbase\reports\inventory
```
产物：`inventory.csv`（明细+SHA256）、`inventory.html`（汇总）、`inventory_summary.json`。
自检：`python knowbase\scripts\selftest.py`

### 关键文件
- `config/project.yaml` — 配置与数据源定义
- `scripts/inventory.py` + `scripts/mini_yaml.py` — M0 盘点工具（零外部依赖）
- `deploy/docker-compose.yml` — PG + Qdrant 编排
- `deploy/wsl_setup.sh` / `fix.sh` — 一次性安装与修复脚本（含日志）
- `deploy/start_services.sh` + `startup.bat` — 开机/登录后恢复

## 启动方式（重要）

### 推荐：一键启动
双击 **`knowbase\start_all.bat`**（或放入 `shell:startup` 实现登录自启）。它会依次：
1. 在 WSL 启动 dockerd + PostgreSQL/Qdrant
2. 新窗口启动 API
3. 最小化窗口启动 Web UI

访问 **http://127.0.0.1:8080**；保留 "KnowBase API" 窗口不关。

### 单独启动 API
双击 `knowbase\start_backend.bat`，或在 PowerShell / CMD 中执行：
```bat
wsl -d Ubuntu -u root -- sh /path/to/KnowBase/knowbase/deploy/run_api.sh
```
该命令会前台阻塞并显示 uvicorn 日志，属正常现象（Ctrl+C 停止）。

> ⚠️ **不要在 Windows 侧直接跑 `python -m uvicorn ...`**：那样 `127.0.0.1:5432/6333` 解析不到 WSL 容器端口，API 虽能响应但 `health` 会显示 `postgres:false, qdrant:false`，检索与问答全部失效。`run_api.sh` 在 WSL 内通过 Windows Python 互操作启动，正是为避免这个问题。

### 验证
`http://127.0.0.1:8000/api/v1/health` 应返回 `"postgres":true,"qdrant":true`。

## 端到端闭环（V1 已跑通）

4. 验证问题：
   - “示例数据中心的服务器部署在哪里？” → 命中“零境外数据传输”段落（语义检索）
   - “哪些客户的授权在 2025 年到期？” → 命中 `A1:F48` 客户授权表（结构化表格精确查询）

### 模型配置
- 默认 `mock`（离线联调，不调用真实模型）。
- UI“模型配置”页内置：DeepSeek、腾讯混元 Hy、**NVIDIA NIM**（`https://integrate.api.nvidia.com/v1`）、自定义 OpenAI 兼容端点。填入 Base URL / API Key / 模型名后，先点 **“测试连接”** 真实发一次最小请求验证，再点“保存并启用”。密钥写入 `backend/config/models.yaml`，请自行保管。
- NVIDIA NIM 是推理模型（你当前用 `nvidia/nemotron-3-ultra-550b-a55b`），网关已适配 `reasoning_content`（content 为空时回退）、自动重试与 `max_tokens` 放大；测试接口已实测返回“正常”。若仍报 400，多为模型名/额度问题，可在 UI 换成如 `meta/llama-3.3-70b-instruct`。
- 若出现 401：多为 API Key 填错或失效（DeepSeek key 以 `sk-` 开头）。可切回 mock 验证链路。
- 配置类型已修复：改用 PyYAML 解析并在边界强制转换数值，`temperature` / `max_tokens` / `timeout` 不会再把字符串传给模型 API（此前的 422 `temperature: invalid type: string` 已修复，经真实 DeepSeek 端到端验证）。
- Embedding = `BAAI/bge-m3`，Reranker = `BAAI/bge-reranker-v2-m3`，本地 CPU 运行（首次自动下载）。

### 进度显示
问答使用 SSE 流式接口 `/api/v1/chat/stream`，界面依次显示：分析策略 → 混合检索 → 整理证据（显示命中数）→ 调用模型生成 → 完成。不会再出现“点了没反应”的情况。

### 添加文档（状态扫描 + 批量添加，支持子目录）
- 文档库页点“管理文档（扫描归档区）” → 列出归档区**全部 DOCX**，每个文件明确标记：
  - 🟢 **已入库**（可检索）｜🔵 **未入库**（点“加入”或“批量添加全部未入库”）｜🟡 **待OCR**（无文本的图形文档）
- 支持任意层级子目录（如 `项目A/方案.docx`），路径显示在文件名下方。
- API：`POST /api/v1/documents/add`，body `{"relative_path":"项目A/方案.docx"}`；`GET /api/v1/documents/status` 返回全量状态对比。当前仅支持 DOCX。
- **“添加了却检索不到”的原因**：纯图形文档（如内嵌 Visio 的 `MAS 清除流程.docx`，正文无任何 w:t 文字）无法被文本检索命中，现已明确标记“待OCR”，不再静默失败。有文字的文档入库后检索正常。

### 历史记录
- 左侧“历史记录”页列出全部问答（问题、模型、证据数、时间），点任一条查看完整回答与证据；可清空。

### 检索质量与跨文档准确性

V1 曾出现“新增文档垄断 Top-10、其他文档证据被挤出”的问题。已按以下原则修复：

1. **中文 BM25 可用**：`search_text` 由 jieba 词 + **汉字二元组**构成（`retrieval/text_utils.py`），查询侧构造 **OR tsquery** 并过滤单字停用词；`plainto_tsquery` 的 AND 语义此前对中文几乎零召回。
2. **多样性约束只作用在最终选择**：早期在候选通道上做每文档上限会直接丢掉正确答案（实测 gold 从 10/11 掉到 4/11），现改为融合全量候选池。
3. **候选池按文档均衡**（`pool_per_doc`）＋ **最终 MMR 式重排**（`max_per_doc_final`），保证多路证据与跨文档覆盖。
4. **表格查询加门禁**：需同时命中数字/日期与表格类关键词，避免普通问题被表格结果污染。
5. **重排限长** `max_length=512`（BGE-M3 reranker 默认 8192），CPU 延迟从 30–80s 降至典型 25–35s，且不损失质量。

回归评测集 `tests/eval_retrieval.py`（8 个人工标注问题，含 1 个跨文档问题）：
```
TOTAL gold matched: 11 / 11
TOTAL multi-doc cases fully covered: 1 / 1
RESULT: PASS
```
优化前基线为 **6/11、跨文档 0/1**。运行：`knowbase\deploy\run_eval.sh`（在 WSL 内）。

## 已知限制与下一步

- 当前仅实现 DOCX 解析器；PDF / Excel / PPT / Email / 图片解析器待 M2 扩展。
- 网页与 API 绑定本机；服务重启后需重新运行启动脚本。
- 下一步：按真实档案盘点结果扩展其他格式解析器，再逐步全量导入。
