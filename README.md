# 林晚 · AI 女友陪伴数字人 (`companion-demo`)

一个以 **「双前端 + 原版 `AgentRunner` 单一控制面 + 三层记忆体系」** 构建的 AI 陪伴数字人 Web 应用。陪伴端还原手机微信式自然多气泡聊天、双向语音对话与生活照/短视频互动；管理与观测后台集中提供 5 类 AI 服务可视化配置、三层记忆工作台（超长会话压缩 + 个人 Wiki 记忆库 + 女友预设 QA+Meta 知识库）与原生 JSONL 运行观测瀑布。

## 快速开始（本机免登录）

本机运行无需任何外部账号登录；所有 AI 服务密钥均通过后台设置界面可视化配置并仅保存在本机 `.data/settings.json`（已被 `.gitignore` 忽略，仓库零硬编码密钥）。

### 方式一：本地开发启动（Node.js 20+ / pnpm / Python 3.11+ / uv）

```bash
make setup
make dev
```

### 方式二：Docker Compose 一键启动

```bash
docker compose up -d --build
```

启动后在浏览器访问：
- **后台设置与 Harness 观测台 (`Admin`)**：[http://127.0.0.1:5203](http://127.0.0.1:5203)（首次使用先在 `AI 服务设置` 填入大模型 API Key；语音支持火山豆包流式 ASR/TTS、OpenAI 兼容接口或免密钥浏览器 `Web Speech` / 神经网络体验女声）
- **陪伴对话前端 (`Web`)**：[http://127.0.0.1:5202](http://127.0.0.1:5202)
- **后端健康检查**：[http://127.0.0.1:8202/api/health](http://127.0.0.1:8202/api/health)

---

## 5 分钟核心能力验收路径

| 验收维度 | 操作与预期表现 |
| --- | --- |
| **1. 真人手机聊天感** | 发送日常消息，林晚以口语化 `1~3` 条短气泡错落弹出回复，无 AI 客服腔或列表说教。 |
| **2. 持久记忆与矛盾覆盖** | 发送「我不吃香菜，下周三有个重要面试，家里养了只猫叫年糕」，自动写入 `.data/wiki/`（刷新或重启仍在，右上角爱心可打开「林晚的小记事本」查看）；先说住北京再说搬到上海，自动以新信息覆盖并记录变更前摘要。 |
| **3. 跨日到期主动关怀** | 在 `5203` 后台「人设与时间模拟」点击 **模拟推进 +7 天** 后切回 `5202` 聊天页，林晚自动主动提起并关心面试结果。 |
| **4. 双向语音与接收模式** | 支持 **点击录音** 与 **按住说话**（含握手前音频缓冲防首字丢失），顶部可切换 **文字 / 语音 / 全部** 三档接收方式。 |
| **5. 照片与短视频互动** | 说「发张照片看看 / 拍个短视频」或聊到「加班好饿没吃晚饭」，经工具读取校验后自然发出生活照或短视频；用户发照片给她也会归档进记忆 `media_links`，后续聊起可原图发回。 |
| **6. 全服务配置与优雅降级** | `5203` 后台独立配置并自检 **LLM / ASR / TTS / 图像生成 / 视频生成** 5 类服务；未配生图/生视频时预设相册与文字语音正常可用，指定「现画/现拍新画面」时给出清晰友好提示。 |

---

## 架构与三层记忆设计

```mermaid
flowchart TB
    User["陪伴前端 (:5202)<br/>文字 / 语音 / 发图发视频"] --> Router["双路热词预检器 (Hotword Router)"]

    subgraph Memory3["三层记忆体系 (Admin :5203 全可见可编辑)"]
        direction LR
        L1["第 1 层 · 超长会话记忆 (Session)<br/>完整 conversation_context 持久化<br/>ContextCompaction 自动/手动五标题摘要"]
        L2["第 2 层 · 个人 Wiki 记忆库 (.data/wiki/)<br/>hot.md + index.md 注入 &lt;wiki_memory_context&gt;<br/>节点含动态 hotwords + 历史图/视频 media_links"]
        L3["第 3 层 · 女友预设大脑知识库 (SQLite QA+Meta)<br/>预设生活记忆 Q&A + 触发热词<br/>meta 绑定专属照片 / 短视频 / 语音"]
    end

    Router -->|"路线 A (优先): 个人 Wiki 热词线索"| Runner
    Router -->|"路线 B (次优): 女友预设 QA 热词候选"| Runner

    L1 & L2 & L3 <--> Runner["单一主控制面 AgentRunner.run<br/>Tools: wiki_search/read/upsert/forget · kb_qa_search/read · generate_live_media<br/>Child SingleAgent: context_compactor + bubble_expression_editor<br/>Observability: runs/items/*.jsonl + runs/observations/*.jsonl"]
    Runner --> Reply["1~3 条自然口语气泡 + 已校验媒体 / 匹配女声语音"]
```

---

## 回归测试与目录结构

```bash
make check
```

执行 TypeScript 类型检查、双前端生产构建与离线自动化回归测试套件（覆盖三层记忆读写与矛盾覆盖、双路热词分级触发、会话边界压缩、火山 SAUC 二进制帧与 STS 临时令牌回退、子路径与受控预览门禁，以及全仓零硬编码密钥扫描）。

| 路径 | 职责 |
| --- | --- |
| `web/` | 手机微信风陪伴对话前端（多气泡流、双向语音、图片/视频归档、小记事本）。 |
| `admin/` | 后台工作台（`RunWorkbench` JSONL 运行观测、三层记忆管理、5 项 AI 服务配置、时间推进验收）。 |
| `src/agent_harness/` | 通用轻量 Agent Harness 内核（`AgentRunner` 工具循环、上下文压缩钩子、JSONL 账本与观测器）。 |
| `src/companion_app/` | FastAPI 服务端、三层记忆引擎（`wiki_memory.py` / `compaction.py` / `database.py`）、语音与多模态适配器。 |
| `tests/` | 零外部网络依赖的端到端契约与安全扫描单测。 |
