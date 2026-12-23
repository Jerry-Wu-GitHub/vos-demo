# VOS Demo

用于演示小组对 SAM 2.1 所做记忆优化方案的视频目标分割（VOS）演示系统。后端为 Python FastAPI + WebSocket，前端为 Vue 3 + Vite。

## 功能

- 拖拽上传视频；前端按设定帧率抽帧（默认 6 fps），并在原分辨率较大时降采样后逐帧发送给后端。
- 设置面板支持调整发送帧率、发送分辨率与领先帧数；修改后立即作用于当前会话，帧率变化仅影响后续尚未发送/推理的部分，已推理结果保留不重算。
- 基模选择：`SAM2.1-Tiny`、`SAM2.1-Small`、`SAM2.1-Base`、`SAM2.1-Large`、`SAM2.1-Large + RCMS`、`SAM3`。
- 优化方案选择（与最新论文命名统一）：
  - `Baseline`
  - `Lite`
  - `Coverage`
  - `Coverage + EMP`
  - `Full`
- 首帧提示支持：点、框、分割掩码、自然语言。
- 后端统一使用 SAM3 完成首帧分割；用户可擦除/添加掩码，确认后按所选模型和方案逐帧推理并实时回传掩码。
- 前端按领先帧数限流推送后续帧（默认 3 帧）：后端返回第 `t` 帧后，前端最多发送到第 `t + lead` 帧。
- 推理完成后可拖动进度条或播放回放，视频保持原分辨率显示；进度条旁同时显示当前帧编号与时间。
- 支持复用同一个已确认首帧掩码对比不同基模/优化方案：推理中或完成后修改基模或优化方案，可直接点击“用相同首帧掩码重新推理”新开会话重跑。
- 整个视频推理完成后可下载 Codabench 同格式的索引 PNG 掩码压缩包（按视频名建顶层目录、原始分辨率、00000.png 起命名），或打开设置窗口按指定帧率和分辨率导出带掩码视频。
- 模型空闲释放：某个模型完成推理后若 `MODEL_IDLE_TIMEOUT_SECONDS`（默认 180 秒，即 3 分钟）内不再推理，则卸载该模型并释放显存。

## 目录结构

```text
backend/
  main.py                 后端启动入口
  requirements.txt
  .env.example            环境变量示例
  run.sh
  app/
    __init__.py           FastAPI 应用与 REST 路由
    config.py             配置
    constants.py          模型与方案标签
    schemas.py            REST 响应 Schema
    model_manager.py      模型懒加载、GPU 串行访问与空闲释放
    first_frame.py        SAM3 首帧分割（点/框/掩码/自然语言）
    protocol.py           二进制消息封包
    websocket/
      outbox.py           线程安全的消息发送队列
      session.py          WebSocket 会话状态与消息分发
      workers.py          首帧分割与逐帧推理工作线程
      server.py           WebSocket 入口
    sam/
      engine.py           流式推理引擎与各优化方案
      bank.py             Bank 记忆策略（含 Lite / RCMS）
      memory.py           Coverage / Coverage + EMP / Full
      signals.py          物体描述符与质量信号
      stream.py           帧缓存、懒加载与 SAM2/SAM3 状态初始化
  vendor/
    sam3/                 SAM3 模型源码（不含权重）
frontend/
  src/                    Vue 3 前端源码
    components/           设置与导出弹窗组件
    composables/          页面状态、画布、播放、通信与导出逻辑
    lib/                  协议、抽帧、导出与 WebM 修复工具
    styles/               拆分后的样式表
  dist/                   构建产物
  package.json
  vite.config.js
```

## 后端配置与启动

1. 安装依赖（运行环境需已有 PyTorch 与 CUDA）：

   ```bash
   cd backend
   python3 -m pip install -r requirements.txt
   ```

2. 准备模型与代码路径：

   - 将官方 SAM 2 代码目录（包含 `sam2/` 包）配置为 `SAM2_CODE_DIR`。
   - 将 SAM2.1 Tiny/Base/Small/Large、RCMS 权重与 SAM3 权重路径写入 `backend/.env`（参考 `backend/.env.example`）。
   - 项目已内置 `backend/vendor/sam3`，运行时自动加入 `sys.path`。

3. 启动：

   ```bash
   cd backend
   python3 main.py
   # 或
   bash run.sh
   ```

   默认监听 `0.0.0.0:2026`，可通过环境变量 `HOST`、`PORT` 修改。

## 前端构建

```bash
cd frontend
npm install
npm run build
```

构建产物输出到 `frontend/dist`，由后端在根路径 `/` 静态托管。开发时可运行 `npm run dev`，Vite 会把 `/api` 与 `/ws` 代理到本地 2026 端口。

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | 后端监听地址 |
| `PORT` | `2026` | 后端监听端口 |
| `MODEL_IDLE_TIMEOUT_SECONDS` | `180` | 模型空闲释放时间（秒，默认 3 分钟） |
| `SESSION_DIR` | 系统临时目录下 `vos-demo-sessions` | 会话帧缓存目录 |
| `SAM2_CODE_DIR` | 无 | 官方 SAM 2 源码根目录 |
| `SAM2_TINY_CONFIG` | `configs/sam2.1/sam2.1_hiera_t.yaml` | Tiny 配置 |
| `SAM2_TINY_CKPT` | 无 | Tiny 权重 |
| `SAM2_BASE_CONFIG` | `configs/sam2.1/sam2.1_hiera_b+.yaml` | Base 配置 |
| `SAM2_BASE_CKPT` | 无 | Base 权重 |
| `SAM2_SMALL_CONFIG` | `configs/sam2.1/sam2.1_hiera_s.yaml` | Small 配置 |
| `SAM2_SMALL_CKPT` | 无 | Small 权重 |
| `SAM2_LARGE_CONFIG` | `configs/sam2.1/sam2.1_hiera_l.yaml` | Large 配置 |
| `SAM2_LARGE_CKPT` | 无 | Large 权重 |
| `SAM2_RCMS_CONFIG` | `configs/sam2.1/sam2.1_hiera_l.yaml` | RCMS 基模配置 |
| `SAM2_RCMS_CKPT` | 无 | RCMS 权重 |
| `SAM2_RCMS_PROMOTE` | `4` | RCMS 消失时提升的历史帧数量 |
| `SAM2_RCMS_QUALITY_THRESHOLD` | `0.6` | RCMS 提升帧质量阈值 |
| `SAM3_CKPT` | 无 | SAM3 权重 |
| `SAM3_CODE_DIR` | `backend/vendor` | SAM3 源码目录 |

## 模型与方案说明

- `Baseline`：
  - SAM2.1 Tiny/Base/Small/Large 使用原生记忆读取策略；
  - `SAM2.1-Large + RCMS` 在 native 读取基础上启用 RCMS 消失检测与高质量历史帧提升（默认最多 4 帧、质量阈值 0.6）；
  - SAM3 使用官方内置记忆选择传播。
- `Lite`：最近 3 帧 + 外观历史库最近保留的 3 帧（Appearance）。
- `Coverage`：覆盖多样性归档 + 最近 3 帧。
- `Coverage + EMP`：覆盖归档 + 风险过滤与事件边界保护。
- `Full`：事件边界保护 + 外观/覆盖均值归档（Hybrid + EMP）。

## WebSocket 协议简述

- 连接：`/ws`
- 控制消息使用 JSON 文本；视频帧与掩码使用二进制封包：`4 字节大端 JSON 头长度 + JSON 头 + 二进制负载`。
- 客户端 -> 服务端：
  - `first_frame`：首帧图像与元数据（`width`、`height`、`total_frames`、`fps`）。
  - `frame`：后续帧（`index` + JPEG 负载）。
  - `start`：所选基模、优化方案与首帧提示（点/框/文本/掩码 base64）。
  - `confirm_mask`：用户确认后的首帧掩码 PNG。
- 服务端 -> 客户端：
  - `session_ready`、`status`、`warmup_complete`、`done`、`error` 等 JSON 消息。
  - `first_mask`：SAM3 首帧预测掩码 PNG。
  - `mask`：每帧预测掩码（灰度索引 PNG，负载为掩码图像）。
