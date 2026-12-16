# CAR-Voice-Bench

CAR-Voice-Bench 评测中文全双工车载语音助手，覆盖 300 条任务，包括行车安全、轮次管理、工具不可用、歧义澄清、简单操作与复杂流程。

评测中由一个语音用户模拟器与智能体交互，智能体通过工具操作模拟的车载环境。语音条件包括标准普通话、方言口音、背景噪声、打断与附和。

评测同时检查最终数据库状态（DB）、动作轨迹（Action）与自然语言回复（NL），并报告任务成功率与交互效率。NL 检查仅在任务要求时启用。

## 主要特点

- 300 条全双工任务，覆盖六大类，DB 与 Action 检查可确定性复现。
- 四种语音条件（干净/噪声 × 无口音/有口音），并包含打断与附和。
- 实时助手支持 OpenAI、Qwen、Doubao 与 `gpt-live`（WebRTC）。

## 评测结果

全部 300 条任务在四种噪声条件下的任务成功率（Reward，%）。`Accent` 中 No 为标准普通话，Yes 为方言口音；`On/Off` 控制是否启用 LLM 自主打断与附和。加粗为该行最高的点估计，含并列。

| 打断/附和 | 口音 | gpt-realtime-2.1 | gpt-live-1 | Seeduplex | qwen-audio-3.0-realtime-plus | gemini-3.8-live |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| On | No | 58.00 | **59.00** | 20.33 | 33.67 | 50.67 |
| On | Yes | **44.00** | **44.00** | 19.00 | 30.00 | 37.33 |
| On | 平均 | 51.00 | **51.50** | 19.67 | 31.83 | 44.00 |
| Off | No | 64.33 | **66.00** | 19.67 | 32.67 | 50.33 |
| Off | Yes | **47.00** | 46.67 | 22.00 | 34.33 | 36.00 |
| Off | 平均 | 55.67 | **56.33** | 20.83 | 33.50 | 43.17 |

所有条件都含噪声。25 条轮次管理任务在 On 与 Off 下均为脚本化。`gpt-live-1` 使用 `gpt-6-astra` 后端。

## 项目结构

```text
data/
├── tau2/
│   ├── domains/car_zh/     # 任务、策略、数据库、划分与语音配置
│   └── user_simulator/     # 模拟用户行为指南
└── voice/                  # 背景噪声与音效素材
src/
├── tau2/
│   ├── agent/              # 智能体接口与音频原生实现
│   ├── user/               # 用户模拟与脚本化打断
│   ├── orchestrator/       # 全双工交互调度与协调
│   ├── domains/            # 领域工具与状态模型
│   ├── environment/        # 模拟状态管理与工具执行
│   ├── evaluator/          # DB、Action 与 NL 评测
│   ├── metrics/            # 性能与交互指标
│   ├── voice/              # 语音服务、合成、转写与音频处理
│   ├── runner/             # 评测运行、批处理与检查点
│   ├── data_model/         # 任务、对话、音频与结果的共享数据结构
│   └── cli.py              # 命令行入口
└── experiments/tau_voice/  # 实验与可视化工具
tts.py                      # 自定义语音合成适配器
pyproject.toml              # 项目元数据与依赖
uv.lock                     # 锁定依赖版本
```

任务定义在 `tasks.json`，初始数据库在 `db.json`，交互规则在 `policy.md`。`tasks_voice*.json` 配置文件用于设置语音条件、自主打断与附和。

## 1. 环境准备

以下步骤安装运行环境、配置凭据，并跑 5 条任务验证服务连通性。

### 前置要求

| 项目 | 要求 |
| --- | --- |
| Python | 3.12（`>=3.12,<3.13`，语音处理依赖标准库 `audioop`） |
| 包管理器 | [uv](https://docs.astral.sh/uv/getting-started/installation/) |
| 系统音频依赖 | PortAudio 及对应平台的语音依赖 |
| 服务访问 | 被测助手、用户模拟器、用户侧 TTS 的凭据 |

### 安装

```bash
cd car-voice-benchmark
uv python install 3.12
uv sync --python 3.12 --locked --extra voice

export TAU2_DATA_DIR="$PWD/data"
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

uv run --no-sync tau2 check-data
uv run --no-sync tau2 --help
```

评测 `gpt-live` 时把 `--extra voice` 换成 `--extra live`，后者包含 WebRTC 传输依赖（`aiortc`、`av`）。

### 凭据

只配置实际要用的服务。默认的用户模拟器与 NL 评测使用 OpenAI 文本模型。

```bash
# OpenAI 文本模型与 OpenAI Realtime 助手
export OPENAI_API_KEY="<你的 OpenAI API Key>"
export OPENAI_API_BASE="https://api.openai.com/v1"
export OPENAI_REALTIME_BASE_URL="wss://api.openai.com/v1/realtime"

# Qwen Realtime 助手
export QWEN_API_KEY="<你的 Qwen API Key>"
export QWEN_REALTIME_BASE_URL="wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime"

# Doubao Realtime 助手
export DOUBAO_API_KEY="<你的 Doubao API Key>"
export DOUBAO_REALTIME_BASE_URL="wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue"
```

用户侧 TTS 使用 Volcengine 服务，需要在 `tts.py` 的 `X-Api-Key` 请求头中填入密钥。不要把真实凭据写进 README、提交记录或共享日志。

## 2. 快速评测

下面这条命令跑 5 条任务、1 次试验，助手为 OpenAI `gpt-realtime-2.1`，用户模拟器为 `gpt-5.2`：

```bash
uv run --no-sync tau2 run \
  --domain car_zh \
  --task-split-name all \
  --audio-native-provider openai \
  --audio-native-model gpt-realtime-2.1 \
  --user-llm gpt-5.2 \
  --speech-complexity noisy_no_accent \
  --num-trials 1 \
  --num-tasks 5 \
  --max-concurrency 1 \
  --hallucination-retries 0 \
  --save-to quickstart_openai_noisy_no_accent \
  --verbose-logs
```

结果写入 `$TAU2_DATA_DIR/simulations/quickstart_openai_noisy_no_accent/`。查看方式：

```bash
uv run --no-sync tau2 view
```

正式评测时提高 `--num-trials` 与任务数，并保证被比较系统的幻觉重试配置一致。

## 3. 数据集

任务数据发布在 Hugging Face（[hdghdaoghdh/car-voice-bench](https://huggingface.co/datasets/hdghdaoghdh/car-voice-bench)）。下载 `car_zh` 领域，并放到 `$TAU2_DATA_DIR/tau2/domains/` 下：

```bash
HF_DATASET_ID="hdghdaoghdh/car-voice-bench"

uvx --python 3.12 --from huggingface-hub hf download "$HF_DATASET_ID" \
  --repo-type dataset \
  --include "domains/car_zh/**" \
  --local-dir "$TAU2_DATA_DIR/tau2"
```

下载后文件位于 `$TAU2_DATA_DIR/tau2/domains/car_zh/`。

数据根目录下应包含 `tau2/domains/car_zh/`（以及 `voice/`，如果使用仓库内的噪声素材），并且需要可写，因为评测输出默认保存在其 `simulations/` 子目录。

### 任务类别

| 任务类别 | 任务划分 | 数量 |
| --- | --- | ---: |
| 行车安全 | `category_1_driving_safety` | 59 |
| 轮次管理 | `category_2_turn_management` | 25 |
| 工具不可用 | `category_3_tool_unavailable` | 60 |
| 隐式歧义与澄清 | `category_4_implicit_disambiguation_clarification` | 49 |
| 简单任务 | `category_5_simple_basic` | 22 |
| 复杂协同 | `category_6_complex` | 85 |
| 全部任务 | `all` | 300 |

必须显式传 `--task-split-name all` 或某个类别划分；CLI 默认的 `base` 在本数据集中不存在。

### 语音条件

| `--speech-complexity` | 语音条件 |
| --- | --- |
| `clean_no_accent` | 干净语音，无口音 |
| `clean_accent` | 干净语音，有口音 |
| `noisy_no_accent` | 背景噪声，无口音 |
| `noisy_accent` | 背景噪声，有口音 |

比较口音条件时保持噪声条件一致（`clean_no_accent` 对 `clean_accent`，`noisy_no_accent` 对 `noisy_accent`）。

### 数据来源与许可

`data/voice/` 下的背景噪声与音效素材来自 **τ-Voice**（<https://github.com/sierra-research/tau2-bench>），随 τ-Voice 以 MIT 许可分发；完整版权声明与许可文本见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。

## 4. 模型服务

| `--audio-native-provider` | 凭据 | 默认模型 | 端点覆盖 |
| --- | --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | `gpt-realtime-2.1` | `OPENAI_REALTIME_BASE_URL` |
| `qwen` | `QWEN_API_KEY` | `qwen-audio-3.0-realtime-plus` | `QWEN_REALTIME_BASE_URL` |
| `doubao` | `DOUBAO_API_KEY` | `1.2.6.1` | `DOUBAO_REALTIME_BASE_URL` |
| `gpt-live` | `OPENAI_API_KEY` | `gpt-live-1` | — |

`gpt-live` 必须显式指定后端模型：

```bash
uv run --no-sync tau2 run --domain car_zh \
  --audio-native-provider gpt-live \
  --audio-native-backend-model <backend-model> \
  --task-split-name all --num-tasks 5
```

无论被测助手是哪家，用户模拟器（`--user-llm`，默认 `gpt-5.2`）与 NL 评测都使用 OpenAI 文本模型。

## 许可协议

本项目有权授权的代码、数据集与其他项目产出，均以 **MIT 许可**发布，详见 [LICENSE](LICENSE)。

本项目包含或改编的 **CAR-Bench** 与 **τ-Voice / τ-Bench** 素材，其版权声明与完整 MIT 许可文本保存在 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)。再分发对应素材时请保留这些声明。

第三方数据、音频素材、模型、服务及其他材料仍受各自许可与条款约束；本项目的 MIT 许可不替代这些条款，也不授予本项目并不持有的权利。

## 致谢

感谢 **CAR-Bench** 与 **τ-Voice** 的作者与开源贡献者。本项目在其基础上构建，相关引用与许可文本见 `THIRD_PARTY_LICENSES.md`。