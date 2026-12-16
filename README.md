# CAR-Voice-Bench

[English](README.md) | [中文](README.zh-CN.md)

CAR-Voice-Bench evaluates Chinese full-duplex in-car voice assistants on 300 tasks covering driving safety, turn management, unavailable tools, disambiguation, simple operations, and complex workflows.

A voice-based user simulator interacts with an agent that operates a simulated vehicle environment through tools. Evaluation conditions include standard Mandarin, dialectal speech, background noise, interruptions, and backchannels.

The benchmark assesses final database states (DB), action traces (Action), and natural-language responses (NL), alongside task success and interaction efficiency. NL checks apply where required by the task.

## Highlights

- 300 full-duplex tasks across six categories, with deterministic DB and action checks.
- Four speech conditions (clean/noisy × no accent/accent), plus interruptions and backchannels.
- Realtime assistant providers: OpenAI, Qwen, Doubao, and `gpt-live` over WebRTC.

## Evaluation Results

Task success (Reward, %) on all 300 tasks under four noisy conditions. `Accent` No = standard Mandarin, Yes = dialectal speech; `On/Off` toggles LLM-driven interruptions and backchannels. Bold marks the best point estimate in each row, ties included.

| Interruptions / backchannels | Accent | gpt-realtime-2.1 | gpt-live-1 | Seeduplex | qwen-audio-3.0-realtime-plus | gemini-3.8-live |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| On | No | 58.00 | **59.00** | 20.33 | 33.67 | 50.67 |
| On | Yes | **44.00** | **44.00** | 19.00 | 30.00 | 37.33 |
| On | Average | 51.00 | **51.50** | 19.67 | 31.83 | 44.00 |
| Off | No | 64.33 | **66.00** | 19.67 | 32.67 | 50.33 |
| Off | Yes | **47.00** | 46.67 | 22.00 | 34.33 | 36.00 |
| Off | Average | 55.67 | **56.33** | 20.83 | 33.50 | 43.17 |

All conditions include noise. The 25 turn-management tasks remain scripted under both On and Off. `gpt-live-1` runs on the `gpt-6-astra` backend.

## Project structure

```text
data/
├── tau2/
│   ├── domains/car_zh/     # Tasks, policy, database, splits, and speech configurations
│   └── user_simulator/     # Guidelines for simulated user behavior
└── voice/                  # Background noise and sound-effect assets
src/
├── tau2/
│   ├── agent/              # Agent interfaces and audio-native agent implementation
│   ├── user/               # User simulation and scripted interruptions
│   ├── orchestrator/       # Full-duplex interaction scheduling and coordination
│   ├── domains/            # Domain-specific tools and state models
│   ├── environment/        # Simulated state management and tool execution
│   ├── evaluator/          # DB, Action, and NL evaluation
│   ├── metrics/            # Performance and interaction metrics
│   ├── voice/              # Speech providers, synthesis, transcription, and audio processing
│   ├── runner/             # Evaluation runs, batching, and checkpoints
│   ├── data_model/         # Shared task, dialogue, audio, and result schemas
│   └── cli.py              # Command-line entry point
└── experiments/tau_voice/  # Experiment and visualization utilities
tts.py                      # Custom speech synthesis adapter
pyproject.toml              # Project metadata and dependencies
uv.lock                     # Locked dependency versions
```

Task definitions are stored in `tasks.json`, with the initial database in `db.json` and interaction rules in `policy.md`. The `tasks_voice*.json` files configure speech conditions and autonomous user interruptions and backchannels.

## 1. Environment Setup

The steps below install the runtime, configure credentials, and run five tasks to verify service connectivity.

### Prerequisites

| Item | Requirement |
| --- | --- |
| Python | 3.12 (`>=3.12,<3.13`; voice processing depends on the stdlib `audioop` module) |
| Package manager | [uv](https://docs.astral.sh/uv/getting-started/installation/) |
| System audio dependencies | PortAudio and platform-specific voice dependencies |
| Service access | Credentials for the assistant provider, user simulator, and user-side TTS |

### Install

```bash
cd car-voice-benchmark
uv python install 3.12
uv sync --python 3.12 --locked --extra voice

export TAU2_DATA_DIR="$PWD/data"
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

uv run --no-sync tau2 check-data
uv run --no-sync tau2 --help
```

Use `--extra live` instead of `--extra voice` when you evaluate the `gpt-live` provider; it includes the WebRTC transport (`aiortc`, `av`).

### Credentials

Set only the providers you plan to run. The default user simulator and NL evaluator use OpenAI text models.

```bash
# OpenAI text models and the OpenAI Realtime assistant
export OPENAI_API_KEY="<your OpenAI API key>"
export OPENAI_API_BASE="https://api.openai.com/v1"
export OPENAI_REALTIME_BASE_URL="wss://api.openai.com/v1/realtime"

# Qwen Realtime assistant
export QWEN_API_KEY="<your Qwen API key>"
export QWEN_REALTIME_BASE_URL="wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime"

# Doubao Realtime assistant
export DOUBAO_API_KEY="<your Doubao API key>"
export DOUBAO_REALTIME_BASE_URL="wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue"
```

User-side TTS uses the Volcengine service: fill in the `X-Api-Key` request header in `tts.py`. Never commit real credentials or paste them into logs and issues.

## 2. Quick Evaluation

This runs five tasks with one trial, OpenAI `gpt-realtime-2.1` as the assistant, and `gpt-5.2` as the user simulator:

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

Results are written to `$TAU2_DATA_DIR/simulations/quickstart_openai_noisy_no_accent/`. Browse them with:

```bash
uv run --no-sync tau2 view
```

For a formal run, raise `--num-trials` and the task count, and keep the hallucination-retry configuration identical across compared systems.

## 3. Dataset

The task data is published on Hugging Face ([hdghdaoghdh/car-voice-bench](https://huggingface.co/datasets/hdghdaoghdh/car-voice-bench)). Download the `car_zh` domain and place it under `$TAU2_DATA_DIR/tau2/domains/`:

```bash
HF_DATASET_ID="hdghdaoghdh/car-voice-bench"

uvx --python 3.12 --from huggingface-hub hf download "$HF_DATASET_ID" \
  --repo-type dataset \
  --include "domains/car_zh/**" \
  --local-dir "$TAU2_DATA_DIR/tau2"
```

The files are written to `$TAU2_DATA_DIR/tau2/domains/car_zh/`.

The data root should contain `tau2/domains/car_zh/` (and `voice/` if you use the bundled noise assets), and must be writable because evaluation outputs go to its `simulations/` subdirectory.

`data/voice/` holds background-noise and sound-effect WAV files taken from **τ-Voice**; the MIT notice is reproduced in `THIRD_PARTY_LICENSES.md`.

### Task categories

| Task category | Task split | Tasks |
| --- | --- | ---: |
| Driving safety | `category_1_driving_safety` | 59 |
| Turn management | `category_2_turn_management` | 25 |
| Unavailable tools | `category_3_tool_unavailable` | 60 |
| Implicit disambiguation and clarification | `category_4_implicit_disambiguation_clarification` | 49 |
| Simple tasks | `category_5_simple_basic` | 22 |
| Complex coordination | `category_6_complex` | 85 |
| All tasks | `all` | 300 |

Always pass `--task-split-name all` or a category split; the CLI default `base` is not defined in this dataset.

### Speech conditions

| `--speech-complexity` | Speech condition |
| --- | --- |
| `clean_no_accent` | Clean speech, no accent |
| `clean_accent` | Clean speech, with an accent |
| `noisy_no_accent` | Background noise, no accent |
| `noisy_accent` | Background noise, with an accent |

Compare accent conditions with the noise condition fixed (`clean_no_accent` vs `clean_accent`, `noisy_no_accent` vs `noisy_accent`).

## 4. Model Providers

| `--audio-native-provider` | Credential | Default model | Endpoint override |
| --- | --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | `gpt-realtime-2.1` | `OPENAI_REALTIME_BASE_URL` |
| `qwen` | `QWEN_API_KEY` | `qwen-audio-3.0-realtime-plus` | `QWEN_REALTIME_BASE_URL` |
| `doubao` | `DOUBAO_API_KEY` | `1.2.6.1` | `DOUBAO_REALTIME_BASE_URL` |
| `gpt-live` | `OPENAI_API_KEY` | `gpt-live-1` | — |

`gpt-live` additionally requires an explicit backend model:

```bash
uv run --no-sync tau2 run --domain car_zh \
  --audio-native-provider gpt-live \
  --audio-native-backend-model <backend-model> \
  --task-split-name all --num-tasks 5
```

The user simulator (`--user-llm`, default `gpt-5.2`) and the NL evaluator use OpenAI text models regardless of the assistant provider.

## License

The project's code, datasets, and other project-produced data resources that the project is authorized to license are released under the **MIT License**; see [LICENSE](LICENSE).

Copyright notices and complete MIT license texts for incorporated or adapted **CAR-Bench** and **τ-Voice / τ-Bench** material are preserved in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Retain those notices when redistributing the corresponding material.

Third-party data, audio assets, models, services, and other materials remain subject to their respective licenses and terms. This project's MIT license does not replace those terms or grant rights the project does not hold.

## Acknowledgements and References

We thank the authors and open-source contributors of **CAR-Bench** and **τ-Voice**. This project builds on and cites the following work; see `THIRD_PARTY_LICENSES.md` for the upstream license texts.