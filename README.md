# Hugging Face Optimum Accelerated Inference Pipeline

> Run hardware-accelerated model inference using the Optimum pipeline API with ONNX Runtime, OpenVINO, or Intel IPEX backends.

## Overview

### What is this?

This workflow provides a drop-in replacement for the standard `transformers.pipeline()` that routes model inference through a hardware-accelerated backend. Instead of running models with default PyTorch, it leverages optimized runtimes like ONNX Runtime, Intel OpenVINO, or Intel IPEX to deliver faster inference with the same familiar API.

### Why use this?

Running Hugging Face models in production or at scale requires performance beyond what vanilla PyTorch inference provides. Without this workflow, you would need to manually export models to ONNX or OpenVINO IR format, write backend-specific loading code, and handle format conversion yourself. This pipeline automates all of that: you specify a task and model, choose a backend (or let it auto-detect), and get an optimized inference pipeline ready to use.

### When to use this?

Use this workflow when you need faster inference from Hugging Face models and have access to one of the supported backends:

- **ONNX Runtime** -- best general-purpose acceleration on both CPU and GPU
- **OpenVINO** -- optimized for Intel CPUs, integrated GPUs, and VPUs
- **Intel IPEX** -- Intel-specific PyTorch extensions for CPU optimization

**Example use cases:**
- Deploying a sentiment analysis model in production with lower latency
- Running batch inference on thousands of documents using OpenVINO on Intel servers
- Benchmarking model performance across different acceleration backends
- Migrating existing `transformers.pipeline()` code to use hardware acceleration with minimal changes

---

## Quick Start

### Prerequisites

- Python 3.10+
- At least one accelerator backend installed (see below)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-optimum-accelerated-inference-pipeline.git
cd workflow-huggingface-optimum-accelerated-inference-pipeline
pip install -r requirements.txt
```

Install at least one accelerator backend:

```bash
# ONNX Runtime (CPU)
pip install optimum-onnx[onnxruntime]

# ONNX Runtime (GPU)
pip install optimum-onnx[onnxruntime-gpu]

# OpenVINO
pip install optimum-intel[openvino]

# Intel IPEX
pip install optimum-intel[ipex]
```

### Basic Usage

```bash
# Run with default config (auto-detects backend)
python scripts/run_inference.py --config config/default.yaml

# Specify backend and inputs explicitly
python scripts/run_inference.py \
  --task text-classification \
  --model distilbert-base-uncased-finetuned-sst-2-english \
  --accelerator ort \
  --input "This movie was fantastic!" "Terrible experience."

# Check which backends are installed
python scripts/check_backends.py
```

---

## Project Structure

```
workflow-huggingface-optimum-accelerated-inference-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                          # Pipeline configuration files
│   ├── default.yaml                 # Default config (auto-detect backend)
│   ├── onnxruntime.yaml             # ONNX Runtime-specific config
│   ├── openvino.yaml                # OpenVINO-specific config
│   └── ipex.yaml                    # Intel IPEX-specific config
├── src/                             # Source code
│   ├── __init__.py
│   ├── backends/                    # Backend detection and selection
│   │   ├── __init__.py
│   │   └── detector.py              # Checks installed backends, selects one
│   ├── inference/                   # Pipeline creation and execution
│   │   ├── __init__.py
│   │   ├── pipeline_factory.py      # Creates optimum.pipelines.pipeline()
│   │   └── runner.py                # Orchestrates the full workflow
│   └── utils/                       # Configuration and formatting helpers
│       ├── __init__.py
│       ├── config_loader.py         # YAML config loading and merging
│       └── formatting.py            # Result display formatting
├── scripts/                         # Entry points
│   ├── run_inference.py             # Main inference script
│   ├── check_backends.py            # Backend availability checker
│   └── benchmark.py                 # Inference throughput benchmarking
└── tests/                           # Unit tests
    ├── __init__.py
    ├── test_backend_detector.py
    ├── test_config_loader.py
    └── test_formatting.py
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around the inference pipeline lifecycle: backend detection (`src/backends/`), pipeline creation and execution (`src/inference/`), and supporting utilities (`src/utils/`). Configuration files are separated from code so users can create environment-specific configs without modifying source. Entry points in `scripts/` cover the primary use cases: running inference, checking backends, and benchmarking.

---

## Configuration

Configuration is provided via YAML files in `config/`. CLI arguments override config file values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `task` | Inference task (e.g. `text-classification`, `question-answering`, `text-generation`) | `text-classification` |
| `model` | Hugging Face model ID or local path | `distilbert-base-uncased-finetuned-sst-2-english` |
| `accelerator` | Backend: `ort`, `ov`, `ipex`, or `null` for auto-detect | `null` |
| `device` | Target device: `cpu`, `cuda`, `cuda:0`, etc. | `cpu` |
| `torch_dtype` | Precision: `auto`, `float32`, `float16`, `bfloat16` | `auto` |
| `use_fast` | Use fast tokenizer | `true` |
| `trust_remote_code` | Allow custom Hub model code | `false` |
| `inputs` | List of input strings for inference | *(see config files)* |

### Supported Tasks

The pipeline supports 30+ tasks including:
- **NLP:** `text-classification`, `token-classification`, `question-answering`, `fill-mask`, `summarization`, `translation`, `text-generation`, `text2text-generation`, `zero-shot-classification`, `feature-extraction`
- **Vision:** `image-classification`, `object-detection`, `image-segmentation`, `image-to-text`, `depth-estimation`, `zero-shot-image-classification`
- **Audio:** `audio-classification`, `automatic-speech-recognition`, `zero-shot-audio-classification`
- **Multimodal:** `visual-question-answering`, `document-question-answering`, `image-text-to-text`

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps internally:

1. **Backend Detection** -- Determines which accelerator to use. If `accelerator` is set, that backend is used. Otherwise, installed packages are checked in priority order: OpenVINO > ONNX Runtime > IPEX.

2. **Pipeline Configuration** -- Assembles the task, model, tokenizer, device, and dtype settings that mirror the standard `transformers.pipeline()` API.

3. **Backend-specific Pipeline Instantiation** -- Delegates to the backend's pipeline factory (`optimum.onnxruntime.pipeline` for ORT, `optimum.intel.pipeline` for OV/IPEX).

4. **Model Loading and Optimization** -- The backend loads or converts the model to its optimized format (ONNX, OpenVINO IR, or IPEX-optimized PyTorch) and applies graph optimizations.

5. **Inference Execution** -- Runs inference through the standard `Pipeline.__call__()` interface with hardware acceleration active.

### Using Specific Backends

```bash
# ONNX Runtime
python scripts/run_inference.py --config config/onnxruntime.yaml

# OpenVINO
python scripts/run_inference.py --config config/openvino.yaml

# Intel IPEX
python scripts/run_inference.py --config config/ipex.yaml
```

### Benchmarking

```bash
# Basic benchmark (50 runs)
python scripts/benchmark.py --config config/default.yaml

# Detailed benchmark
python scripts/benchmark.py \
  --task text-classification \
  --model distilbert-base-uncased-finetuned-sst-2-english \
  --accelerator ort \
  --num-runs 100 \
  --warmup-runs 10
```

### JSON Output

```bash
python scripts/run_inference.py --config config/default.yaml --output-format json
```

### Using from Python

```python
from src.inference import InferenceRunner

runner = InferenceRunner(
    task="text-classification",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    accelerator="ort",
    device="cpu",
)
runner.setup()
results = runner.run(["Great movie!", "Terrible acting."])
for result in results:
    print(result)
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Logging uses the standard `logging` module at INFO level for progress and DEBUG for details.

---

## References

- [Hugging Face Optimum](https://github.com/huggingface/optimum) -- Source repository for the Optimum library
- [Optimum Documentation](https://huggingface.co/docs/optimum) -- Official documentation
- [ONNX Runtime](https://onnxruntime.ai/) -- Microsoft's cross-platform inference engine
- [OpenVINO](https://docs.openvino.ai/) -- Intel's inference toolkit
- [Intel IPEX](https://github.com/intel/intel-extension-for-pytorch) -- Intel Extension for PyTorch

---

## License

This project is licensed under the Apache License 2.0. See the [Hugging Face Optimum repository](https://github.com/huggingface/optimum) for the original source license.
