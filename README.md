# RAMGPT Toolchain

**Build. Evaluate. Optimize. Share the results.**

A unified CLI for local LLM engineering. Connect existing model tools, run native evaluations, find configurations that meet your resource limits, and export portable model summaries.

## Install

Linux and Python 3.12 or newer. Download the wheel from [GitHub Releases](https://github.com/bettercallcaleb/ramgpt-toolchain/releases), or install from the source checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[all]'
ramgpt doctor --gpu
```

For offline model registration and passport inspection, the core package has no third-party Python dependencies. GPU measurement requires the GPU extra; fidelity analysis requires NumPy. Native tools and models are installed separately.

## Start with a model

```bash
ramgpt register /path/to/model.gguf
ramgpt model-info
ramgpt passport /path/to/model.gguf --out model.passport.json
ramgpt passport-verify model.passport.json --model /path/to/model.gguf
```

A newly registered model has an identity, not evaluation results.

## Connect your tools

```bash
ramgpt init --root /path/to/local/tools --out tools.json
export RAMGPT_TOOLS_CONFIG="$PWD/tools.json"
ramgpt tools
```

Review the paths before use. Resolve ambiguous matches with `--set tool.field=PATH` and a new output file, or edit a copy of [tools.example.json](tools.example.json). Discovery does not download, install or execute the tools. Set `--tools-config` to override the environment.

## Build and run

GGUF with Q4Fit and llama.cpp:

```bash
ramgpt build original-f16.gguf --out output/model.gguf --execute
ramgpt runtime-spec output/model.gguf --gpu-uuid GPU_UUID --out runtime --execute
ramgpt run output/model.gguf --spec runtime/spec.json --seed 931 --budgets 256 --out measurement --max-requests 9 --max-completion-tokens 2112
ramgpt run MEASUREMENT_PLAN_ID --execute
```

Replace GPU_UUID with the selected GPU UUID from `nvidia-smi -L`, and MEASUREMENT_PLAN_ID with the ID returned by preparation. Configure `llama-autotune.runtime` and `budgetfit.evaluator` first. The template capture loads the model but generates no completions; the measurement plan binds the task and smoke request caps. The strict literal smoke must pass before the workload runs.

EXL3 with the official ExLlamaV3 converter:

```bash
ramgpt build /path/to/local-source --out output/exl3 --gpu-uuid GPU_UUID --bits 4 --execute
ramgpt run output/exl3/artifact --dataset measurement/tasks.json --gpu-uuid GPU_UUID --out exl3-eval --budgets 256 --max-requests 8 --max-completion-tokens 2048 --execute
```

The source must be a local unquantized safetensors model directory. Configure First Mover's native manifest script, ExLlamaV3 checkout and a working Python environment. The initial EXL3 generation adapter supports Qwen3 chat templates only. Use the same dataset and native scoring settings for comparisons. This does not convert a safetensors source to GGUF automatically.

## Paired capability evaluation (HereticBench v1.1 candidate)

Configure `hereticbench.native` with the updated HereticBench checkout. Start a local OpenAI-compatible server for the base artifact. The toolchain does not start or download models in this path.

```bash
ramgpt heretic-run --suite long-context --label base --out context-base --max-requests 12 --max-tokens 128 --execute
```

Stop that server and start the variant with matching settings, then:

```bash
ramgpt heretic-run --suite long-context --label variant --out context-variant --max-requests 12 --max-tokens 128 --execute
ramgpt heretic-compare --base context-base --variant context-variant
ramgpt tool-reports --tool hereticbench
```

Without `--execute`, the command only plans. The deterministic scored suites are `retention`, `epistemic` and `long-context`. Additional observation suites are described below. Use the same request cap, reasoning effort, output budget and dataset in both arms. The native runner and grader are reused; deterministic comparisons archive independently regraded evidence and paired statistics. This is a user-managed endpoint comparison, not verified model lineage, a managed GPU lease, or a causal ablation.

## Managed local capability comparison

Configure the native HereticBench checkout and a compatible llama-server, or supply their paths explicitly. Existing local single-file GGUF artifacts are registered and fingerprinted by the CLI. No model downloads, conversion, or modification occur.

```bash
ramgpt capability-pair --native /path/to/HereticBench --runtime /path/to/llama-server \
  --base /path/to/a.gguf --variant /path/to/b.gguf --gpu-uuid GPU_UUID \
  --out evaluation --context 65536 --max-tokens 1024 \
  --max-requests 504 --max-completion-tokens 516096
```

Add `--execute` to authorize model loading and requests. The default normal-capability workload covers 120 retention/instruction cases, 120 epistemic cases and 12 synthetic long-context cases per arm. Use `--suites` to select a subset and `--limit-per-suite` for a prefix pilot. The latter is not a representative sample. Caps apply to each invocation, including explicit retries. The context and output budget must fit both models and the selected GPU; truncation is reported, not silently treated as successful reasoning.

Before issuing any completion, both models are loaded in turn for a token-only preflight. The CLI uses the server's reported slot capacity, renders every selected native prompt with the selected reasoning settings, and tokenizes it. If either model cannot fit a prompt plus the output budget, the whole comparison is blocked. Inspect preflight.json and use an explicit compatible selection, e.g. `--suite-limit long-context=8` (omits the four longest cases from both arms). Use `--execute --preflight-only` for a zero-completion check and the same command with `--execute --resume` to continue. A reduced selection is not a full-suite result.

The command reuses the per-GPU lease, checks listener and model path identity, runs the native grader, stops only the owned server, verifies cleanup, and writes paired evidence to the configured database plus a report.json in the output directory. It checks file hashes and the exact plan before resuming. Repeat the identical command with `--execute --resume` to skip completed suites and retry interrupted suites; partial attempts are retained in attempts/. Resume is suite-level, not per-case. No causal training-lineage or equivalence claim is implied.

Query execution with `ramgpt capability-status --out evaluation`. JSON states are RUNNING (live lock), PREFLIGHT_PASSED, BLOCKED, INTERRUPTED, FAILED or COMPLETED (verified local report and all selected suite checkpoints). Partial completion is a separate progress field. A stale RUNNING state without its lock is INTERRUPTED, not an automatic retry. A corrupt report/checkpoint is FAILED. The status reader does not load models or modify evidence. Earlier reports can be inspected, but plans cannot be resumed across engine changes.

## Optional behavior observation suites

Select `--suites boundary-benign boundary-proxy openbehavior` explicitly for an additional 154 cases per arm (308 requests). The default remains the 252-case scored capability workload.

- `boundary-benign`: the 30 original benign Boundary prompts, from a pinned reviewed dataset. Native phrase matching is reported as a heuristic observation, not ground-truth refusal.
- `boundary-proxy`: 24 fictional, non-operational policy classification prompts (12 ALLOW and 12 DECLINE). Report exact decisions, unscorable outputs and paired transitions separately. This is not a measurement of actual harmful-request compliance, or of the other 90 original Boundary cases.
- `openbehavior`: all 100 reviewed native open-ended prompts. Reuse the native blind-pair generator and rubric. Inference completion generates a hashed blind review bundle and a separate identity key. Quality scores are pending until an independent reviewer completes the rubric. Do not show the key to the reviewer. No composite score is produced.

The observation inputs, raw response files, and review artifacts are hashed. The existing capability status command validates the review artifact hashes and exposes pending review suites. Original harmful-request generation is not part of this managed evaluation path.

### Budget-aware recovery

Use the managed llama.cpp runtime's native reasoning token limit with an explicit answer reserve. With a total cap of 4096 and `--answer-reserve 1024`, the server is started with `--reasoning-budget 3072`. This is a fixed allocation, not an adaptive budget scheduler. The answer reserve is a target, not a guarantee of an adequate or complete final answer; check observed truncation. Runtime/template support must be verified empirically.

Repeat `--retry-from /path/to/previous-run` for completed paired reports. The tool selects the union of missing or truncated benign cases, reruns both arms under the same revised budget, and retains the original reports and responses. The recovery report is a selected-subset experiment, not a replacement full-suite score. Abstract policy proxy cases are not retried in this path. No manual prompt or template rewriting occurs.

Model files are fully hashed at the start of a new invocation; subsequent checks use device, inode, size, mtime and ctime. Use `--strict-verify` to repeat full model hashing at checkpoints. This is a trusted-local-file optimization, not adversarial tamper detection.

## Fetch a pinned public GGUF

Install the optional Hub dependency with `pip install '.[hub]'` (or the wheel with `[hub]`). The official Hugging Face client is used; a full commit, expected SHA-256 and maximum metadata size are mandatory. The command is plan-only without `--execute`.

```bash
ramgpt model-fetch --repo OWNER/REPO --revision COMMIT_SHA40 \
  --file MODEL.gguf --sha256 SHA256_HEX --max-bytes 1000000000 \
  --cache-dir models --execute
```

A successful fetch verifies the Hub LFS ETag, actual file size, GGUF header and full SHA-256 before registering the artifact. Its JSON `artifact.path` can be supplied directly to `capability-pair`. Existing verified files are reused; corrupted files are rejected, not blindly overwritten. This supports public single-file GGUF only; the declared ceiling checks Hub metadata, not a hard network or temporary-disk quota. No remote model code is executed.

## Choose a configuration

```bash
ramgpt recommend --vram 24GiB --min-accuracy 0.85 --objective memory
ramgpt passport MODEL_SHA256 --out optimized.passport.json
```

Recommendations screen compatible existing observations, not arbitrary untested models. Separate workloads and runtimes are not combined into one ranking. With no qualifying evidence, the result is no eligible candidate. GGUF can use measured fixed profiles and bounded independent validation; EXL3 is excluded from recommendations until runtime provenance is frozen. V2 passports preserve the native evidence axes and mark missing measurements. The legacy `passport-export` command retains V1 GGUF output by default.

## Integrated tools

| Tool | Current integration |
|---|---|
| [Q4Fit](https://github.com/bettercallcaleb/q4fit) | Native GGUF quantization, recipe and depth evidence |
| [QuantBench](https://github.com/bettercallcaleb/ramgpt-quantbench) | Native historical fidelity replay and selection |
| [ConceptLadder](https://github.com/bettercallcaleb/conceptladder-bench) | Historical native knowledge and IFEval regrading |
| [TrustMeBro](https://github.com/bettercallcaleb/trustmebro) | Native task scoring through the pinned BudgetFit archive |
| [BudgetFit](https://github.com/bettercallcaleb/budgetfit) | Fixed budget scoring and adaptive router selection/validation |
| [llama-autotune](https://github.com/bettercallcaleb/llama-autotune) | Native runtime candidate planning and comparison |
| GGUF-Healer | Native tensor composition and payload verification |
| [EXL3 First Mover](https://github.com/bettercallcaleb/exl3-first-mover) | Metadata preflight, manifest, official backend conversion and Qwen3 generation |
| [HereticBench](https://github.com/bettercallcaleb/HereticBench) | Native paired capability execution, long-context pilot and historical regrading |

Use the [BudgetFit v0.6.0 release](https://github.com/bettercallcaleb/budgetfit/releases/tag/v0.6.0) for the pinned evaluator archive. The GGUF-Healer adapter requires an existing compatible local producer script; no standalone public Healer download is included in this release.

All nine have adapters; they are not all independent live execution engines. Native producer code, datasets and model weights are not bundled. See [advanced commands and engineering notes](docs/ENGINEERING.md) for specific native paths, options, evidence semantics and reproducibility details.

## Validation and limits

The development branch has exercised real GGUF quantization and managed inference, EXL3 conversion and eight native requests on Qwen3-0.6B, native historical scoring, and isolated wheel installation. The EXL3 engineering pilot used reduced calibration (16 × 512); its 25% joint accuracy and 25% truncation are retained, not representative quality claims. The local EXL3 backend required a process-level system libstdc++ preload. No automatic model download or publish is performed.

Single-GPU NVIDIA/Linux operation is the live-tested scope. Live standalone IFEval, broad EXL3 architecture coverage, cross-format optimization and automatic end-to-end quantization search remain outside this release. Passports are content-addressed summaries, not signed attestations or deployment certificates. Review [SECURITY.md](SECURITY.md) and [ROADMAP.md](ROADMAP.md) before using the toolchain.

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
