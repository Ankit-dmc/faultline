# FaultLine

FaultLine is a local microservice incident investigation workspace. It combines metrics, logs and distributed traces with Ollama-generated hypotheses, evidence citations, and an interactive investigation graph. No paid AI API is required.

**Status: working prototype.** Real local AI runs use a single investigator. The separate LangGraph fixture mode demonstrates multi-agent orchestration, injected failures, retries and SQLite checkpoint/resume. Local-model root-cause accuracy has not been established; the system preserves abstention and labels unconfirmed leads.

**Verified locally:** 58 Python tests, 4 frontend tests and the React production build pass. See the [project case study](docs/PROJECT_CASE_STUDY.md) for the architecture, demo walkthrough and measured limitations.

It runs on the RCAEval RE2-OB benchmark (Online Boutique, 90 cases, six fault types: CPU, memory, disk, socket, delay, packet loss).

## Recovery workflow (fixture mode)

1. A **planner** reads the case summary and gives each worker a task.
2. **Metrics**, **logs** and **traces** workers investigate in parallel, using read-only tools.
3. A **judge** combines their reports. It can accept the result, send workers back for another round, mark it degraded, or abstain.

Agent output is validated, including that cited evidence IDs exist. Each node has a timeout and retries, runs are checkpointed to SQLite so they can be resumed, and agents only see a blind export of the data. The answers file is read by the evaluation code, not by the agents.

You can inject these failures into a chosen agent: transient error, timeout, permanent failure, invalid output, or interruption.

## Setup

Needs Python 3.12 or newer. Ollama and an installed local model are needed for AI investigations. Node.js is only needed for the optional React frontend.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,ui]'
cp .env.example .env
```

Download RE2-OB and export the blind task view. This fetches the data from [Zenodo](https://zenodo.org/records/14590730) into `data/` if it isn't there, and writes `agent_tasks/`. Both are gitignored and take several GB.

```bash
.venv/bin/rcaeval-agent export --dataset re2-ob
```

## Start both services

After setup, run `bash scripts/run_local.sh` from the project. Open http://127.0.0.1:8501. Press Ctrl+C in that terminal to stop the UI and its API. This starts no model inference until you submit a case.

## Run

API (port 8000):

```bash
.venv/bin/uvicorn faultline.api.app:app --app-dir backend --reload
```

Streamlit UI (port 8501):

```bash
.venv/bin/streamlit run streamlit_app.py
```

Open http://127.0.0.1:8501. The Investigate workspace uses real local Ollama inference. Run history supports inspection, comparison and JSON export. Recovery lab keeps deterministic fixture demonstrations separate. No inference occurs on page refresh. File watching and Streamlit usage telemetry are disabled in `.streamlit/config.toml`.

The earlier React frontend remains in `frontend/` for compatibility. It can run separately using `npm run dev`.

## Free operation

Fixture mode is the default and runs without a model or API account. Its deterministic rankings demonstrate orchestration and recovery. They do not measure AI accuracy.

Optional local AI uses an already installed Ollama model at localhost port 11434. Select Ollama in the UI or set FAULTLINE_PROVIDER=ollama. The default model name is qwen2.5:1.5b. No model is downloaded automatically. Local requests use two CPU threads, no GPU, a 4096-token context and at most 768 output tokens. A process-wide lock serializes inference, and keep_alive=0 requests unloading after each response. These limits reduce resource use but cannot guarantee a particular temperature. Small models may fail evidence validation or abstain.

Use the single-agent architecture for the least local inference. Start with one case. Keep fixture mode for repeated demonstrations. The container setup runs fixture mode only.

## Evaluation and demo

Start the API and Streamlit UI using the commands above. Use Recovery lab for fixture demonstrations. Run a healthy fixture investigation, then inject a transient metrics failure. Compare the results. Enable the pause before Judge option, run again, and resume the checkpoint.

For one offline evaluation case run

```bash
PYTHONPATH=backend .venv/bin/python -m faultline.eval.runner --provider fixture --max-cases 1 --out eval/results
```

Local AI is limited to single-agent investigations to avoid parallel worker queues. The four-configuration benchmark is fixture-only. Local model diagnosis uses bounded evidence summaries with original citation IDs. Details are omitted to fit the small context, and uncertain results can abstain. No benchmark accuracy claim is made.

## Local containers

After exporting the dataset, run `docker compose up --build` and open http://localhost:8080. Run `docker compose down` to stop. Persistent run databases remain in runs/. This setup is for local use and has no authentication for public hosting. GitHub Actions runs fixture tests and the frontend build. Hosted CI availability and billing depend on your GitHub account.

## Architecture

```mermaid
flowchart LR
 UI[Streamlit workspace] --> API[FastAPI and SSE]
 API --> Runner[SQLite-backed run executor]
 Runner --> Planner
 Planner --> Metrics
 Planner --> Logs
 Planner --> Traces
 Metrics --> Aggregate
 Logs --> Aggregate
 Traces --> Aggregate
 Aggregate --> Judge
 Judge --> Result[Validated service ranking]
```

## Tests

```bash
.venv/bin/python -m pytest
cd frontend && npm test
```

## Layout

| Path | Contents |
|------|----------|
| `backend/faultline/graph` | LangGraph workflow, run execution, failure injection |
| `backend/faultline/agents` | Workers, baseline, prompts, output validation |
| `backend/faultline/providers` | Fixture and Ollama providers |
| `backend/faultline/telemetry` | Blind data access |
| `backend/faultline/eval` | Cohort, scoring, benchmark runner |
| `backend/faultline/api` | FastAPI and SSE server |
| `streamlit_app.py`, `streamlit_assets/` | Streamlit UI and custom CSS |
| `frontend/src` | Earlier React UI |
| `tests` | Python tests |

## Sampling and grounding

Local generation uses temperature 0.2 with no fixed seed. Responses can vary across calls, but variation is not guaranteed and is not evidence of accuracy. Tool calculations, evidence-ID checks and saved data remain deterministic. The model is allowed to abstain. Summaries retain full selected metric before/after values, trace comparisons, modality-specific rankings and call edges instead of cutting JSON strings mid-record. Counts and omitted-data flags distinguish missing evidence from negative findings.

## Verification

Install the `ui` extra to include Streamlit AppTest checks. These tests mock HTTP and never start a model. The local 1.5B model has not been benchmarked for diagnostic accuracy. A valid citation means the record exists, not that every generated claim is verified. Local evidence is rendered as explicit before/after comparisons, with one targeted trace lookup for the leading trace suspect. The response contract requests an explanation and citations before the decision. In a manual check of `re2-ob-0009`, the 1.5B model described the checkout latency increase but still abstained and overstated a small Redis change. This remains an unresolved model-quality limitation; do not treat its explanation as a confirmed root cause.

### Interactive investigation graph

Open a saved run in Run history and select Investigation graph. Click Metrics, Logs, Traces or Context to inspect collected records, then Model assessment, Citation checks or Outcome to inspect the saved explanation and verdict. Blue connections identify groups with matched citation IDs; they do not establish causal support. Record previews are bounded; the Evidence tab retains full outputs. Nodes support keyboard activation and the canvas scrolls horizontally on smaller screens. All interaction uses saved data in the browser, with no inference, remote assets, animation loop or extra dependencies.

### Useful results without a forced verdict

Local single-agent runs retain `provisional_services` separately when the model abstains, provided citations and the explanation pass basic validation and the named services occur in successful cited records. These are unconfirmed leads, not accepted root causes or scored answers. The UI and graph show the model’s `abstention_reason` and suggested `next_check` when supplied. The suggested check is not executed automatically. Old saved runs are not rewritten.

See [the project case study](docs/PROJECT_CASE_STUDY.md) for architectural tradeoffs, a short demo walkthrough and resume-ready bullets with explicit evaluation limits.

### Grounded local observation selection

New local runs select observation IDs instead of generating measurement prose. Python computes the before/after direction and percentage, preserves the original units, and renders the selected facts with tool evidence IDs. The output schema constrains observation IDs and candidate services to the current run; unknown observation IDs and counterevidence comparison IDs are rejected. The model still chooses service leads, a possible mechanism, a limitation, a follow-up check and its verdict from explicit categories. Wording of measurements and category descriptions is deterministic; the model's selection is sampled.

This prevents the report from rewriting increased latency as an improvement or substituting a disk-I/O value for latency. It does **not** verify whether the model selected the right observations or correctly classified their causal role. The bounded mechanism vocabulary is deliberately narrower than free-form diagnosis. Old saved free-text reports are not changed.

On the manual check `run-9468f867b6` for `re2-ob-0009`, one local call took 17.6 seconds and selected checkoutservice as an unconfirmed lead, a possible call-path delay and a client/server span comparison as its next check. It abstained on causal attribution. Source measurements were rendered correctly; the choice of counterevidence still needs human review. This is one development case, not an accuracy benchmark.

### Hypothesis-specific counterevidence

Counterevidence is selected from a separate catalogue of qualifying comparisons, not from arbitrary observation IDs. A comparison matches the full RPC operation name (ignoring only a leading `grpc.`) at a slower caller and at the service named by that operation. If the named owner's measured p90 did not increase, the comparison challenges an increased-execution-time explanation for that service. The report includes both original evidence records and names the challenged service and mechanism.

These are aggregate, operation-name-matched summaries, not paired requests or proof of a network fault. Unrelated operations, missing/non-finite measurements and owner spans that also got slower do not qualify. The current comparison type is deliberately limited to latency/execution hypotheses; an empty comparison list is permitted and does not confirm a cause. A contradictory accepted execution-delay hypothesis is downgraded to abstention. Model abstentions are never upgraded.

The report lists affected services from the selected latency spans separately from model-proposed causal leads. A slow caller alone is not sufficient to identify the fault origin. No ground-truth answers are used by this comparison logic.

Manual check `run-17e9b62bca` selected matching CurrencyService counterevidence in 20.8 seconds, with one local call, and retained abstention. The Python suite passed 58 tests. This verifies the selection/validation behavior on one development case; it does not establish root-cause accuracy.
