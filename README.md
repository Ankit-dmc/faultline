# FaultLine

FaultLine diagnoses microservice incidents with a team of LLM agents built on LangGraph. Given the metrics, logs and traces from a failure window, it ranks the likely root-cause services. It also lets you break agents on purpose and watch how the system recovers.

It runs on the RCAEval RE2-OB benchmark (Online Boutique, 90 cases, six fault types: CPU, memory, disk, socket, delay, packet loss).

## How it works

1. A **planner** reads the case summary and gives each worker a task.
2. **Metrics**, **logs** and **traces** workers investigate in parallel, using read-only tools.
3. A **judge** combines their reports. It can accept the result, send workers back for another round, mark it degraded, or abstain.

Agent output is validated, including that cited evidence IDs exist. Each node has a timeout and retries, runs are checkpointed to SQLite so they can be resumed, and agents only see a blind export of the data. The answers file is read by the evaluation code, not by the agents.

You can inject these failures into a chosen agent: transient error, timeout, permanent failure, invalid output, or interruption.

## Setup

Needs Python 3.12 or newer, and Node.js for the UI.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e '.[dev]'
cp .env.example .env
```

Download RE2-OB and export the blind task view. This fetches the data from [Zenodo](https://zenodo.org/records/14590730) into `data/` if it isn't there, and writes `agent_tasks/`. Both are gitignored and take several GB.

```bash
.venv/bin/rcaeval-agent export --dataset re2-ob
```

## Run

API (port 8000):

```bash
.venv/bin/uvicorn faultline.api.app:app --app-dir backend --reload
```

UI (port 5173, proxies `/api` to the API):

```bash
cd frontend
npm install
npm run dev
```

## Providers

The default provider, `fixture`, is offline and deterministic. It is for testing the pipeline and demoing the UI. To use a real model, set these in `.env`:

```bash
FAULTLINE_PROVIDER=gemini
GEMINI_API_KEY=your-key
```

Time, call and cost limits per run are also set there. See `.env.example`.

## Evaluation

```bash
PYTHONPATH=backend .venv/bin/python -m faultline.eval.runner --provider gemini --max-cases 2
```

Without `--max-cases`, it scores the 12 frozen cases in `eval/cohort.json` under four setups: single-agent baseline, healthy multi-agent, failure without recovery, and failure with recovery. Results go to `eval/results/`.

`eval/fixture_dry_run/` holds a saved offline run. Its scores come from the fixture provider and say nothing about real model accuracy. No live-model results are published yet.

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
| `backend/faultline/providers` | Fixture and Gemini providers |
| `backend/faultline/telemetry` | Blind data access |
| `backend/faultline/eval` | Cohort, scoring, benchmark runner |
| `backend/faultline/api` | FastAPI and SSE server |
| `frontend/src` | React UI |
| `tests` | Python tests |
