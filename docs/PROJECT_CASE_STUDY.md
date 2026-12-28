# FaultLine — evidence-grounded local incident investigation

FaultLine investigates microservice incidents using metrics, logs and distributed traces from blind RCAEval exports. Its focus is making an investigation inspectable: what was collected, what the model cited, what validation checked and why a conclusion was withheld.

## Engineering decisions worth discussing

- **Separate reasoning from validation.** Ollama generates sampled explanations and service hypotheses. Python checks candidate vocabulary and citation IDs. A citation match establishes provenance, not factual or causal correctness.
- **Keep useful uncertainty.** Single-agent abstentions can retain unconfirmed leads when their candidate names are valid and they occur in successfully collected cited records. Accepted rankings stay empty on abstention; leads do not count as benchmark answers. The model can state the unresolved causal question and propose a read-only follow-up without automatically executing it.
- **Make the evidence inspectable.** Streamlit embeds a lightweight HTML/SVG investigation graph. Selecting a node reveals saved records, explanation, citation checks or outcome. Interaction makes no inference calls.
- **Design for limited hardware.** Real local investigations use one model call, two CPU threads, no GPU, a 4096-token context, a 768-token output limit and unloading after each response. The fixture mode exercises LangGraph retries, injected failures and SQLite checkpoint/resume without loading a model.
- **Separate demonstrations from evaluation.** Fixture results establish workflow behavior. They cannot establish local-model diagnostic accuracy. Blind task access separates investigation inputs from evaluation answers.

## Verification snapshot

The Python suite passed 42 tests after the abstention-preservation change. The legacy React production build passed. Regression tests reproduce the lost-lead bug and ensure missing citations still suppress provisional leads. Browser checks of the investigation graph cover node selection, evidence expansion and keyboard activation on a saved local run.

These are engineering checks, not an accuracy benchmark. The 1.5B local model has produced unsupported interpretations and abstentions. Neither production reliability nor reduced incident resolution time has been measured.

## Three-minute interview demo

1. Open a saved local investigation. Follow a trace citation from graph node to actual before/after measurements.
2. Compare the model explanation with the citation checks. Explain the difference between provenance and causality.
3. Show an abstention and, when present, its unconfirmed leads and suggested next check. Explain why the system does not silently promote them to confirmed causes.
4. In Recovery lab, demonstrate an injected transient failure and a saved checkpoint resume. Label this as a fixture demonstration.

## Resume-ready project entry

**FaultLine | Python, FastAPI, LangGraph, Ollama, SQLite, Streamlit**

- Built a local microservice incident investigation tool that combines metrics, logs and traces with Ollama-generated hypotheses, citation validation and an interactive evidence graph.
- Implemented failure-injection and SQLite checkpoint/resume workflows, with a 42-test Python suite and CPU-bounded local inference that requires no paid AI API.

Use claims that reflect your actual contribution and that you can explain. Avoid claiming measured root-cause accuracy, production incident impact or a self-healing production system. A useful next evaluation would be a small held-out local-model cohort with accuracy, abstention, citation correctness and latency reported separately; it has not been run.

## Single-case local check after this change

Run `run-b37038cbdc` investigated `re2-ob-0009` in 25.1 seconds using one local Qwen 2.5 1.5B call and 11 read-only telemetry calls. It abstained, retained checkoutservice as an unconfirmed lead and returned a next-check suggestion. It incorrectly described increasing latency as an improvement. This check demonstrates preserved uncertainty and exposes a remaining model-quality failure; it does not demonstrate a correct diagnosis. No additional inference was run to chase a favorable result.

## Observation selection instead of generated measurements

A subsequent development check exposed continued errors in free-text latency interpretation. The local response contract now lets the model select observation IDs, service leads and explicit mechanism/limitation/follow-up categories. Application code renders the factual comparisons directly from the cited tool records. Runtime schema constraints reject unknown observation IDs and service names. This separates model-selected causal hypotheses from reproducible measurement arithmetic without forcing an accepted verdict.

The final check `run-9468f867b6` completed in 17.6 seconds with one local call. It reported increasing latency correctly, kept checkoutservice as an unconfirmed lead, selected a possible call-path delay and recommended comparing client/server spans. It abstained. The model still selected a questionable counterevidence item, so this demonstrates faithful rendering, not validated causal reasoning. Two local calls were made during this debugging turn; no broad evaluation or favorable-result sampling loop was used.

## Counterevidence with an explicit target

The next change replaced generic counterevidence observations with qualified comparison IDs. Each comparison identifies the service-execution hypothesis it challenges and preserves both source citations. Slow callers are reported as affected services; causal leads remain a separate, unconfirmed model choice. Exact RPC operation names are matched after removing only a leading `grpc.` prefix. This deliberately does not infer request-level pairing or network causality.

One local check, `run-17e9b62bca` on `re2-ob-0009`, completed in 20.8 seconds using one model call and 11 read-only telemetry calls. The model selected two relevant CurrencyService comparisons: caller-side latency rose while the same operation at its named owner stayed flat or decreased. It selected a possible call-path delay, retained currencyservice and checkoutservice as unconfirmed leads, and abstained from causal attribution. It still described its limitation as competing observations; this does not establish the actual fault origin.

The Python suite passed 58 tests after this change. New regressions cover hypothesis targeting, unrelated operations, worsening owner spans, missing/non-finite values, invalid counterevidence IDs and contradictory acceptance. This remains one development case, not a held-out accuracy evaluation. No paid calls or new model downloads were used.
