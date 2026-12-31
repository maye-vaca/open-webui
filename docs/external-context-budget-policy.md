# External context-budget policy

This interface is opt-in. Set `CONTEXT_BUDGET_POLICY_FILE` to an absolute path
to an operator-owned UTF-8 JSON file mounted read-only. The app ships no model
identifiers or numeric budget defaults. Unset or empty disables the interface;
models outside the file retain ordinary behavior. Restart workers after changing
the file: successfully validated policy is cached per process. Missing, malformed,
duplicate-key, unknown-field, ambiguous-model or invalid-limit configuration raises
an explicit error, including for requests to unconfigured models.

The version 1 root has exactly `version: 1` and `models`, an object keyed by
canonical model ID. Each model has these required positive integer fields:

| Field | Meaning |
|---|---|
| `context_window_tokens` | Operator-verified provider window |
| `default_output_tokens` | Normal request output reserve/default |
| `maximum_output_tokens` | Maximum accepted explicit output limit |
| `summary_output_tokens` | Summary request output limit and replacement reserve |
| `estimation_margin_tokens` | Additional input estimation reserve |
| `input_compaction_threshold` | Soft input trigger |
| `input_compaction_cap` | Maximum admitted estimated input |

Optional `aliases` is an array of unique nonempty strings. Canonical IDs and
aliases must be unique across all policies. Matching uses server-selected model
`id` or `info.base_model_id`, not request-supplied capacity. Conflicting matches fail.
Default and summary output limits cannot exceed the maximum; trigger must be below
cap; cap plus maximum output plus margin must fit the window. Booleans are not
integers. Smaller reported provider windows fail; client `options.num_ctx` cannot
widen the policy.

Scoped initial and native tool-loop requests receive a bounded output limit and
estimated final-payload checks. Compaction must be enabled. The recent span and
atomic tool rounds remain protected. A validated replacement may exceed the soft
trigger but must fit cap/window/reserves before persistence. If no eligible prefix
or replacement floor fits, unchanged input defers only while itself within those
bounds; otherwise the request fails without discarding history. Summary requests
to scoped models use one separately bounded text request, without schema/history
cache replay. Failed summaries stop scoped inference rather than best-effort growth.
Failure accounting retains numeric components without prompt/summary text.

This is not exact tokenization or fresh-machine/provider qualification. Stateful
`previous_response_id` is rejected on these scoped middleware paths; interpreter,
legacy auxiliary selection, pipelines, separate subagent/provider calls and manual
compaction do not gain universal admission coverage. A summary model outside the
policy retains ordinary summary-provider behavior. Setup must verify actual model
capacity, package the full fork, record the source revision and policy hash, and
run its own image checks before selection. Deployment is separate authorization.

From `/app/backend` in the built fork image, with the server file mounted and the
environment variable set, validate the actual file:

```text
python -m open_webui.utils.context_budget
```

Focused offline regressions (fixture policies are synthetic, not operator tuning):

```text
python -m unittest discover -s /app/backend/tests -p 'test_context*.py' -v
```

The repository Dockerfile copies `backend/tests` into the image and `.dockerignore`
does not exclude these files. The tests use disposable files and mocked dependency
boundaries plus production middleware AST blocks; they are not proof of a successful
clean-machine image build or live provider behavior.
