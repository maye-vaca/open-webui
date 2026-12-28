# Context compaction correctness

Checkpoints require completed provider output containing nonempty final text.
Truncated, refused, reasoning-only, malformed and error-shaped summaries do not
replace history. Automatic failures retain the previous checkpoint and context;
manual compaction reports the error. This validates response shape, not factual
accuracy.

Compaction boundaries preserve complete parallel tool-call/result rounds. Before
persisting a checkpoint, native request processing verifies that filters preserved
the compacted prefix and previous summary. Copied messages are supported; rewritten
prefixes are not guessed. Manual compaction persists the first retained safe
boundary rather than splitting a call from its results.

Accounting includes current system messages, schemas, conversation and a separate
explicit output reserve. Incomplete or invalid usage reports fall back to
estimation. An irreducible fixed/recent input floor skips compaction without dropping
history and emits a warning. Numeric attempt accounting is emitted and persisted
for saved chats, including zero drops for failures.

These changes do not establish provider-window admission, exact tokenization or
bounded history growth. Stateful Responses, interpreter and legacy selection paths
are not universally guarded. No model aliases, model-specific budget policy or
server configuration are introduced.

With backend dependencies installed, run the focused regressions:

```text
python -m unittest discover -s backend/tests -p test_context_compaction.py -v
```
