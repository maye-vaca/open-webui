# Saved chat lifecycle persistence

Saved-chat turn insertion, continuation admission and native tool/question
resolution use the existing chat-row database transaction. A new descendant
supersedes paused ancestors before becoming visible. Running ancestors and reserved
continuations reject competing turns; intentional sibling and multi-model branches
remain independent. Pending input and internal reports are not independent writers.

An answer or approval for a superseded response is saved, but returns HTTP 409 and
does not restart that branch. Answers are not automatically transferred into a
newer conversation. Continuation tickets are single-use and persisted; a failed
payload/model-access step releases only its own unconsumed ticket. An already
admitted generation is not finalized by that cleanup. Queue admission checks the
selected response's run rather than unrelated runs in the same chat.

This is not a distributed filesystem lock or universal provider/interpreter
admission guarantee. Temporary chats, machine-agent transports and other bypass
paths are not newly qualified. No server configuration or schema migration is
included.

Run the focused tests with backend dependencies installed and
`LIFECYCLE_TEST_DATABASE=1`, `DATABASE_URL` pointing to a disposable SQLite database,
`DATA_DIR` pointing to a disposable directory, `OFFLINE_MODE=true`,
`HF_HUB_OFFLINE=1`, `ENABLE_PERSISTENT_CONFIG=false`, and a disposable
`WEBUI_SECRET_KEY`. Never point tests at live chat data.

```text
PYTHONPATH=backend python -m unittest discover -s backend/tests -p test_chat_lifecycle.py -v
```
