# measure-dont-trust

A cost-tuned agent harness for the PLE "Agent Harness" competition, declaring
`google-cloud/gemini-3.8-flash`. Built on the `minimal` sample's loop; see the
writeup for the full rationale and dev-set results (best-per-task mean 0.241
over the 29 dev tasks).

## How it works

- **Per-phase reasoning effort.** Every model call sets its effort explicitly,
  because a call that omits it is billed at the model's highest level. Working
  turns and fix rounds run at full effort; wrap-up summaries, the verifier,
  and compaction notes run at `low`.
- **Task MCP tools with a schema diet.** The task's own MCP tools are offered
  next to the built-ins (`bash`, `read_file`, `write_file`, `edit_file`). When
  their schemas total more than 40k characters they are replaced by a name
  catalog plus `mcp_find`/`mcp_call`, so schemas are not re-sent every call.
- **Proactive two-stage compaction.** Past 120k prompt tokens, old tool
  results are truncated first; only if that is not enough are old turns
  replaced by continuation notes the model writes for itself. Tool results
  are clipped to 10k characters; structured working notes live on disk.
- **Verify → fix → re-verify.** The worker wraps up with 25% of task time
  left. A verifier in a fresh conversation (read-only tools, low effort) must
  enumerate every hard constraint and measure each with code it writes itself;
  an unmeasured constraint counts as failed. Gaps trigger a fix round at full
  effort, which is re-verified before it is trusted (up to two rounds).
- **Guardrails.** 120-turn cap per phase with graceful wrap-up, repeated
  identical tool-call detection, backoff retries, and a wrap-up call four
  minutes before the deadline.

## Files

| File | Purpose |
|---|---|
| `serve.py` | Agent loop, tools, compaction, verifier |
| `taskbridge.py` | Serve protocol implementation (shared with the samples) |
| `requirements.txt` | Pinned `openai` and `websockets` dependencies |
| `submission.yaml` | Model declaration, install and serve commands |
| `artifacts/` | Dev-set artifacts exported by `eval/run.py` (added before submission) |

## Configuration

Optional environment variables (set via `env:` in `submission.yaml`):
`REASONING_EFFORT`, `LIGHT_REASONING_EFFORT`, `COMPACT_AT_TOKENS`
(default 120000), `MAX_OUTPUT_TOKENS` (default 32000), `MAX_TURNS`
(default 120), `VERIFIER_MAX_TURNS` (default 40). No API key is needed or
accepted: the evaluator provides model access for the declared model.
