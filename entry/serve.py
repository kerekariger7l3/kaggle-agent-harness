# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A cost-tuned harness: one model, per-phase effort, compaction, verification.

Built on the `minimal` sample's loop, with the cost levers the samples leave
unused (see ../STUDY.md):

* Every model call sets its reasoning effort explicitly, because a call that
  omits it is billed at the model's highest level. Working turns and fix
  rounds run at the model's full level (`SOLVE_EFFORT`); the wrap-up summary,
  the verifier, and compaction notes run at `LIGHT_EFFORT` ("low").
* The task's own MCP tools are offered next to the built-ins. When their
  schemas total more than `DIRECT_MCP_CHARS` characters they are replaced by
  a name catalog plus `mcp_find`/`mcp_call`, so the schemas are not re-sent
  with every call.
* The conversation is compacted proactively once the prompt passes
  `COMPACT_AT_TOKENS`: old tool results are truncated first, and only if that
  is not enough are old turns replaced by notes the model writes for itself.
* After the worker's summary, one verifier pass in a fresh conversation
  (task + summary only, read-only tools, low effort) may send back gaps for
  a single fix round.
* Each phase stops after a bounded number of tool rounds (`MAX_TURNS` for
  the worker, fewer for verifier and fix rounds), and repeating the exact
  same tool call earns one warning, then a wrap-up. The worker is told to
  batch aggressively and to write a complete draft deliverable early; if
  the model endpoint then fails for good (e.g. quota), the phase ends
  gracefully so files already on disk stay gradeable instead of crashing.
"""

import asyncio
import json
import os
import re

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides the solving level; LIGHT_REASONING_EFFORT the light one.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
SOLVE_EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
# The level for calls whose output is a summary, a check, or notes: cheap
# because thinking tokens are output tokens and these calls need little.
LIGHT_EFFORT = os.environ.get("LIGHT_REASONING_EFFORT") or "low"


def effort_kwargs(level):
  """Reasoning-effort kwargs for one call.

  Gemma rejects every thinking control (400 "Thinking budget is not
  supported for this model" via LiteLLM, "Thinking level is not supported"
  direct), so its calls omit the parameter and take the model default.
  """
  return {} if "gemma" in MODEL.lower() else {"reasoning_effort": level}
WRAP_UP_SEC = 240  # ask for the summary this long before the time limit
WRAP_UP = {
    "role": "user",
    "content": "Time is almost up. Stop and reply with your summary.",
}
STOP_WRAP = {
    "role": "user",
    "content": "This step has reached its limit. Stop and reply with your"
    " summary.",
}
RESULT_CHARS = 6_000 if "gemma" in MODEL.lower() else 10_000
# Structured working notes the model keeps on disk (COST-PLAYBOOK §6): facts
# established, files created or changed, checks run + results, dead ends
# tried, what remains. Under /tmp, not the workdir, so it never pollutes
# deliverables and is never exported as an artifact.
NOTES_PATH = "/tmp/working-notes.md"
# Seconds between retries once the SDK's own quick retries are exhausted.
# The tail is long on purpose: sponsored-model 503 "high demand" spikes can
# last tens of minutes, and waiting them out (task limit is hours) beats
# dying with no deliverable.
RETRY_WAITS = (15, 30, 60, 120, 180, 240, 300, 300, 300, 300, 300, 300)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()

# Proactive compaction (ported from the custom-openai sample): when the
# prompt passes this many tokens, old tool results are truncated, then old
# turns are replaced by model-written notes. 120k suits the declared model's
# 1M window; a smaller-window model wants a lower value (the custom-openai
# sample sets 90000 for gpt-oss's 131k window).
COMPACT_AT_TOKENS = int(
    os.environ.get(
        "COMPACT_AT_TOKENS", "11000" if "gemma" in MODEL.lower() else "120000"
    )
)
KEEP_RECENT_RESULTS = 4 if "gemma" in MODEL.lower() else 12
TRUNCATE_KEEP = 400  # characters a truncated tool result keeps
# MCP tools are offered as functions up to this many characters of JSON in
# all; past it the model gets a catalog plus mcp_find/mcp_call instead.
DIRECT_MCP_CHARS = 8_000 if "gemma" in MODEL.lower() else 40_000
MAX_TOOLS = 128  # functions one request may offer, the built-ins included
# Guardrails: tool rounds per phase before a graceful wrap-up, and the number
# of times the exact same call may repeat before the model is warned (one
# more repeat after the warning wraps the phase up).
MAX_TURNS = int(os.environ.get("MAX_TURNS", "35"))
VERIFIER_MAX_TURNS = int(os.environ.get("VERIFIER_MAX_TURNS", "10"))
FIX_MAX_TURNS = int(os.environ.get("FIX_MAX_TURNS", "15"))
# Hard cap on model calls across ALL phases of one task. Measured
# 2026-12-19: an uncapped run spent 88 tool rounds (145 proxy requests
# with retries) exploring and never wrote the deliverable. A global
# budget forces the worker to leave room -- and the phases to stop --
# instead of each phase spending its own full allowance. Calls are the
# scarce resource (free-tier daily quota locally, token cost when
# sponsored), so the cap is on calls, not just turns per phase.
MAX_CALLS = int(os.environ.get("MAX_CALLS", "45"))
CALLS = [0]  # model calls made so far this task, all phases
# Worker turns at which a progress nudge is injected: draft first,
# refine after. Exploration without a deliverable on disk scores zero.
NUDGE_AT = (4, 9, 15, 21)
# Set when a model call fails for good (e.g. quota exhausted) after work has
# started; solve() then skips verify/fix rounds that would only fail too.
MODEL_DEAD = []
LOOP_WARN_AT = 3
LOOP_WARNING = (
    "You have repeated the same tool call several times. Change your"
    " approach, or finish the task and reply with your summary."
)
# the worker wraps up when this share of the task's time is left, to keep
# time for checking and fixing; a check or fix step starts only with at
# least MIN_STEP_SEC of working room before its own wrap-up
CHECK_SHARE = 0.25
MIN_STEP_SEC = 120

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; recover() handles longer backoffs. Because
# calls are non-streaming, a max-effort response can take over 15 minutes
# before any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
# No SDK-level retries: recover() below owns backoff, and blind SDK retries
# would re-send (and re-bill) the same large prompt several times per failure.
client = openai.AsyncOpenAI(max_retries=0, timeout=1800)

SYSTEM = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}.{mcp} Read the task and the files it points to before you start. Compute \
with code, not by hand. Every reply you send costs a full re-send of the conversation, so work in as few, as large \
steps as you can: explore with ONE bash call that combines ls/find/grep/head over everything you might need, send \
every independent tool call together in the same reply, and prefer one bash script (heredoc) that does many things \
over many small calls. Aim to finish the work in about 20 tool rounds; you have a hard budget of 45 model calls for the whole task, \
shared with checking and fixing. By round 6 at the latest, write a first complete draft of each deliverable exactly where and in the format the task asks, even with placeholder values you then correct -- a draft on \
disk can be graded even if you are cut off, an unwritten plan cannot -- then refine it in place and open it again \
to check it. Keep structured working notes at \
{notes} (facts established; files created or changed; checks run + results; dead ends tried; what remains) -- update \
the file whenever one of those changes, and re-read it instead of re-deriving what you already know. When you are \
done, reply without calling a tool: a short summary of each deliverable, where it is, and the key results."""

VERIFIER = """You check an engineer's work on a task in a Linux container. You get the task and the engineer's \
summary of what was delivered. Do not trust the summary: verify the deliverables yourself by running real checks. \
Work in as few steps as you can (about 10 tool rounds): gather everything with one combined bash call, then write \
ONE check script that measures every constraint and run it, rather than probing file by file. \
Open every deliverable with your tools (bash starts in {workdir}) and recompute its key properties from the files \
themselves with code -- counts, geometry, collisions, connectivity, whatever the task requires. A format or schema \
check alone is never enough. Use the task's own check tools (MCP) or check scripts it provides; if it provides none, \
write a small throwaway check script under /tmp with bash and run it. Never open or read the task's tests/ or grader \
files: recompute from the task statement and the deliverables, not from an answer key. If the engineer kept working \
notes at {notes}, read them first, but verify every claim from the deliverables themselves, never from the notes \
alone. First list every hard constraint in the task (geometry, overlaps/clashes, connectivity/coverage, schema/\
format validity, counts/quantities, required files and fields) and measure each one from the deliverables with \
code; a constraint you did not measure counts as failed, never as passed. Checking only that files exist, parse, \
or contain expected names is not verification. If every hard constraint is measured and passes, \
reply with the single word PASS and nothing else. Otherwise reply with a numbered list of the gaps, each with the \
measured numbers, specific enough to fix."""

MCP_DIRECT = """

The task also offers its own tools (the functions named <server>__<tool>)."""

MCP_CATALOG = """

The task also offers its own tools, listed below by server. Call mcp_find to see a tool's parameters, then mcp_call \
to run it.
{catalog}"""

SUMMARY_PROMPT = """The conversation is getting long, so the earlier turns will be removed. Write notes that let you \
continue without them: what the task requires, what you found in the files, every file you created or changed (with \
its path and state), the numbers and decisions so far, and what remains to do. Keep decisions and dead ends tried, \
not just facts. Be specific."""


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {k: {"type": v} for k, v in params.items()},
              "required": list(params),
          },
      },
  }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace exact text in a file. old_text must occur exactly"
                " once unless replace_all is true."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
]
READ_ONLY = TOOLS[:2]
MCP_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "mcp_find",
            "description": (
                "Show the description and parameters of the task's own tools"
                " that match a query."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "A tool name, or words describing what you need."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_call",
            "description": "Run one of the task's own tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "tool": {
                        "type": "string",
                        "description": "The tool's name as listed.",
                    },
                    "arguments": {"type": "object"},
                },
                "required": ["tool", "arguments"],
            },
        },
    },
]


def clip(text, limit=RESULT_CHARS):
  """Truncates `text` in the middle if it exceeds `limit` characters.

  Args:
    text: Tool output string to clip.
    limit: Maximum character length before truncation.

  Returns:
    The original string if within `limit`, or a middle-truncated string.
  """
  if len(text) <= limit:
    return text
  half = limit // 2
  return (
      f"{text[:half]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


def unique_name(name, taken):
  """Truncates `name` to 64 chars and appends `_2`, `_3`, ... if in `taken`.

  Args:
    name: Desired function name.
    taken: Collection or mapping of already-used function names.

  Returns:
    A unique function name of at most 64 characters.
  """
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


class MCPServer(taskbridge.MCPClient):
  """Client wrapper for a single task MCP server and its discovered tools."""

  def __init__(self, session, spec):
    super().__init__(session, spec["url"], client="agent-harness-v1")
    self.name = spec["name"]
    self.tools = []

  async def start(self):
    """Initializes the MCP session and fetches the server's tool list."""
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name, arguments):
    """Calls tool `name` on the MCP server and formats the result as text.

    Args:
      name: Unprefixed MCP tool name on this server.
      arguments: Tool input arguments dictionary.

    Returns:
      Formatted text output (prefixed with `error: ` if `isError` is set).
    """
    result = await self.call_tool(name, arguments)
    parts = []
    content = (
        result.get("content") if isinstance(result.get("content"), list) else []
    )
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:RESULT_CHARS])
      elif kind == "resource_link":  # its uri, name and mimeType
        parts.append(json.dumps(item)[:RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Toolbox:
  """A session's tools: the built-ins plus the task's MCP tools.

  `connect()` discovers the MCP servers and fills `worker_tools` and
  `verifier_tools`. MCP tools are exposed directly as functions when their
  schemas total at most `DIRECT_MCP_CHARS` characters; otherwise both lists
  get the `mcp_find`/`mcp_call` pair and the system prompt gets a name
  catalog, so large schemas are not re-sent with every call.
  """

  def __init__(self, session):
    self.session = session
    self.mcp = {}  # function name -> (MCPServer, tool dict)
    self.worker_tools = list(TOOLS)
    self.verifier_tools = list(READ_ONLY)

  async def connect(self):
    """Connects to the task's MCP servers and registers their tools.

    Returns:
      The system-prompt section describing the available MCP tools, or an
      empty string when the task has none.
    """
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return ""
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(TOOLS) + len(functions) <= MAX_TOOLS
    ):
      self.worker_tools += functions
      self.verifier_tools += functions
      return MCP_DIRECT
    self.worker_tools += MCP_TOOLS
    self.verifier_tools += MCP_TOOLS
    servers = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    return MCP_CATALOG.format(
        catalog="\n".join(
            f"{s}: {', '.join(names)}" for s, names in servers.items()
        )
    )

  def find_mcp(self, query):
    """Finds MCP tools matching `query` and formats their schemas.

    Returns as many matching tool schemas as fit within `RESULT_CHARS`
    (always at least one, without truncating any individual schema).

    Args:
      query: Tool name or search keywords.

    Returns:
      Formatted descriptions and JSON parameter schemas of matching tools.
    """
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return (
          f"no tool matches {query!r}; the names are listed in the system"
          " prompt"
      )
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters:"
        f" {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def call(self, name, arguments):
    """Runs the MCP tool registered under function `name`.

    Args:
      name: The function name the model used (direct mode) or named in an
        `mcp_call`.
      arguments: Tool input arguments dictionary.

    Returns:
      The tool's formatted text output.
    """
    server, t = self.mcp[name]
    return await server.call(t["name"], arguments)


async def run_tool(session, toolbox, fn):
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    toolbox: The session's `Toolbox` (MCP registry and lookup).
    fn: Function-call dictionary containing `name` and `arguments`.

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    if name == "edit_file":
      text = (await session.read_file(args["path"])).decode("utf-8")
      old = args["old_text"]
      count = text.count(old) if old else 0
      if count == 0:
        return f"error: old_text was not found in {args['path']}"
      if count > 1 and not args.get("replace_all"):
        return (
            f"error: old_text occurs {count} times in {args['path']}; add"
            " context to make it unique, or set replace_all"
        )
      await session.write_file(
          args["path"],
          text.replace(old, args["new_text"], -1 if args.get("replace_all") else 1),
      )
      return (
          f"replaced {count if args.get('replace_all') else 1}"
          f" occurrence(s) in {args['path']}"
      )
    if name == "mcp_call":
      target = str(args.get("tool", ""))
      margs = args.get("arguments") or {}
      if isinstance(margs, str):
        margs = json.loads(margs)
      if target not in toolbox.mcp:
        return f"error: no tool named {target!r}; use mcp_find"
      return clip(await toolbox.call(target, margs))
    if name in toolbox.mcp:
      return clip(await toolbox.call(name, args))
    if name == "mcp_find":
      return toolbox.find_mcp(str(args.get("query", "")))
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (taskbridge.TaskError, KeyError, RuntimeError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the wrap-up deadline). Errors are logged rather than
  added to the conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: Iterator over the remaining intervals in `RETRY_WAITS`.
    until: Seconds before the time limit at which the wrap-up starts.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  quota = status == 403 and re.search(
      r"429|quota|RESOURCE_EXHAUSTED|free tier is not available"
      r"|PERMISSION_DENIED",
      str(exc),
      re.I,
  )
  wait = next(waits, None)
  if quota and "free tier" in str(exc).lower():
    # One deployment of the gateway may lack free-tier access while others
    # work; retry soon so the router can pick a different deployment.
    wait = 5 if wait is not None else None
  if wait is None or not (
      quota or status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
  long = [
      n
      for n, m in enumerate(messages)
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
  ]
  if not long:
    return False
  cut = long[: max(1, len(long) // 2)]
  for n in cut:
    messages[n]["content"] = (
        messages[n]["content"][:CUT_KEEP]
        + "\n[... cut to save context; run the tool again if needed]"
    )
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


def estimate_tokens(messages):
  """Estimates the prompt size in tokens at four JSON characters per token.

  Args:
    messages: The conversation, in OpenAI chat format.

  Returns:
    The estimated token count of the whole conversation.
  """
  return sum(len(json.dumps(m)) for m in messages) // 4


async def ask(session, messages, timeout):
  """Makes one tool-less call at `LIGHT_EFFORT` and returns its text.

  Used for the compaction notes: the call's usage is reported like any other,
  and any failure returns an empty string so a failed notes call never breaks
  the run.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation to send (not modified).
    timeout: Seconds the call may take, or `None` for no limit.

  Returns:
    The reply's text, or an empty string on failure.
  """
  CALLS[0] += 1
  try:
    reply = await asyncio.wait_for(
        client.chat.completions.create(
            model=MODEL,
            messages=marked(messages),
            **effort_kwargs(LIGHT_EFFORT),
            max_completion_tokens=MAX_OUTPUT_TOKENS,
        ),
        timeout,
    )
  except (openai.APIError, asyncio.TimeoutError) as exc:
    await session.log(f"context: notes call failed ({str(exc)[:200]})")
    return ""
  if reply.usage:
    details = getattr(reply.usage, "prompt_tokens_details", None)
    await session.usage(
        MODEL,
        reply.usage.prompt_tokens,
        reply.usage.completion_tokens,
        getattr(details, "cached_tokens", 0) or 0,
    )
  return reply.choices[0].message.content or ""


async def compact(session, messages, until):
  """Compacts `messages` in place, in two stages (from custom-openai).

  Stage 1 truncates tool results older than the `KEEP_RECENT_RESULTS` most
  recent to `TRUNCATE_KEEP` characters, never touching the results the model
  has not seen yet (the ones after the last assistant turn). Stage 2, only if
  the prompt is still over `COMPACT_AT_TOKENS`, makes one light-effort call
  asking the model for continuation notes and replaces all but the last few
  turns with them.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.
    until: Seconds before the time limit at which the current phase wraps
      up; the notes call is cut off there.

  Returns:
    Whether anything was truncated or replaced.
  """
  last = max(
      (n for n, m in enumerate(messages) if m["role"] == "assistant"),
      default=0,
  )
  unread = {id(m) for m in messages[last:] if m["role"] == "tool"}
  results = [m for m in messages if m["role"] == "tool"]
  cuts = 0
  for m in results[:-KEEP_RECENT_RESULTS]:
    if len(m["content"]) > 600 and id(m) not in unread:
      m["content"] = (
          m["content"][:TRUNCATE_KEEP]
          + "\n[... removed to save context; run the tool again if needed ...]"
      )
      cuts += 1
  if cuts:
    await session.log(f"context: cut {cuts} old tool results")
    if estimate_tokens(messages) <= COMPACT_AT_TOKENS:
      return True
  cut = len(messages) - 6
  # the kept turns must not start with tool results whose call was replaced
  # by the notes
  while cut > 3 and messages[cut]["role"] == "tool":
    cut -= 1
  if cut < 10:  # too few turns to be worth a notes call
    return bool(cuts)
  left = session.time_left()
  timeout = None if left is None else max(1.0, left - until)
  text = await ask(
      session,
      messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
      timeout,
  )
  if not text:
    await session.log("context: the notes came back empty, so the turns are kept")
    return bool(cuts)
  messages[:] = (
      messages[:2]
      + [{
          "role": "user",
          "content": (
              "Your notes on the work so far (earlier turns were removed to"
              " save context):\n" + text
          ),
      }]
      + messages[cut:]
  )
  await session.log(f"context: replaced {cut - 2} messages with notes")
  return True


def conversation(system, session, prompt, mcp=""):
  """Creates the initial `[system, user]` message list for a phase.

  Args:
    system: System prompt template with `{workdir}`, `{mcp}` and `{notes}`
      slots.
    session: Active `taskbridge.Session` providing `workdir`.
    prompt: Initial user message content.
    mcp: The MCP section from `Toolbox.connect()` (worker only).

  Returns:
    A two-element list of OpenAI chat message dictionaries.
  """
  return [
      {
          "role": "system",
          "content": system.format(
              workdir=session.workdir, mcp=mcp, notes=NOTES_PATH
          ),
      },
      {"role": "user", "content": prompt},
  ]


async def agent(
    session,
    messages,
    toolbox,
    tools,
    until,
    effort,
    final=False,
    max_turns=MAX_TURNS,
    compact_enabled=False,
):
  """Runs the tool-calling loop on `messages` until the model answers.

  Working calls run at `effort`; the wrap-up call (tools off) always runs at
  `LIGHT_EFFORT`, since its output is only a summary. The phase wraps up when
  fewer than `until` seconds remain on the task clock, after `max_turns` tool
  rounds, or after a repeated tool call that was already warned about once.
  When `final` is `True`, updates `session.final_message` with each non-empty
  response. When `compact_enabled` is `True`, the conversation is compacted
  whenever the prompt passes `COMPACT_AT_TOKENS`.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: Mutable conversation history list.
    toolbox: The session's `Toolbox`, used to execute tool calls.
    tools: List of OpenAI tool definitions available to this phase.
    until: Remaining task time threshold (in seconds) at which this phase
      wraps up.
    effort: Reasoning effort for the working calls.
    final: Whether to record responses in `session.final_message`.
    max_turns: Tool rounds allowed before a graceful wrap-up.
    compact_enabled: Whether to compact the conversation proactively.

  Returns:
    The final text response produced by this phase.
  """
  # head: the start of an answer cut off at the output limit
  nudges, head, waits = 0, "", iter(RETRY_WAITS)
  turns, seen, warned, force_wrap = 0, {}, False, False
  prompt_tokens = 0  # the endpoint's count for the previous call
  while True:
    left = session.time_left()  # None when the task has no time limit
    time_up = left is not None and left < until
    # Reserve the last call for the wrap-up summary itself.
    budget_up = CALLS[0] >= MAX_CALLS - 1
    wrap_up = time_up or turns >= max_turns or force_wrap or budget_up
    wrap_msg = WRAP_UP if time_up else STOP_WRAP
    if wrap_up and messages[-1:] not in ([WRAP_UP], [STOP_WRAP]):
      messages.append(dict(wrap_msg))
    # A call still running when the wrap-up starts is stopped. The wrap-up
    # call itself gets at most WRAP_UP_SEC and stops at the time limit; if
    # it takes longer, the phase returns head, its answer so far.
    if left is None:
      timeout = None
    elif wrap_up:
      timeout = min(WRAP_UP_SEC, left)
    else:
      timeout = left - until
    CALLS[0] += 1
    try:
      reply = await asyncio.wait_for(
          client.chat.completions.create(
              model=MODEL,
              messages=marked(messages),
              tools=tools,
              tool_choice="none" if wrap_up else "auto",
              **effort_kwargs(LIGHT_EFFORT if wrap_up else effort),
              max_completion_tokens=MAX_OUTPUT_TOKENS,
          ),
          timeout,
      )
    except asyncio.TimeoutError:
      if wrap_up:
        return head
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, until):
        # A retried call is the same logical call: it must not burn the
        # 45-call budget, or a rate-limit burst ends the task early.
        CALLS[0] -= 1
        continue
      if turns or head:
        # The phase already produced work (and, for the worker, deliverables
        # on disk). End gracefully instead of crashing the harness: a crash
        # can forfeit grading of files already written, while a summary
        # keeps them in play. Before any model output, re-raise instead --
        # the evaluator retries a harness that never started.
        await session.log(
            f"model call failed for good ({str(exc)[:200]}); "
            "ending this phase with the work so far"
        )
        MODEL_DEAD.append(True)
        return head
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
      prompt_tokens = reply.usage.prompt_tokens or prompt_tokens
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if final and text:
      session.final_message = text
    # sent back as returned: Gemini refuses a tool call without its thought
    # signature
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      turn.pop("tool_calls", None)  # calls made at the wrap-up are not run
      if message.content:
        # a fix round, or the request to go on after a cut-off reply,
        # continues from this answer
        messages.append(turn)
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
        return text
      nudges, head = nudges + 1, text
      messages.append({
          "role": "user",
          "content": (
              "Your reply was cut off; continue where it stopped."
              if cut
              else "Continue, and finish with your answer."
          ),
      })
      continue
    nudges, head = 0, ""
    turns += 1
    messages.append(turn)
    round_sigs = []
    for call in turn["tool_calls"]:
      fn = call["function"]
      await session.log(f"{fn['name']} {fn['arguments'][:200]}")
      content = await run_tool(session, toolbox, fn)
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
      # run_tool rewrote the arguments as canonical JSON, so identical calls
      # have identical signatures
      sig = f"{fn['name']}|{fn['arguments']}"
      seen[sig] = seen.get(sig, 0) + 1
      round_sigs.append(sig)
    if left is not None:
      messages[-1][
          "content"
      ] += f"\n[{int(session.time_left() // 60)} minutes left]"
    if any(seen[s] >= LOOP_WARN_AT for s in round_sigs):
      if warned:  # a repeat after the warning ends the phase gracefully
        force_wrap = True
      else:
        warned = True
        messages.append({"role": "user", "content": LOOP_WARNING})
    if compact_enabled and turns in NUDGE_AT:
      hard = (
          " STOP exploring: your next tool call must write or update a"
          " deliverable file. Exploration after this point without a"
          " deliverable on disk scores zero."
          if turns >= 15
          else ""
      )
      messages.append({
          "role": "user",
          "content": (
              f"Progress check: {turns} tool rounds used of a 45-call"
              " whole-task budget. If no complete draft of every"
              " deliverable is on disk yet, write it NOW from what you"
              " already know, then refine. Stop exploring files you"
              " have already read; batch every remaining step." + hard
          ),
      })
    if compact_enabled and (
        max(prompt_tokens, estimate_tokens(messages)) > COMPACT_AT_TOKENS
    ):
      await compact(session, messages, until)
      prompt_tokens = estimate_tokens(messages)


async def solve(session):
  """Runs the worker loop, then verify-fix-reverify rounds.

  The worker wraps up when `CHECK_SHARE` of the task's time remains. If at
  least that much working room is left, a verifier in a fresh conversation
  (the task and the worker's summary only) checks the deliverables at
  `LIGHT_EFFORT`; a gap list goes back to the worker for one fix round at
  `SOLVE_EFFORT`. There is no second verification.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the worker.
  """
  toolbox = Toolbox(session)
  mcp = await toolbox.connect()
  total = session.time_left()

  def until(share):
    """Computes the remaining seconds when `share` of total time is left.

    Args:
      share: Fraction of total task time remaining (`0.0` to `1.0`).

    Returns:
      Remaining seconds threshold, or `0` if the task has no time limit.
    """
    return 0 if total is None else total * share

  def time_for(wrap_up):
    """Checks whether at least `MIN_STEP_SEC` remains before `wrap_up`.

    Args:
      wrap_up: Remaining seconds threshold at which the next step wraps up.

    Returns:
      `True` if there is no deadline or at least `MIN_STEP_SEC` before
      `wrap_up`.
    """
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  task = session.instruction
  # Deterministic workspace snapshot, taken by the harness itself before
  # the first model call: exploration rounds spent on ls/find are pure
  # overhead, and a measured run burned dozens of calls re-listing files
  # without ever writing the deliverable. tests/ is never listed or read.
  snapshot = ""
  try:
    snap = await session.exec(
        "pwd; ls -la; echo ---; find . -maxdepth 4 "
        "\\( -path ./tests -o -path ./.git -o -name __pycache__ \\) -prune "
        "-o -type f -printf '%s\\t%p\\n' | sort -t/ -k2 | head -200"
    )
    snapshot = clip(snap.get("output", ""), 10000)
  except Exception:  # snapshot is an optimization, never a failure mode
    snapshot = ""
  prompt = task
  if snapshot.strip():
    prompt = (
        f"{task}\n\n## Workspace snapshot (already gathered for you; "
        "do not re-list these files -- read only what you need, in one "
        f"batched call)\n```\n{snapshot}\n```"
    )
  work = conversation(SYSTEM, session, prompt, mcp)
  summary = await agent(
      session,
      work,
      toolbox,
      toolbox.worker_tools,
      until(CHECK_SHARE),
      SOLVE_EFFORT,
      final=True,
      max_turns=MAX_TURNS,
      compact_enabled=True,
  )
  # Verify, fix, and re-verify: a fix round is never trusted unverified,
  # because measured dev failures were hard-gate violations (geometry
  # overlaps, clashes, unserved coverage, schema errors) behind summaries
  # claiming success. At most two fix rounds, while time remains.
  for _round in range(2):
    if MODEL_DEAD or CALLS[0] >= MAX_CALLS - 2 or not time_for(until(CHECK_SHARE / 2)):
      break
    if not summary.strip():
      # Worker hit its cap without finishing: verifying an unwritten
      # deliverable only burns calls re-exploring. Spend the remaining
      # budget on one fix round that writes the deliverable first.
      work.append({
          "role": "user",
          "content": (
              "You ran out of rounds before finishing and no summary"
              " was produced. Do not explore further except to check"
              " what is already on disk. Write the complete"
              " deliverable(s) NOW, exactly where and in the format"
              " the task asks, from the facts you already gathered"
              f" (re-read {NOTES_PATH} if you kept notes), verify the"
              " file exists and opens, then reply with your summary."
          ),
      })
      summary = (
          await agent(
              session,
              work,
              toolbox,
              toolbox.worker_tools,
              WRAP_UP_SEC,
              SOLVE_EFFORT,
              final=True,
              max_turns=FIX_MAX_TURNS,
              compact_enabled=True,
          )
          or summary
      )
      break
    review = f"## Task\n{task}\n\n## The engineer's summary\n{summary}"
    # Reserve calls for the fix round that follows a gap list: a verifier
    # that spends the whole remaining budget leaves nothing to fix with.
    reserve = 9 if _round == 0 else 6
    verdict = await agent(
        session,
        conversation(VERIFIER, session, review),
        toolbox,
        toolbox.verifier_tools,
        until(CHECK_SHARE / 2),
        LIGHT_EFFORT,
        max_turns=min(
            VERIFIER_MAX_TURNS, max(3, MAX_CALLS - CALLS[0] - reserve)
        ),
    )
    await session.log(f"verifier: {verdict[:1000]}")
    # PASS alone in any letter case (Markdown emphasis and a full stop
    # aside), or an empty reply, names no gaps
    if verdict.strip("*_. \r\n\t").upper() in ("", "PASS"):
      break
    if not time_for(WRAP_UP_SEC):
      break
    work.append({
        "role": "user",
        "content": (
            "A reviewer measured your deliverables and found these"
            f" gaps:\n{verdict}\n\nIf you kept working notes at"
            f" {NOTES_PATH}, re-read them first; do not start from zero."
            " Fix every gap, then re-run the same measurements yourself"
            " and reply with your updated summary including the measured"
            " numbers proving each gap is closed. Do not claim success"
            " for anything you did not measure."
        ),
    })
    summary = (
        await agent(
            session,
            work,
            toolbox,
            toolbox.worker_tools,
            WRAP_UP_SEC,
            SOLVE_EFFORT,
            final=True,
            max_turns=FIX_MAX_TURNS,
            compact_enabled=True,
        )
        or summary
    )
  return summary or session.final_message or (
      "Deliverables were written to the workspace; the run ended before a "
      "summary could be produced."
  )


if __name__ == "__main__":
  taskbridge.run(solve)
