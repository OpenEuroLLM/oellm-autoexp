# Browser, MCP, prompt noise and multi-turn generation

Status 2026-12-15. Everything here is implemented, tested and verified inside the MN5 training container
(`MegatronTraining-hybrid-ep_x86_64_202610161948.sif`, Ubuntu 24.04, compute node `as07r5b03`).

## 1. Browser environment (`oellm_autoexp/rl/browser/`)

A headless Chrome for Testing (`chrome-headless-shell` 159.0.8154.59) driven over CDP by a stdlib RFC 6455
websocket client (`cdp.py`). The compute nodes have no `websocket-client`, so the client is part of the module.

| piece | file | what it does |
|---|---|---|
| CDP + websocket | `cdp.py` | handshake, masked text frames, fragmentation, ping/pong; request/response by id, events collected |
| launcher | `launch.py` | starts Chrome with a throw-away profile, attaches a page session, `navigate`, `set_document_content`, `evaluate`, `click`, `type`, `links`, `screenshot` |
| renderer | `site.py` | renders the recorded corpus (home, `/search?q=`, `/page?url=`) as HTML; also usable as a real HTTP server |
| tools | `tools.py` | `browser_open`, `browser_search`, `browser_click`, `browser_type`, `browser_text`, `browser_back`, `browser_screenshot` |

**No network.** Chrome's network service aborts (`SIGTRAP`) on `http://` navigation in this container (no dbus,
64 MB `/tmp`), and the episode has no internet anyway. Pages are built from the offline store and injected with
`Page.setDocumentContent`: real HTML/CSS/JS, clicks, forms and screenshots still work. Links carry
`data-oellm-href`, so a click re-renders the next page inside the session; a submitted search box renders its
results.

**Bundled runtime.** The image has none of Chrome's libraries, no fonts and no fontconfig:

- `browser/libs` — 50 shared libraries extracted from Ubuntu noble debs (NSS/NSPR, X11, xcb, gbm, atk, atspi,
  xkbcommon, drm, wayland, …), found through `LD_LIBRARY_PATH` (`<binary dir>/../libs`, or `$OELLM_CHROME_LIBS`).
- `browser/fonts` + `browser/fonts.conf` — DejaVu and Liberation. Without them Chrome dies with
  `FATAL SkFontMgr_FontConfigInterface.cpp:163 Not implemented` on the first page that has text.

Verified on the node: home render, search, click through to a page, and an 18,369-byte PNG screenshot.

## 2. MCP environment (`oellm_autoexp/rl/mcp.py`)

A JSON-RPC 2.0 client over the MCP stdio transport: `initialize` handshake, `notifications/initialized`,
`tools/list` (with pagination), `tools/call`. The server process is started **inside the episode sandbox**
(`Sandbox.build_argv`), and its tools appear to the policy as `mcp__<server>__<tool>` with the OpenAI function
schema.

- Reference server: `rl/mcp_servers/fs_server.py` — `read_file`, `write_file`, `list_dir`, `search_files`,
  confined to one root; path traversal and absolute paths are rejected.
- In the sandbox, a `python -m <module>` server is **staged into the workspace** first: Landlock's read allowlist
  does not cover the trainer's source tree, so the server could not read its own file otherwise.
- A server that dies, hangs, writes garbage or exposes no tools becomes a tool error (`MCPPool.errors`,
  `ToolError`), never a crashed episode.

Verified on the node: 4 tools listed, write/read round trip, traversal blocked, and the same round trip through
the `rlimit` + Landlock (ABI 6) sandbox with the file landing in the workspace.

Configuration (task spec, `rl/tasks.py`):

```yaml
tools: [fs, exec, mcp, browser]
mcp:
  - name: fs
    command: [python3, -m, oellm_autoexp.rl.mcp_servers.fs_server, --root, .]
    env: {}
browser: {timeout_s: 30}
```

## 3. Prompt noise for typo robustness (`oellm_autoexp/traces/noise.py`)

Edits applied to **user turns only**: `transpose`, `delete`, `duplicate`, `keyboard` (QWERTY neighbour), `case`,
`space`, `punct`. Never touched: fenced and inline code, URLs, e-mails, paths, numbers, acronyms, CamelCase and
snake_case identifiers, system / assistant / tool turns.

- `rate` = probability that an eligible word gets one edit; `share` = fraction of conversations noised at all.
- Deterministic in `(seed, text)`: the same prompt always gets the same noise, and every turn of a multi-turn
  conversation agrees.
- Applied **where the user text is created**, so the teacher answers the noisy text and the record holds the same
  text: at item load (`noise_item`) for the single-turn generators, and per turn in the multi-turn chat
  generator. Chat records `noise: {applied, kinds}` in the record meta.

```yaml
# config/posttrain/traces/synth_v0.yaml
noise: {enabled: true, rate: 0.02, share: 0.3, seed: 2026}
```

## 4. Multi-turn generation

`oellm_autoexp/traces/synth/chat.py`: persona × task kind × language × mode, 2-4 user turns, the user simulated by
the aux teacher (`user_sim.UserSimulator`, thinking off, sees only visible assistant replies), the assistant is
the teacher. Kept when at least `min_user_turns` user turns pass `user_message_problems` and the language checks,
and every assistant turn passes the convert/loop/language checks. `mtif` covers 2-4 turn tool conversations.

`env_followups.py` goes further: environment-grounded sessions where each follow-up is solved and verified in the
same workspace (`tool_sessions.py`), with an optional judged free follow-up.

## 5. Tests

| suite | count | notes |
|---|---|---|
| `tests/unit/rl/test_browser.py` | 6 | site rendering, plus real-Chrome navigation / click / type+submit / screenshot when a binary is present |
| `tests/unit/rl/test_mcp.py` | 9 | handshake, pagination, round trip, traversal, dead server, startup timeout, bad JSON, toolset integration |
| `tests/unit/traces/test_noise.py` | 16 | determinism, protected spans, user-only, multi-turn stability, item noise, chat generator noise |
