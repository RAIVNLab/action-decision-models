# OSWorld-Verified harness used for the Qwen3.5-9B SFT actor

Sources: the frozen harness tree `a8b2448` (its changed files are in `overlay/`), the run's own `args.json` /
`MODEL_BOUNDARY.json` (`paper.args.json`, `paper.MODEL_BOUNDARY.json` here), our dated change log of the local modifications, and upstream at `091f5ef1`.

## 1. Base version

| | |
|---|---|
| Upstream repo | `https://github.com/xlang-ai/OSWorld` |
| Base commit | **`091f5ef1`** (2026-07-28, "fix(docker): remove orphaned anonymous volumes on container teardown (#526)") |
| Task set | upstream `evaluation_examples/test_nogdrive.json` = the 361 OSWorld-Verified tasks, task JSONs unchanged |
| Runner / agent | upstream `scripts/python/run_multienv_qwen.py` + `mm_agents/qwen` (`QwenAgent`, XML tool-call dialect) |
| VM | upstream Docker provider, image `happysixd/osworld-docker`, `Ubuntu.qcow2`, 1920×1080 |

The paper run used `091f5ef1` plus **uncommitted local
modifications**. They were committed later, unchanged in intent, as snapshot `b7dce12` (2026-09-30). `overlay/`
(the files `091f5ef..a8b2448` changes or adds, in their final state) rebuilds that tree with `install.sh`, except for
the AWS-provider changes and the unused task panels (§3.5–3.6), which the paper run did not use and `overlay/` omits; see `README.md`. The last commit, `a8b2448`, adds the ADM selection
hook (`OSTG_ADM_SELECT`, §3.3); unset, it is byte-identical to the paper run.

## 2. The paper run

| | |
|---|---|
| Result dirs | two shards: 100 non-proxy tasks + the other 261 |
| Score | 201/361 = 55.7% |
| Model | the Qwen3.5-9B SFT actor (released as OSWorld-9B-SFT) |
| Serving | vLLM 0.25.1, 1× H200, BF16 weights, FP8 KV cache, CUDA graphs on, no prefix caching, model's built-in chat template |
| Sampling | temperature 1.0, top_p 0.95, top_k 20 (server default), min_p 0, max_tokens 81,920 |
| Runner args | `max_steps 50`, `sleep_after_execution 3`, `history_n 100`, `image_max 20`, `fold_size 10`, `coord relative`, `enable_thinking`, `preserve_thinking`, `enable_proxy`, `num_envs 3`, pyautogui / screenshot |
| Env flags set | `OSTG_NO_RECORD=1`, `OSTG_TYPE_NO_SPLIT=1` (every other `OSTG_*` flag below was unset) |

## 3. What was changed relative to `091f5ef1`

"In paper run" = present in the paper run's harness **and** active given the flags above.
Changes gated by an env flag that was not set are byte-identical to upstream behaviour.

### 3.1 Scoring path

| File | Change | In paper run | Effect on the 361 tasks |
|---|---|---|---|
| `desktop_env/evaluators/metrics/__init__.py` | Imports 20 extra metrics from the new `generated_tasks` module; reorders a few upstream imports. Between 08-18 and 08-22 this file had accidentally **dropped 9 upstream imports** (8 Verified tasks crashed at reset and scored 0); restored 08-22. | Yes (after the 08-22 fix) | None: all upstream metrics importable; a2 ran after the fix |
| `desktop_env/evaluators/metrics/generated_tasks.py` (new, 718 lines) | Evaluators for our generated tasks (`check_pptx_props`, `compare_xlsx_values`, …) | Loaded | None: no Verified task references them |
| `desktop_env/evaluators/getters/file.py` | Replaces upstream `get_local_file` (copy a repo file into the cache dir, return its path; `None` if missing) with a version that resolves the path against the repo root, refuses paths outside the repo, raises if missing, and supports `multi`/`gives` like `get_cloud_file` | Yes | One Verified task uses it (`multi_apps/7f35355e`, gold `…_result_gold.txt`); same file is read. a2 scored 1.0 on it |
| `desktop_env/evaluators/metrics/vscode.py` | `check_json_settings` accepts an optional `defaults` dict (value to assume when VS Code omits a default setting) | Yes | None: no upstream task passes `defaults` (0 of 361) |

### 3.2 Action path (what the model's output turns into)

| File | Change | In paper run |
|---|---|---|
| `mm_agents/qwen/actions.py` | **Multi-line `type`**: with `OSTG_TYPE_NO_SPLIT=1`, text containing newlines is sent as one `pyautogui.typewrite(...)`; upstream splits it into per-line `typewrite` + `press('enter')`. pyautogui maps `\n` to Return, so the key sequence is the same; it is one guest command instead of up to 2×lines (added 08-18) | **Yes** |
| `mm_agents/qwen/actions.py` | Empty / unparseable response → `DONE` (or `FAIL` if infeasible). This is the **upstream** behaviour; we had patched it to WAIT and restored upstream on 08-14 | Yes (= upstream) |
| `mm_agents/qwen/actions.py` | Logging only: warning on an unhandled action name (still falls to the upstream fallback) | Yes (log only) |
| `mm_agents/qwen/actions.py` | `normalize_inline_parameters` / `normalize_json_tool_calls`: rewrite other tool-call dialects into the XML one | No (`OSTG_PARAM_DIALECT` unset; json variant added 08-28) |
| `mm_agents/qwen/prompts.py` | `apply_tool_dialect`: rewrite the tool-format instructions to Hermes JSON | No (`OSTG_PARAM_DIALECT` unset; added 08-28) → system prompt byte-identical to upstream |

### 3.3 Model request

| File | Change | In paper run |
|---|---|---|
| `mm_agents/qwen/main.py` | With `enable_thinking`, sends `chat_template_kwargs = {enable_thinking: true, preserve_thinking: true}` (`--preserve_thinking`). The served chat template does not read `preserve_thinking` and already keeps history thinking, so the prompt is unchanged | Yes (no effect on the prompt) |
| `mm_agents/qwen/main.py` | `OSTG_ADM_SELECT=N` (N ≥ 2): sample N responses from the same payload and let the selection ADM pick the executed one (`adm/select_candidates.select_live`); needs `OSTG_ADM_DIR`, `OSTG_ADM_URL`, `OSTG_ADM_MODEL`, `OSTG_ADM_KEYFILE` | No (a2 alone); yes for a2 + ADM (N = 5) |
| `mm_agents/qwen/main.py` | Adds `reasoning_effort` to `chat_template_kwargs` from `OSTG_REASONING_EFFORT` | No (unset; added 08-29) |
| `mm_agents/qwen/client.py` | If the response has no `reasoning_content`, falls back to the `reasoning` field (newer vLLM name) | Yes |
| `mm_agents/qwen/images.py` | Max pixels per image read from `OSTG_MAX_PIXELS` (default = upstream 13,107,200) | No (unset; added 08-28) |
| `mm_agents/qwen/images.py`, `history.py` | `OSTG_HISTCOMP=1`: downscale older history screenshots by age | No (unset) |
| `mm_agents/agent.py` | Claude `PromptAgent`: configurable `ANTHROPIC_BASE_URL`, thinking disabled | Not on the Qwen path |

### 3.4 Episode loop and runner

| File | Change | In paper run |
|---|---|---|
| `lib_run_single.py` | Saves the first observation as `initial_state.png` (upstream never wrote it) | Yes (no effect on the episode) |
| `lib_run_single.py` | `OSTG_NO_RECORD=1`: skip guest screen recording (mp4). Screenshots and timing of the agent loop unchanged | **Yes** |
| `lib_run_single.py` | `OSTG_WAIT_BREAK` (end episode after N WAITs), `OSTG_LOOP_LOG` (log repeated actions) | No (unset) |
| `lib_run_single.py` + `mm_agents/qwen/final_state.py` (new) | `OSTG_FINAL_STATE=1`: file census before/after the episode for our judge | No (unset; added 08-31) |
| `scripts/python/run_multienv_qwen.py` | `--preserve_thinking` flag passed to the agent | Yes |
| `scripts/python/run_multienv_qwen.py` | A task whose harness crashes writes `result.txt = 0.0` + `harness_error.json` (upstream left no result, so the task silently disappeared from the tally and was retried on resume) (added 08-18) | Yes (crashed tasks count as 0 and are visible) |
| `scripts/python/run_multienv_qwen.py` | Abort on expired AWS token; worker-vs-parent signal handler | No (added 09-01; AWS not used) |

### 3.5 VM / controller

| File | Change | In paper run |
|---|---|---|
| `desktop_env/controllers/python.py` | Screenshot validation: snapshot fully decodes the PNG/JPEG (PIL `verify` + `load`) and retries a corrupt frame; upstream checks magic bytes. Also logs the HTTP body on a non-200 screenshot | **Unknown / probably not**: the paper run's host did not have the full decode until 10-03; its exact state on 08-23 was not recorded |
| `desktop_env/controllers/setup.py`, `desktop_env/desktop_env.py`, `desktop_env/server/osworld_server.service` | `OSTG_GUEST_RESTART_UNLIMITED=1`: remove systemd's restart rate limit for the guest server | No (unset; added 09-01; the service file is baked into the prebuilt image anyway) |
| `desktop_env/providers/docker/provider.py` | VM RAM / CPU from `OSWORLD_VM_RAM_SIZE` / `OSWORLD_VM_CPU_CORES` (default = upstream 4G / 4) | No (paper run's host got it 10-03; defaults identical) |
| `desktop_env/providers/aws/*`, `scripts/python/aws_reaper.py` | Instance tagging, leaked-VM cleanup | No (Docker run); not in `overlay/`, so `install.sh` keeps the upstream AWS provider |

### 3.6 Added task lists (no code)

`evaluation_examples/verified_eval100_nonproxy.json` and `verified_eval261_rest.json` split the 361 upstream tasks into
the two result dirs above (100 + 261 = 361, task JSONs untouched). The frozen tree also had other panels
(`verified_eval50*`, `teacher311.json`, `vlsmoke3.json`) that this run did not use; `overlay/` omits them.

## 4. What to disclose

Changes that can affect behaviour in the paper run:

1. **Multi-line typing** (`OSTG_TYPE_NO_SPLIT=1`): same keystrokes, one command instead of several.
2. **Crashed tasks score 0** with a `harness_error.json` instead of disappearing.
3. **No guest video recording** (`OSTG_NO_RECORD=1`).
4. **Request**: `chat_template_kwargs` carries `enable_thinking` / `preserve_thinking`; client also reads `reasoning`.
5. **`get_local_file` rewritten** (same file read for the one Verified task that uses it).

Everything else is either upstream-identical, gated by an unset flag, or not on the Qwen/Docker path. Task JSONs,
evaluators used by Verified tasks, prompts, image processing and the VM image are upstream.

## 5. Known gaps

- The 08-23 tree was never committed; the snapshot is from 09-30 and from a second eval host. The paper run's host's tree matched
  it in 22 of 25 files at the 10-03 check (differences: `controllers/python.py`, `providers/docker/provider.py`,
  `mm_agents/qwen/images.py`'s later `OSTG_MIN_PIXELS`). The exact `controllers/python.py` on 08-23 is unknown.
- Changes dated after 08-23 (08-28 dialect / max-pixels, 08-29 reasoning effort, 08-31 final-state, 09-01 crash
  fixes, 10-03 sync) are all gated or off the Docker path, so they do not change this run's behaviour even though
  they appear in the snapshot.
