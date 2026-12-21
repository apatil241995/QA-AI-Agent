# Evaluation cases

Generated from `evals/cases` by `python -m evals cases`. Edit the JSON files, not this.

## Python: 8 with a known bug, 4 without

### [celery/celery#10756](https://github.com/celery/celery/pull/10756) (not confirmed)

Fix(utils): don't cut regen iteration short when consumed elsewhere mid-loop. Merged 2026-10-03. 

- **Bug:** `_regen.__iter__` takes its source iterator once, at the start. If `map()` is called while a loop is still going through cached items, the source is replaced but the loop keeps pulling from the old one, so later items skip the mapped function and some group tasks stay unstamped. [`celery/utils/functional.py:247-262`](https://github.com/celery/celery/blob/b8e79b4d4451db95ff30e9f7f0c3c8b33be6c708/celery/utils/functional.py#L247-L262) (https://github.com/celery/celery/pull/10823)

### [celery/celery#10769](https://github.com/celery/celery/pull/10769) (not confirmed)

Fix countdown, expiration, and Beat intervals across DST transitions. Merged 2026-10-06. 

- **Bug:** `remaining()` now adds elapsed seconds to the start and only then rounds for `relative=True`. Across a DST change the elapsed-time end lands on a different wall-clock day or hour than intended, so rounding to the day gives the wrong end and Beat runs a daily relative schedule at the wrong time. [`celery/utils/time.py:239-244`](https://github.com/celery/celery/blob/8518dfcbd2a333e3ffdd0b82e07ae12ff327e39c/celery/utils/time.py#L239-L244) (https://github.com/celery/celery/pull/10818)

### [openai/openai-agents-python#4736](https://github.com/openai/openai-agents-python/pull/4736) (not confirmed)

fix(sessions): preserve concurrent writes during compaction. Merged 2026-09-07. 

- **Bug:** The runner looks up private `_get_items_with_generation` and `_add_items_with_generation` methods on the session. `EncryptedSession` forwards unknown attributes to the session it wraps, so the runner reads and writes the inner compaction session directly: new items are stored in plain text, and decryption and expiry filtering are skipped. [`src/agents/run_internal/session_persistence.py:205-212`](https://github.com/openai/openai-agents-python/blob/06a290b200690f16d990c6e6dfeb8d4d17bf90f9/src/agents/run_internal/session_persistence.py#L205-L212), [`src/agents/run_internal/session_persistence.py:228-237`](https://github.com/openai/openai-agents-python/blob/06a290b200690f16d990c6e6dfeb8d4d17bf90f9/src/agents/run_internal/session_persistence.py#L228-L237), [`src/agents/extensions/memory/encrypt_session.py:137-138`](https://github.com/openai/openai-agents-python/blob/06a290b200690f16d990c6e6dfeb8d4d17bf90f9/src/agents/extensions/memory/encrypt_session.py#L137-L138) (https://github.com/openai/openai-agents-python/pull/4917)

### [pydantic/pydantic#13518](https://github.com/pydantic/pydantic/pull/13518) (not confirmed)

Use constant-time comparison for `SecretStr` and `SecretBytes` types. Merged 2026-07-29. 

- **Bug:** Comparing two `SecretStr` values raises TypeError when either contains a non-ASCII character, because `secrets.compare_digest` only accepts str arguments that are pure ASCII. Before this PR the comparison returned True or False. [`pydantic/types.py:1887-1891`](https://github.com/pydantic/pydantic/blob/ae9ad4a4a061c801c7f2729da41942e575a7785b/pydantic/types.py#L1887-L1891) (https://github.com/pydantic/pydantic/pull/13537)

### [streamlit/streamlit#16207](https://github.com/streamlit/streamlit/pull/16207) (not confirmed)

\[fix] Enforce upload size limit while streaming body. Merged 2026-07-29. 

- **Bug:** `limited_receive` reads from the raw `request.receive()` channel. If a middleware has already read and cached the body on the same request, nothing more arrives on that channel, so the upload waits forever. [`lib/streamlit/web/server/starlette/starlette_routes.py:742-768`](https://github.com/streamlit/streamlit/blob/79aa87491a83243a47941f335ac39834711f4438/lib/streamlit/web/server/starlette/starlette_routes.py#L742-L768) (https://github.com/streamlit/streamlit/pull/16709)

### [apache/superset#42796](https://github.com/apache/superset/pull/42796) (not confirmed)

fix(embedded): redact database errors in API responses to guest users. Merged 2026-08-10. 

- **Bug:** `json_error_response` now looks up the current user for every error response. A user loader that raises when a request has no valid credentials makes the error handler itself fail, so the intended status, such as 401 or 404, is lost and the client gets a bare 500. [`superset/utils/error_sanitization.py:78-85`](https://github.com/apache/superset/blob/c223bf86d624c5a3bac9e4621d00078a69d19402/superset/utils/error_sanitization.py#L78-L85), [`superset/views/error_handling.py:84-90`](https://github.com/apache/superset/blob/c223bf86d624c5a3bac9e4621d00078a69d19402/superset/views/error_handling.py#L84-L90) (https://github.com/apache/superset/pull/43834)

### [vllm-project/vllm#52314](https://github.com/vllm-project/vllm/pull/52314) (not confirmed)

\[Observability] log sub process killing in process manager force kill. Merged 2026-09-30. 

- **Bug:** The new log line calls `child.name()`, which raises `psutil.NoSuchProcess` if the child has exited since the list was made. Only `ProcessLookupError` is suppressed, so `kill_process_tree` stops there and leaves the remaining children and the target process running. [`vllm/utils/system_utils.py:222-229`](https://github.com/vllm-project/vllm/blob/287fa57e52d2dbf3d25d826b4cc540d8e32b1bc3/vllm/utils/system_utils.py#L222-L229) (https://github.com/vllm-project/vllm/pull/59984)

### [pydata/xarray#11696](https://github.com/pydata/xarray/pull/11696) (not confirmed)

Don't count the padding in the indices of rolling argmin/argmax. Merged 2026-10-11. 

- **Bug:** Rolling and cumulative argmin/argmax return negative indices at the array edges when a real value equals the padding value (inf, True or the largest integer). The reduction then picks a padded position, and subtracting the pad count gives an index below zero. [`xarray/computation/rolling.py:783-790`](https://github.com/pydata/xarray/blob/5c3d68e388dae6d0fc0245e2c3de857e560e5c78/xarray/computation/rolling.py#L783-L790) (https://github.com/pydata/xarray/pull/11900)

### [celery/celery#10570](https://github.com/celery/celery/pull/10570) (not confirmed)

fix(worker): bound already-open broker sockets before connection teardown (GH-9705). Merged 2026-09-07. Believed sound: in the three months since the merge, every added line has stayed unchanged on the main branch, and no later PR or issue reports a problem with it.


### [streamlit/streamlit#16284](https://github.com/streamlit/streamlit/pull/16284) (not confirmed)

\[fix] Make the cache_data hash sample seed configurable (#14622). Merged 2026-08-07. Believed sound: in the four months since the merge, every added line has stayed unchanged on the main branch, and no later PR or issue reports a problem with it.


### [pydata/xarray#11532](https://github.com/pydata/xarray/pull/11532) (not confirmed)

Fix alignment and copy of transposed CoordinateTransformIndex-backed arrays. Merged 2026-08-19. Believed sound: in the four months since the merge, every added line has stayed unchanged on the main branch, and no later PR or issue reports a problem with it.


### [pydata/xarray#11552](https://github.com/pydata/xarray/pull/11552) (not confirmed)

ENH: Support DataTree in apply_ufunc. Merged 2026-09-09. Believed sound: in the three months since the merge, every added line has stayed unchanged on the main branch, and no later PR or issue reports a problem with it.


## Typescript: 8 with a known bug, 4 without

### [excalidraw/excalidraw#11974](https://github.com/excalidraw/excalidraw/pull/11974) (not confirmed)

feat(packages/excalidraw): support rendering into another document. Merged 2026-08-26. 

- **Bug:** `useOutsideClick` now returns early when the ref is empty. The dropdown content is mounted after the effect has run, and nothing runs the effect again, so the listeners are never added and clicking outside no longer closes the main menu or the More tools menu. [`packages/excalidraw/hooks/useOutsideClick.ts:26-31`](https://github.com/excalidraw/excalidraw/blob/20f0b88ecf82ec4307ee014587f3ab07c6b6cc86/packages/excalidraw/hooks/useOutsideClick.ts#L26-L31), [`packages/excalidraw/components/dropdownMenu/DropdownMenuContent.tsx:41-56`](https://github.com/excalidraw/excalidraw/blob/20f0b88ecf82ec4307ee014587f3ab07c6b6cc86/packages/excalidraw/components/dropdownMenu/DropdownMenuContent.tsx#L41-L56) (https://github.com/excalidraw/excalidraw/pull/12053)

### [honojs/hono#5205](https://github.com/honojs/hono/pull/5205) (not confirmed)

fix(etag): stabilize digest across stream chunks. Merged 2026-08-10. 

- **Bug:** The start of a pending chunk is kept with `value.subarray()`, which shares the producer's memory. A stream that reuses one buffer overwrites those bytes before they are hashed, so different bodies can get a wrong or equal ETag. [`src/middleware/etag/digest.ts:53-54`](https://github.com/honojs/hono/blob/15eb50bf39e4e93ae13514f735353140f257f911/src/middleware/etag/digest.ts#L53-L54) (https://github.com/honojs/hono/pull/5239)

### [nestjs/nest#17430](https://github.com/nestjs/nest/pull/17430) (not confirmed)

fix(core): share existing singleton providers with lazily loaded modules. Merged 2026-08-11. 

- **Bug:** The early return for lazy loading treats 'already registered' as 'already initialised'. Dynamic modules listed in imports are registered before they are scanned, so a lazily loaded module's dynamic imports are skipped and their providers are never created. [`packages/core/scanner.ts:113-119`](https://github.com/nestjs/nest/blob/07410071df6951454e9385d035188178273868ed/packages/core/scanner.ts#L113-L119) (https://github.com/nestjs/nest/pull/17464)

### [nuxt/nuxt#35699](https://github.com/nuxt/nuxt/pull/35699) (not confirmed)

feat(nuxt): support grouping folders in component directories. Merged 2026-07-19. 

- **Bug:** index now counts positions in `componentPrefixParts`, which leaves out grouping folders, but the check for repeated names still reads `prefixParts` at that index. Inside a grouping folder it compares the wrong folders, so `components/(admin)/user/user/User.vue` is named user-user instead of user. [`packages/nuxt/src/core/utils/names.ts:36-48`](https://github.com/nuxt/nuxt/blob/98baab1f871cca131d2ed7646aabe91a3fd62cdf/packages/nuxt/src/core/utils/names.ts#L36-L48) (https://github.com/nuxt/nuxt/pull/36195)

### [nuxt/nuxt#36459](https://github.com/nuxt/nuxt/pull/36459) (not confirmed)

fix(nuxt): resolve anchor hrefs through the router. Merged 2026-10-05. 

- **Bug:** `isRootedPath` only looks at the raw second character. URL parsers drop tabs and newlines, so a value like `'/<tab>/example.com'` points to another host but is treated as a path on this site, which also skips the checks for absolute and script URLs. [`packages/nuxt/src/app/utils.ts:16-24`](https://github.com/nuxt/nuxt/blob/8b41ef408befeec3fc15c39ee2754a9cd4e6807f/packages/nuxt/src/app/utils.ts#L16-L24) (https://github.com/nuxt/nuxt/pull/36617)

### [remix-run/react-router#15859](https://github.com/remix-run/react-router/pull/15859) (not confirmed)

fix(dev): reload edited .env values on dev server restart. Merged 2026-12-03. 

- **Bug:** `loadDotenv` now deletes the values it set earlier before it loads again. Prerendering starts a Vite preview server in the same process, and that defaults to production mode, so in a build with another mode such as staging the `.env.staging` values are replaced by the `.env.production` ones. [`packages/react-router-dev/vite/load-dotenv.ts:25-52`](https://github.com/remix-run/react-router/blob/94205868c0528862b8148240aaad91a37bdb0544/packages/react-router-dev/vite/load-dotenv.ts#L25-L52), [`packages/react-router-dev/vite/plugins/prerender.ts:544-552`](https://github.com/remix-run/react-router/blob/94205868c0528862b8148240aaad91a37bdb0544/packages/react-router-dev/vite/plugins/prerender.ts#L544-L552) (https://github.com/remix-run/react-router/pull/15869)

### [strapi/strapi#27440](https://github.com/strapi/strapi/pull/27440) (not confirmed)

Preserve special characters in filter and search values. Merged 2026-08-26. 

- **Bug:** Without the encoding step, a boolean filter value stays the boolean false instead of becoming the string 'false'. The check `if (!value) return` then drops it, so filtering a boolean field by false does nothing. [`packages/core/admin/admin/src/components/Filters.tsx:189-194`](https://github.com/strapi/strapi/blob/21ab08469b9a9429fa6695fcd0656d9d0f0eaf68/packages/core/admin/admin/src/components/Filters.tsx#L189-L194) (https://github.com/strapi/strapi/pull/27938)

### [colinhacks/zod#6387](https://github.com/colinhacks/zod/pull/6387) (not confirmed)

feat(v4): parse input containing reference cycles. Merged 2026-08-16. 

- **Bug:** `isRecursive` reads every property of a schema definition to look for cycles. For schemas with a default, `defaultValue` is a getter that calls the user's factory, so the walk runs the factory an extra time, with any side effects it has. [`packages/zod/src/v4/core/memoizer.ts:64-71`](https://github.com/colinhacks/zod/blob/44b363361fe5203bfc829b574e71a0fc02e9a00c/packages/zod/src/v4/core/memoizer.ts#L64-L71) (https://github.com/colinhacks/zod/pull/6500)

### [excalidraw/excalidraw#11839](https://github.com/excalidraw/excalidraw/pull/11839) (not confirmed)

feat(packages/excalidraw): add `props.className`. Merged 2026-08-05. Believed sound: in the four months since the merge, every added line has stayed unchanged on the main branch, and no later PR or issue reports a problem with it.


### [honojs/hono#5166](https://github.com/honojs/hono/pull/5166) (not confirmed)

fix(jsx): handle useSyncExternalStore subscription and snapshot changes. Merged 2026-07-26. Believed sound: in the five months since the merge, every added line has stayed unchanged on the main branch, and no later PR or issue reports a problem with it.


### [nestjs/nest#17162](https://github.com/nestjs/nest/pull/17162) (not confirmed)

feat(core,common,platform-fastify): add query http method support. Merged 2026-08-14. Believed sound: in the four months since the merge, every added line has stayed unchanged on the main branch. A later PR (nestjs/nest 17798) checked this code and found nothing to change.


### [nuxt/nuxt#33260](https://github.com/nuxt/nuxt/pull/33260) (not confirmed)

feat(nuxt): add `enabled` option to AsyncData. Merged 2026-07-15. Believed sound: in the five months since the merge, every added line has stayed unchanged on the main branch, and no later PR or issue reports a problem with it.

