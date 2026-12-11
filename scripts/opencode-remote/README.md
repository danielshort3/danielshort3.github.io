# OpenCode website gateway

This directory is the canonical source for the website gateway and mobile client. The Windows service runs a deployed copy from `C:\Users\clopt\Documents\coding\Personal_Projects\opencode_remote`. Its existing `host_service.py` loads the protected credentials and starts the gateway on `127.0.0.1:4096`. The private OpenCode backend listens on `127.0.0.1:4097` and connects to Strata on `127.0.0.1:8080`.

The website issues a 60-second, single-use administrator ticket. A form POST to `/opencode-embed` exchanges it for a one-hour, host-only, Secure, HttpOnly, partitioned session. Including `view=mobile` opens `/website-chat`; omitting that field opens the native workspace. Fresh tickets for the same administrator renew the shared embedded session. The mobile page makes same-origin requests through the existing authenticated API proxy. Full workspace opens the current native session inside the iframe. A POST from the website to `/opencode-embed/logout` revokes embedded access and acknowledges completion to the parent page. The standalone `/opencode-launch` flow has its own cookie.

The gateway serves only the explicitly listed mobile assets. Both interfaces retain the same administrator authentication, request origin validation, and native management restrictions. Administrators share the existing PC profile and Windows permissions. Model selection comes from that OpenCode profile, with Strata selected for a new mobile chat.

The desktop panel keeps End session and Expand/Restore in one compact toolbar. Expanding fills the browser viewport and keeps the same iframe, so the conversation and draft stay intact. Mobile already uses the available viewport and has an End session control in its header.

`GET /website-model-status` requires the existing administrator cookie. It permits credentialed reads from the exact website origin, in addition to the same-origin mobile client; no other proxy routes gain cross-origin access. The dependency-free `strata-status.cjs` reader combines localhost `/v1/status` with a bounded tail of the existing Strata engine log. It returns only fixed stage labels and elapsed time. Strata does not expose a model-loading percentage, so the interface shows four loading stages and an animated active stage. Readiness is confirmed by Strata itself. Idle unloads are reflected without waking the model. No raw logs, local paths, prompts, or credentials are sent to the browser.

End session requests immediate model release only after revoking the ending session and confirming no other unexpired gateway session remains (including another browser signed in as the same administrator). Session launches and explicit closes are serialized during this decision. `opencode-idle.cjs` checks all active OpenCode agents, every page of sessions and every undelivered inbox, then rechecks active agents. Active tools, queued messages, partially admitted requests, errors, and incomplete checks prevent release. An interrupted mutating proxy request or a forwarded client WebSocket message (including terminal input) makes immediate release uncertain for that gateway process; closing the transport cannot prove the action ended. The ordinary Strata idle policy remains available. Browser closure, session expiry, and ticket renewal do not initiate immediate release.

`strata-unload.cjs` calls only the private `POST /v1/unload-if-idle` operation. The version-checked `strata_idle_unload_patch.py` installs this guarded operation into Strata 0.1.75.2 with an original-source backup; it never restarts a service itself. The operation excludes concurrent admissions, loading, running work and queues while releasing the model engine and vision encoder. The gateway requires its `website-idle-v1` acknowledgement and never falls back to the stock unload endpoint. Unknown or upgraded Strata source must be reviewed before repatching; absent safeguards leave immediate release disabled. Lazy loading and the existing automatic idle timer stay unchanged. The website acknowledgement distinguishes successful release from a safe skip or an unconfirmed result.

Run these checks from the repository root after changing the gateway or client.

```powershell
npm ci --prefix scripts/opencode-remote
npm test --prefix scripts/opencode-remote
python -B scripts/opencode-remote/strata_idle_unload_test.py "C:\Users\clopt\AppData\Local\Recovered Programs\Applications\Strata\Control 0.1.75.2\serve\server.py"
node --check scripts/opencode-remote/mobile/app.js
node --check scripts/opencode-remote/mobile/render.js
node tests/tools/opencode-mobile.browser.cjs
```

The browser script uses the repository's Playwright development dependency and mocked API responses. Live Chrome verification separately confirms the website administrator flow and a reply from the PC.

To deploy approved changes, copy `gateway.cjs`, `strata-status.cjs`, `strata-unload.cjs`, `opencode-idle.cjs`, the test files, and the `mobile` directory's assets into the same relative locations under the Windows runtime directory. Restart the **OpenCode Website Gateway** scheduled task after its old process has stopped and confirm that port 4096 is listening again. The website's launcher and CSP changes have a separate website deployment. The runtime's `python host_service.py check` confirms that its private backend returns 401 anonymously and 200 with host authentication.

Mobile QA covers the administrator flow through the real website, a prompt and streamed reply, session history and older messages, project and model selection, attachments, cancellation, and the Files, Changes, and Activity views. Check that permission requests and questions are visible and actionable. Verify the safe renderer with HTML-like model text, links, code blocks, choice fields, conditional fields, and failed submissions. Check a narrow phone viewport with the keyboard open, then open Full workspace and end the embedded session. For a Strata test, match the displayed reply to the PC's session model and local inference counters.

For the guarded Strata operation, run the patcher against the installed `serve/server.py` first without `--apply` to validate its exact source, then with `--apply` to back up and install. Restart only the idle Strata API, with its model already unloaded and admission/work counters zero; keep the OpenCode backend running so its queued work is undisturbed. After restart, verify the new endpoint and the gateway guard before relying on immediate release. Do not remove queued user work to make a test pass.
