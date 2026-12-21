# Agent Studio and video calls at 1122 Academy

[Open Agent Studio](http://127.0.0.1:1122/admin) · [Open the local call](http://127.0.0.1:1122/) · [Watch the recorded test](../output/1122-call-demo.mp4) · [English captions](../output/1122-call-demo.en.srt) · [Speaking close-up](../output/1122-sami-speaking.mp4) · [Expression preview](../output/1122-sami-expressions.mp4)

Sami is a fictional male AI guide in a 1122 polo. He can talk about the academy, help you think through a project, or have an ordinary conversation. The call uses English. Each new call starts with an empty conversation and the saved profile for that agent.

## On this computer

Run these commands from the project root if the app is stopped.

```sh
cd /home/abn/project/viduS3
npm start
```

Open [127.0.0.1 on port 1122](http://127.0.0.1:1122/) in a current Chrome or Chromium browser. Select **Start call**. Grant microphone access when prompted. The camera is off by default and only shows you a preview. The link works on the computer running the server.

- Speak and pause briefly. If the mic is unavailable, type in the conversation panel. You can mute before joining.
- Try “I'm Nora. Do I need a degree to apply?” followed by “What should I do first?” You can switch topics mid-call.
- Select **Interrupt**, press **Esc**, or send a new message to stop an answer. Strong speech can also interrupt playback on echo-cancelled devices. Headphones help with echo.
- Use the call controls to mute either side, preview your camera, toggle captions, expand the video or hang up. **Call settings** lists available inputs and includes a sound check.
- The transcript remains in the tab after hang-up. Download it as text before leaving the page or starting another call if you want a copy.

If the default port is already serving this app, open the existing link. To use another port, run `npm start -- --port 8112` and open http://127.0.0.1:8112/. Stop a foreground server with Ctrl+C.

### Microphone response time

All agents share a local Whisper recognizer. On a compatible NVIDIA GPU, it warms up when the server starts and begins transcribing after 200 ms of silence. The app waits for 520 ms of silence before sending the transcript to the agent. If you resume speaking during that pause, the app keeps the full recording for this turn and allows 660 ms at the next pause. Unconfirmed transcripts never reach the agent.

GPU recognition requires CUDA 12, cuDNN 9, float16 support and at least 1,152 MiB of free GPU memory at startup. If GPU recognition is unavailable or fails, the server uses the CPU and transcribes after the pause. Set `CALL_WHISPER_DEVICE=cpu` before starting the server to force CPU transcription without changing voice playback.

## Web research and screen sharing

Ask by voice or type. The agent uses its knowledge base, relevant public links and the thread of the conversation. For a detailed question, it explains the evidence, examples and any gaps. You can ask for a shorter answer.

| Try saying | What happens |
| --- | --- |
| “Share your screen.” | The agent opens a Brave tab for this call. A new tab offers shortcuts to relevant sources. |
| “Go to docs.python.org and search for logging. Open the logging guide and highlight a simple example.” | The agent searches the site, inspects the results, follows a link and highlights the section. |
| “Type Dubai in the search box.” Then “Press Enter.” | The agent fills a field and submits the search on your next instruction. |
| “Open the menu and choose English.” | The agent checks the available controls after each step. |
| “Search the web for the latest admissions dates. What is confirmed?” | The conversation provider searches and the agent checks public evidence. Links appear beside the answer. |
| “Use only the sources I shared. Compare both options.” | The agent uses the links you supplied during this call and skips a wider search. |
| “Show me how to apply.” | Sami opens the application page in a dedicated Brave tab. |
| “Show me the second source.” | The agent brings the second link from the last set of sources on screen. |
| “Show me a summary of the steps.” | Brave displays the agent’s answer as local call notes. |
| “Scroll down”, “Zoom in”, “Go back” or “Reload” | The agent adjusts the view or navigates the tab’s history. |
| “Stop sharing.” Then “Resume sharing.” | The video returns to the main view. Resuming restores the same tab, including scroll position and form entries. |
| “Close the Brave tab.” | The agent discards that tab and its session. Your next share opens a fresh tab. |

Use the **screen button** beside captions to start or stop sharing. **Stop sharing** works while a page is loading. When a tab is paused, use **Resume sharing** to return. To discard it, choose **Close tab** in the three-dot menu or say “Close the tab.”

**Click or tap the shared page** to follow links, choose options and fill fields. A blue outline shows the control the agent is about to use. Scroll with a wheel or swipe, move the presenter inset by tapping it, and use fullscreen for small text. The three-dot menu accepts a public address or a search topic. It also offers **Back**, **Forward**, **Reload** and **Find**. Click the page address to open the source separately in your browser.

**Web** requests a live lookup for the next spoken or typed question. **Show** requests a visual answer. Use both together or ask naturally. A search alone keeps the presenter on screen when sharing is off. While sharing, ask to search the current site or explicitly say “Search the web” for a wider search. Paste up to three public links per message. The screen icon beside a source opens it in the call.

**Allow once** confirms a pending action, such as submitting a form or clicking a purchase button. Check the site and action before proceeding. **Cancel**, stopping the share or letting the prompt expire declines the pending action. A website can see visits, clicks and text as you enter it, even before a form is submitted. Use public information only. Handle sign-in, payment details and files in your own browser.

**Read in Brave** indicates that the browser loaded the page. **Web result** uses search evidence. **Saved link** and **Shared link** identify references the browser could not read. Sites that require sign-in or block automated viewing can be unavailable. If a search page is blocked, the agent can try the provider’s web search and identify that change beside the answer. A search within a specific site stays limited to the same host. Ask to use only the site to skip this fallback. The agent can also use saved facts and present notes. Source URLs are included when you download the transcript.

Uncheck **Allow web research** in **Call settings** to close the tab and use the saved profile and conversation for subsequent questions. Local call notes can still be displayed. Hiding a tab leaves the site running with its temporary website preferences and first-party cookies. **Close tab** clears that browsing session. Hanging up closes the isolated browser. Links and the conversation remain in the transcript.

## Manage agents

Open [Agent Studio](http://127.0.0.1:1122/admin) or select **Admin** in the call lobby. Sign in with the local administrator email and password.

- **Sami Face** is the original close-up at [the local home page](http://127.0.0.1:1122/). People using this computer can call it without an administrator login. Use information suitable for callers.
- **Sami Body** uses the seated presenter with shoulder and hand gestures. This view needs H.264 playback. Open it from the signed-in agent list.
- **New agent** creates a private agent using either view and the existing synthetic voice, or its own [custom portrait](#custom-portraits). Choose a name and a short role for the lobby. Write the definition as instructions for how to answer. The opening message is spoken at the start of every call. Leave it empty to greet callers using the agent’s name.
- **Knowledge base** accepts up to 32,000 characters of reference material per agent. Paste text or append one or more UTF-8 TXT, Markdown or CSV files using **Import text**. The resulting text is editable. Save to keep it. The browser reads the files locally and sends only the combined text to the server.
- **Web sources** accepts up to 20 public HTTPS addresses, one per line, with an 8,000-character total limit. Links in knowledge base entries also work. Include the project name and a short description next to each link to help the agent choose the right one.
- **Draft with Codex** or **Draft with Claude** sends the brief, profile fields and knowledge base to the selected setup provider. Review the proposed role, definition and greeting, then choose **Apply draft**. Your knowledge base stays intact. **Create agent** or **Save changes** commits the profile.
- **Open call** takes you to the preview. Confirm the agent, microphone and camera preferences before selecting **Start call**. A call keeps the profile and provider it started with. Edits take effect on a new call. If a profile changes while the preview is open, refresh it.
- **Edit agent** changes a profile. Original profiles keep their camera view and can be edited individually. Custom profiles can also switch views or be deleted after confirmation.

### Custom portraits

Choose **Custom portrait** under **Camera view** to give an agent its own animated likeness. Describe the agent’s appearance, upload a reference photo, or do both. Then select **Generate portrait**. Codex image generation draws a square studio portrait in about one to three minutes, and the render container checks that the face is centred and facing the camera. Select **Generate again** if you want a different result. Codex sends the description and photo to OpenAI. Use only photos you have the right to use.

Saving the agent starts the animation preparation on this computer. The editor and the agent card show its progress:

| Stage | What happens | Typical time on a 4 GB GPU |
| --- | --- | ---: |
| Rendering head and mouth poses | LivePortrait renders 1,634 poses in the offline container | 35–40 min |
| Packaging the animation | The [compiler](tools/compile_portrait.py) builds the clip sheets, mouth atlas and motion data | 12 min |
| Opening line and fast playback | The local voice prepares the greeting and the pose cache | 1 min |
| Installing | The portrait is copied to `portraits/<agent id>/` and the agent switches to it | seconds |

The agent keeps its current view until the portrait is installed. One portrait is prepared at a time. Open portrait calls share the GPU, so the job waits if memory runs short. A restarted server resumes unfinished work and keeps poses that were already rendered. If a step fails, select **Retry** in the editor.

Preparation needs Docker with GPU support, the `wan-animate-comfyui:local` image and the LivePortrait rig in `.work/call/face/lp`. Set `CALL_PORTRAIT_IMAGE` or `CALL_PORTRAIT_RIG` to use other locations. The container runs without network access, with all capabilities dropped and a read-only file system. The [rig scripts](tools/rig/) crop every portrait to the framing calibrated for Flash. New portraits use the default synthetic portrait voice.

### Roles and access

An agent can manage servers, networks, websites and platforms with credentials you give it. Open **Edit agent** and scroll to **Roles and access**.

1. Under **What may this agent do?**, describe its duties and limits, for example: “Manage the web servers. You may restart nginx. Never delete data.” The agent follows these limits in its plans. The approval step below enforces them.
2. Select **Add credential**. Choose **SSH private key**, **SSH password** or **API token**, then enter a name, host or IP address, port, user name and the secret. For an API token, enter the base address and optionally a header name. Without one, the token is sent as `Authorization: Bearer`. Use a private key without a passphrase. A dedicated account with only the rights the agent needs is safest.
3. Choose who can use the credentials. The administrator always can. Members of an organization that is assigned to the agent can, if you trust that organization. Website visitors never can. Everyone else chats normally, and the agent never describes the systems it could reach.

During a call the agent proposes one action at a time. The server classifies it with fixed rules, not the AI’s opinion:

- **Read-only** commands, such as `df -h`, `systemctl status nginx`, `docker ps`, `journalctl -n 50` or an API `GET`, run immediately. Pipes and `&&` are allowed when every part only reads.
- **Everything else** waits for the caller to choose **Approve** or **Deny** on screen. This includes `sudo`, redirection, restarts, installs, deletions, `POST` and any command the rules don’t recognise. Approvals expire after five minutes or when the caller asks something new.

Each command runs with a 90-second limit. Output is capped and secrets are removed before the AI or the browser sees it. SSH saves the server’s host key on first use and refuses to connect if it later changes. To reset a saved key, edit the credential’s host or port. **Recent activity** in the editor lists every action with its caller, target, command, mode and exit status.

Secrets are encrypted with AES-GCM using `vault.key`, which is kept next to the database. They are never shown again, sent to browsers or given to the AI provider. The provider sees credential names, hosts, user names, your notes and command output. Back up `vault.key` together with `workspace.sqlite3`. Without the key, saved secrets cannot be recovered.

### Organizations and members

1. Open [Organizations](http://127.0.0.1:1122/admin#organizations) as the administrator. Choose **New organization** and enter its name.
2. Select the agents its members can use, then select **Save access**. You can assign the same profile to multiple organizations. Updates to that profile apply to all of them on the next call.
3. Choose **Add user** and select an account option.
   - **New account** creates a platform login with a unique email and a password of at least 12 characters. Use **Copy sign-in link** and share the credentials privately. Studio does not send email.
   - **Existing user** lets you search platform accounts by email. Select the account and choose **Assign user**. Only accounts outside this organization appear. This keeps the existing password, role and other memberships.
4. Members sign in at `/admin` with one login. Their agent list combines access from all their organizations and shows each agent once. Use the organization filter to see one team's agents. Choose **Open call** to talk or type.

Removing a user from a team or deleting a team preserves the account. Access to an agent continues while any remaining membership grants it. An account with no memberships stays available in **Existing user** and can sign in again once reassigned. **Reset password** changes the member's password across all organizations and signs them out.

Members cannot change profiles, users, provider settings or website access. The administrator account is labeled in the picker. Its administrative access and login remain independent of membership. Flash’s lab controls remain administrator-only.

### Website embeds and CDN setup

Select **Website embed** on an agent card. Review the profile, knowledge and media for public use first. Anyone on an allowed website can have a conversation without signing in. Treat published material as public, including information the agent can share through its replies.

1. Enter the allowed website origins, one per line. Include the scheme and optional port. Enter `https://example.com` and `https://www.example.com` separately when both are needed. For local testing, use the actual origin of a second local website such as `http://127.0.0.1:8080`.
2. Select **Activate CDN**, then **Copy code**. Paste the script once into the website's HTML. A floating button in the bottom right opens a call on the first click. Visitors can grant microphone access or type. Ending the call returns to the button.
3. **Save websites** updates the permitted sites. **Replace link** invalidates the earlier script. **Disable CDN** disconnects existing website calls and stops new ones. Neither action changes organization membership.

The script loads a separate call frame. It uses the existing voice and local video renderer, even on a server launched with paid live mode. Website sessions have a 15-minute limit and share the server's call capacity. They cannot use the lab controller or the Brave browser. The website receives frame sizing events only. Microphone audio is transcribed on the call server and the conversation provider receives typed or transcribed questions.

#### Serving visitors on other devices

By default the script and member sign-in link point to the local machine. For Internet use, configure an HTTPS hostname you control, such as `calls.example.com`, for the call service. This hostname is separate from the customer websites listed above.

- Set `CALL_PUBLIC_ORIGIN=https://calls.example.com` in the call service environment and restart the service. Keep its listener on `127.0.0.1:1122`.
- Route that hostname through an HTTPS reverse proxy on the same machine. Forward the public Host, original Origin and Referer, and WebSocket upgrades. Only accept the configured hostname. Keep authorization, rate limits and capacity in mind before making the service public.
- For website calls alone, the proxy needs `/cdn/`, `/embed/`, `/widget/`, `/static/`, `/brand/` and `/media/`. To support member access too, forward `/admin`, `/admin/`, `/call/`, `/status` and `/ws`. The administrator signs in on the local host. Public sign-in accepts members.
- Copy the generated script again after setting the public origin. If the website has a Content Security Policy, permit the call origin in `script-src` and `frame-src`. Allow microphone access in the site's permissions policy if using voice. The frame requests the host page's origin as its referrer for the allowlist check.
- The built-in delivery route serves the loader directly. An optional CDN can proxy the hostname. Keep the HTML, API, WebSockets, tickets and publication checks uncached and preserve the frame response headers. Avoid logging temporary widget URLs. A script alone cannot run the voice or conversation backend.

Run `.venv/bin/python -m call.tests.browser_organizations` to exercise the member and two-site widget flows with temporary data, a simulated conversation provider and test media devices.

### Flash and the 42 Abu Dhabi labs

[Call Flash](http://127.0.0.1:1122/admin#call/flash) and speak or type in English. You can talk about any topic, ask for explanations and work through problems together. Flash uses an original animated portrait and a locally modeled voice based on Abdeljalil’s recordings. Only the administrator can run the lab controls.

| Request | What Flash does |
| --- | --- |
| “Show the machine inventory by lab.” | Counts configured workstations. Expand the list to see names. |
| “How many machines are reachable in each lab?” | Checks Ansible connectivity. Allow a couple of minutes for all labs. Expand a row to see unreachable machines or failed checks. |
| “In percentage, how many machines are not reachable?” | Gives the unreachable count, total and percentage. The report also shows the rate for each lab. |
| “Which lab has the highest percentage of unreachable machines?” | Compares results across labs using the machine counts for each lab. |
| “What about lab 2?” | Narrows the last reachability result to that lab when available. |
| “What if three machines came back online?” | Uses the last check to reason through the hypothetical. |
| “Check lab one, row two, seat five.” | Checks one workstation. The short form is `lab1r2s5`. |
| “Check lab 1 row 2.” | Checks just that row. You can also ask for its inventory. |
| “Restart lab 1 row 2.” | Previews a restart of every workstation in that row. The short form is `restart lab1r2`. |
| “Shut down lab number one, row number two.” | Previews a shutdown of one row. You can also type `shutdown lab1r2`. Shutdown requires exactly one row in one lab. |
| “Restart lab one and lab three.” | Previews a restart. You can also ask for all labs, one lab or one workstation. |
| “Cancel.” | Discards a pending preview. |
| “Restart status.” or “Shutdown status.” | Reports the latest request of that type dispatched since the server started. |

For reachability percentages, Flash divides the requested count by all workstations in the selection. Failed checks stay separate from unreachable machines. Without a prior check or a named target, a percentage question covers all labs. Flash can reuse the last reachability check in this call for two minutes. Say “check again” for a fresh result. For analytical follow-ups the conversation provider can receive aggregate counts by lab, the selected scope and the age of the check. The controller keeps workstation lists, addresses and approval codes out of that context.

Restarts and shutdowns can interrupt active users and lose unsaved work. Edit the lab and row numbers in a suggested request before sending it. Review the action and expand **View targets** to check the workstation list. Within two minutes in the same call, select **Confirm restart** or **Confirm shutdown**, or say the matching phrase followed by the four displayed digits. A new question discards the preview. A dispatched action continues after hang-up. Shutdown results count requests acknowledged by Ansible. Check unconfirmed machines before trying again.

Only the installed Flash portrait can use the lab controls. They run on the server through the configured SSH key and verified host key. The server must be on the campus network or connected to the VPN. It passes a fixed helper to the Ansible controller, restricts the preflight to inventory workstations under the three lab groups and rechecks the target addresses and playbook before dispatch. The local controls handle recognized requests independently of the conversation provider and browser. Flash can consult public sources for answers. Website interactions, general SSH or API operations through **Roles and access**, and exam administration are disabled for Flash.

Restarts use the verified `reboot.yml`. For shutdown, the helper supplies a temporary playbook using [community.general.shutdown](https://docs.ansible.com/projects/ansible/latest/collections/community/general/shutdown_module.html) from the controller’s installed Ansible collection. Both actions use an explicit workstation list, verify it with [`--list-hosts`](https://docs.ansible.com/projects/ansible/latest/cli/ansible-playbook.html#cmdoption-ansible-playbook-list-hosts) and share a lock.

Keep the prepared media private as described below. To restore this profile on another configured installation, put its complete private folder under `portraits/flash/` and run `npm run admin:setup -- --portrait flash call/flash/profile.json`. The matching card template is in `call/flash/details.json`.

### Private AI portraits

An installed **AI portrait** has its own animated likeness and a synthetic English voice. Select **Open call** on its card. Inside the call, select a topic to fill in a suggested question. You can edit it before sending, type your own question or speak normally. **Contact** opens the professional email, personal website, LinkedIn and GitHub. Nothing is sent on your behalf. Confirm hiring decisions, commercial commitments and fundraising details with the person directly.

Use **Edit agent** to maintain the role, instructions, opening message, provider and reference facts. Keep dates and sources with the facts. Agents check linked sites on demand. A lookup leaves the saved knowledge base unchanged. Personal portraits retain their own appearance when edited. If you delete one, its call and media routes become unavailable. The underlying portrait files remain on the computer.

Portraits are available to the administrator, assigned members and visitors using an enabled website embed. The browser receives the portrait and animation assets. The private voice model stays on the server. The conversation provider receives the same profile text and typed or transcribed questions as for the other agents. A short synthetic opening can be prepared once to reduce startup delay. The app checks both the spoken text and the voice profile against the saved opening. Caller speech and generated answers stay out of that cache.

For backup, keep the **entire** private workspace together, including `workspace.sqlite3` and its sibling `portraits/` folder. The latter holds the source photo, 24 or 46 local head and expression clips, 466 speech poses and transitions, the timing files, contact information, conversation starters and pronunciation hints. Do not include these in public project exports. A prepared portrait can be registered on a new installation with `npm run admin:setup -- --portrait <id> <profile.json>` after placing the matching compiled files in `portraits/<id>/` inside the workspace. The import refuses to overwrite an existing profile. A single JPEG requires offline animation preparation first.

The rendering uses the same [3D preparation and speech timing](docs/face.md) as the face player, with an appearance model derived from the supplied photo. A signed-in link ending in `/admin#call/<id>` returns to that agent after login. Keep the administrator credentials private.

#### Private portrait voices

The default portrait voice blends Kokoro am_onyx and am_michael. A portrait with `"voice": "sampled"` in its private `details.json` uses the matching `voice.npz`. The introduction and replies are AI-generated. The speaker’s accent, timing and pronunciation can vary from the recordings.

[LuxTTS](https://github.com/ysharma3501/LuxTTS) profiles generate English speech directly from features derived from an English recording. The [local synthesizer](portrait_tts.py) uses the [ONNX implementation](https://github.com/ningyos/luxtts-onnx) and returns 24 kHz mono audio. It keeps all four generation steps and runs only the audio output needed by the player. The [fast alignment step](portrait_ctc.py) uses a local [Tiny Aligner](https://github.com/krmanik/tiny-aligner) model to check for missing words and time mouth movements. [PocketSphinx](https://github.com/cmusphinx/pocketsphinx) and timing estimates based on vowels and speech energy provide fallbacks.

Keep `voice.npz`, `opening.json` and `brave-*.json` private. The first contains sensitive acoustic data and encoded speech sounds. The JSON files hold the generated introduction and fixed confirmations for sharing, scrolling and closing the tab. The browser receives the audio and animation for playback. The conversation provider receives neither the recordings nor their voice features.

Opening the signed-in portrait lobby starts the [speech worker](portrait_voice.py) with synthetic input. It releases the models after two minutes if nobody joins, or when the last call closes. The prepared greeting can play while the conversation provider connects. Each call keeps up to 16 voiced phrases in memory for repeated lines and clears them on hangup. Interrupting a reply drops its queued audio and lets LuxTTS stop between generation steps. With limited GPU memory, the same voice can run on the CPU. Long replies may then take longer to generate than to play.

After the normal call setup, restore a LuxTTS portrait’s public models and alignment dependencies from the project root.

```sh
.venv/bin/python -m pip install -r call/requirements-portrait.txt
.venv/bin/python -m call.tools.lux_models --optimize
```

The [installer](tools/lux_models.py) verifies the public model checksums and prepares a smaller GPU decoder and a 24 kHz vocoder. The optional `--optimize` flag installs the alignment model and caches the CPU graphs. On Linux x86-64, the worker can run the full-precision decoder with [OpenVINO](https://github.com/openvinotoolkit/openvino) when CUDA memory is limited. ONNX Runtime remains available if that accelerator fails.

For a Linux machine with an NVIDIA SM 7.5 GPU, the [optional CUDA decoder](tools/lux_flow.cu) can reduce the time to generate each phrase. It was tested on a GTX 1650 Ti. Install the CUDA 12 toolkit with `nvcc` and cuBLAS, then run the following from the project root after the model setup above.

```sh
npm run setup:call -- --gpu
.venv/bin/python -m call.tools.lux_cuda
```

The build reads only public weights and writes `lux-flow-v1.so` and `lux-flow-v1.bin` to the local model directory. Build these on the target machine. Existing voice references need no changes.

To reduce CUDA startup time, prepare the text encoder once on the target GPU. This optional command uses the GPU runtime installed by `setup:call -- --gpu` and the verified encoder already on disk. It writes `text_encoder.cuda.ort` and makes no downloads. Rerun it if you change the runtime, model or hardware.

```sh
gpu="$PWD/.work/call/accel"
PYTHONPATH="$gpu${PYTHONPATH:+:$PYTHONPATH}" \
LD_LIBRARY_PATH="$gpu/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  .venv/bin/python -m call.tools.lux_models --cache-gpu
```

On a GTX 16-series machine that also runs graphics applications, the optional [Vulkan decoder](tools/lux_vulkan.cpp) can keep speech accelerated when CUDA has little free memory. It reuses `lux-flow-v1.bin`. After building the CUDA decoder, install a C++17 compiler, Vulkan development headers and `glslangValidator` (Ubuntu packages `g++`, `libvulkan-dev` and `glslang-tools`). Use a Vulkan 1.2 driver with 16-bit storage, FP16 arithmetic, 32-lane subgroups and memory budget reporting.

```sh
.venv/bin/python -m call.tools.lux_vulkan
```

Restart the call server after installation. With both optional decoders installed, the worker chooses a mode at startup based on the free memory reported by `nvidia-smi`.

| Free GPU memory | Decoder | Text encoding and audio output |
| --- | --- | --- |
| 680 MiB or more | CUDA with resident weights | GPU |
| 448–679 MiB | CUDA with a 16 MiB buffer for weights | GPU |
| 240–447 MiB | CUDA with a 16 MiB buffer for weights | CPU |
| 80–239 MiB | Vulkan with two 2 MiB buffers for weights | CPU |
| Below 80 MiB | CPU | CPU |

The worker checks for recovered memory during a call. If a low-memory decoder is already speaking, it prepares faster stages in the background using synthetic data and switches between phrases. A missing build or insufficient driver budget leaves the portable decoders available. The CPU path can be slow when other programs are rendering. On this laptop, leaving 680 MiB of GPU memory free produced the shortest waits. See [measured timings](../output/abdeljalil-speech-speed.md).

To measure a portrait locally, replace `AGENT_ID` with the installed portrait ID. Run this between calls so the benchmark has its own GPU memory.

```sh
gpu="$PWD/.work/call/accel"
PYTHONPATH="$gpu${PYTHONPATH:+:$PYTHONPATH}" \
LD_LIBRARY_PATH="$gpu/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  .venv/bin/python -m call.tools.benchmark_speech AGENT_ID
```

The [benchmark](tools/benchmark_speech.py) reports model startup, the first phrase and the median for 12 different warm phrases. It includes mouth timing and excludes provider and browser delays. A real-time factor below 1 means generation finished faster than playback. It saves no audio and sends no requests to the conversation provider. Set `CALL_GPU=off` to measure the CPU path.

For faster local playback, the browser can load the mouth poses needed for the greeting first. After a portrait has a prepared `opening.json`, run the following optional step on the host. It uses Pillow only during preparation.

```sh
.venv/bin/python -m pip install Pillow==13.0.0
.venv/bin/python -m call.tools.prepare_speech_poses AGENT_ID
```

The [preparation tool](tools/prepare_speech_poses.py) reads the existing WebP pixels and writes `opening.poses` and `reply.poses` in the private portrait folder. Keep both files private. Together they take about 76 MiB for a 466-pose portrait. Playback downloads them only for the signed-in portrait. The original atlas remains the fallback if a cache is absent or older than its source. Rebuild the cache after replacing the opening or motion assets.

To prepare a new reference offline, select a clean 2.5 to 6.9 second clip of one consenting speaker in English, saved as 24 kHz mono 16-bit PCM WAV. Put the exact words from the clip in a UTF-8 text file. Use a fresh private folder to audition the result before replacing a voice.

```sh
.venv/bin/python -m call.tools.prepare_portrait_voice sample.wav words.txt .work/voice-preview
```

Copy the resulting `voice.npz` to the private portrait directory when ready. Changing the voice invalidates its prepared lines. Original recordings and transcripts should remain outside the web assets.

Older profiles with a speaker embedding use Kokoro timing and [Chatterbox Turbo ONNX](https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX) conversion. For those profiles, run `.venv/bin/python -m call.tools.portrait_models`. The [installer](tools/portrait_models.py) verifies checksums and extracts the speech tokenizer. Local `*.ort` files are optional machine-specific caches. Leave them behind when moving to different hardware.

### Connect providers

In [Settings](http://127.0.0.1:1122/admin#settings), select **Connect** to use this computer’s CLI sign-in. When a provider needs authentication the server starts its browser login. If that window does not appear, sign in from a terminal with `codex login` or `claude auth login`, then refresh the connections. **Connected** reflects the local account status. The account still needs network access and available usage. **Disconnect** removes access for this workspace only.

Choose a provider for **Agent setup** and another or the same one for **Conversations**, then save changes. Each agent can use the conversation default or select an explicit provider. The app does not silently switch providers on failure. Codex is the initial default. Both providers can be used independently.

### Local administrator and storage

On a fresh installation run `npm run admin:setup` once. To replace a forgotten login, run `npm run admin:setup -- --reset` from the local project directory and enter a new email and password at the prompts. Replacing the login invalidates old sessions and keeps the profiles. Sign out using the exit icon in the top bar. Sessions expire after one idle hour or eight hours total, and on server restart.

The database lives in `.work/studio/workspace.sqlite3` by default. Set `CALL_STUDIO_DIR` to a dedicated private directory for both setup and startup to move it. The server stores a salted [scrypt password hash](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html#scrypt), profile text, provider choices and connection flags. The knowledge bases are readable by the computer account that owns the database. Keep this directory private and out of project exports. Back it up separately with the server stopped. CLI sign-ins remain under the providers’ control.

## Direct the conversation

Ask naturally by voice or text. These examples work in the default close-up mode.

| Try saying | What to look for |
| --- | --- |
| “Smile and nod when you tell me what six times seven is.” | A spoken answer with a nod around “forty-two.” |
| “Shake your head if I don’t need a degree.” | A short explanation with a head shake. |
| “Tilt your head and ask me a question about coding.” | A curious look with a head tilt. |
| “Nod once without saying anything.” | A silent movement followed by listening. |

Each spoken thought can have one head direction (steady, nod, shake or tilt), one expression and one word or short phrase to emphasize. The selected provider chooses them automatically when you ask a question, following the mood of the conversation: for example concerned when you describe a problem, happy at good news and warm when it offers help.

| Expression | Face | Voice |
| --- | --- | --- |
| neutral | Relaxed, attentive | Natural melody, slight fall at the end |
| smile | Friendly smile | A little brighter and livelier |
| happy | Broad smile with raised cheeks | Higher and livelier, wider melody |
| warm | Gentle smile, soft brows | Gentle and slightly quieter |
| curious | Raised brows | Lifted melody |
| surprised | Brows high, eyes wide | Higher, with a wide melody |
| thinking | Gaze up and aside, one brow raised | Measured and a little slower |
| serious | Lowered brows | Lower and narrower, firm ending |
| concerned | Inner brows drawn up and together | Lower, softer and slower |
| blink | A blink, on request | Natural |

The voice also stresses the word in focus and rises at the end of a yes/no question. The [intonation stage](prosody.py) changes only the melody and loudness, so the speech keeps its timing and lip sync, and it works the same for the stock, converted and sampled voices. Between turns the face nods while you talk, sometimes with a warm smile, and glances up and aside while it prepares an answer. Blinks come at irregular intervals.

Portraits prepared from now on include the richer expressions. Sami and portraits prepared earlier show the closest basic expression (smile for happy and warm, serious for concerned, curious for surprised) until their poses are rendered again; their voices already use every tone. In the body view, local timing and the spoken words drive gestures, and the expression sets only the tone of the voice.

## Fresh installation

Tested on Linux with Python 3.12, Node.js 20, npm, Codex CLI 0.177.4, Claude Code 2.1.346 and Chrome. The package includes the Vidu source clips, browser assets and test recordings. Speech weights, installed dependencies, account credentials and session data are excluded. Leave room for roughly 500 MB of speech weights, plus Python packages.

1. Install [Codex CLI](https://developers.openai.com/codex/cli/) or [Claude Code](https://code.claude.com/docs/en/cli-reference) on the server’s PATH. Check [Codex authentication](https://developers.openai.com/codex/auth/) with `codex login status` or Claude with `claude auth status`. The admin page can start before either account is connected.
2. Install [Brave](https://brave.com/download/) for page reading and screen sharing. The server looks for `brave-browser`, `brave-browser-stable` or `brave` on its PATH. Alternatively, set `BRAVE_PATH` to the browser executable. Setup includes the Playwright driver.
3. In the extracted project directory run the following.

```sh
npm run setup:call
npm run admin:setup
npm start
```

Setup creates a project virtual environment, installs [the Python requirements](requirements.txt) and checks the SHA-256 digests of the speech models. Rerun the command to resume interrupted downloads. To use your own cache directories set `KOKORO_MODELS` and `CALL_WHISPER_MODEL` for both setup and start. The expected files and exact releases are in [models.py](tools/models.py).

CPU speech works without an NVIDIA GPU. On a Linux x86-64 machine with CUDA 12 libraries, `npm run setup:call -- --gpu` installs the optional ONNX GPU runtime and cuDNN separately. The app checks available VRAM, limits the CUDA arena to 900 MiB, releases the session when all callers leave and falls back to CPU when necessary. Use `CALL_GPU=off npm start` to force CPU. The GPU option is only for the voice.

### Which video mode is running?

| | Default local mode | Optional Vidu S3 live mode |
|---|---|---|
| Conversation | Selected Codex or Claude account | Same |
| Incoming speech | Local Whisper | Same |
| Reply voice | Local Kokoro or the selected private portrait voice | Same |
| Picture | Real Vidu S3 Avatar Mini takes and local phoneme timing | Fresh Vidu S3 Component video delivered through a managed Agora room |
| Network during a call | Selected provider and requested public sites | Selected provider, requested public sites, Vidu and Agora |
| Cost | Selected provider usage | Provider usage plus Vidu session charges |

The close-up uses two [Vidu S3 Avatar Mini](https://github.com/shengshu-ai/Vidu-S3) recordings of the same fictional character. The greeting, listening poses, interruptions and new replies all use one face, one background and one fixed 1122 shirt. [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) supplied the 3D facial motion during preparation. The browser replays and assembles those assets locally. No Vidu key, local diffusion model or separate avatar service is required for this mode.

The expression set is finite. Lip shapes approximate English speech. Unusual pronunciation, a busy computer, a background tab or Bluetooth latency can affect perceived sync. A cold first reply or a busy network may take several seconds. The optional live provider controls its own movement and timing. Use local mode for deliberate gestures and the fixed camera.

The [live Component API](https://platform.vidu.com/vidu-stream/doc/s3-avatar/component/introduction) is optional. It needs access to Vidu S3 Component, managed Agora RTC and sufficient Vidu credits. Supply `VIDU_API_KEY` in the server environment using a private secret manager. Keep the key out of chat, source code, browser settings, query parameters and the project ZIP. The app doesn't read a .env file. Start on a separate port for comparison.

```sh
npm ci --ignore-scripts
npm start -- --live --port 1123 --live-limit 900
```

Open http://127.0.0.1:1123/. The lobby shows a billing notice. Joining starts a billable session with a default 15-minute limit. The limit can be changed with `--live-limit` in seconds. Close the call with **End call**. If Vidu does not confirm closure, check the session in the Vidu console. The app sends the portrait, assistant text and synthetic audio to Vidu. The browser receives the scoped RTC credentials, subscribes to remote media and never publishes the caller’s microphone or camera to Agora. The [stream controller](vidu.py) waits for initialization, sends timed mono PCM16 at 24 kHz, supports interruption, requests hang-up and checks the session state. This path was tested against a local protocol simulator. A paid session was not run.

## Privacy and limits

The server binds to loopback and checks the Host and WebSocket Origin. It serves a file allowlist and turns off HTTP access logs. The original Sami Face call remains available on this computer. Other devices need the [HTTPS proxy setup](#serving-visitors-on-other-devices). Calls use the computer owner’s provider accounts.

Microphone audio goes to the local recognizer. A camera preview stays in your browser. The selected conversation provider receives the profile, including the knowledge base, plus typed or transcribed messages. Its account data controls apply. Use shareable facts only. The app does not archive calls or recordings. You can download a transcript from the call tab.

Ordinary replies, agent setup and source selection run without web tools. Codex uses a temporary read-only thread and Claude runs in restricted print mode with up to 24 recent turns of this call. A separate request to the selected provider enables only web search for live lookups. It receives the public topic and relevant public links. The conversation provider receives selected page excerpts. A lookup can add several seconds and additional provider usage. Avoid including sensitive details in search topics and URLs.

The server launches a separate Brave instance per call and streams only the selected tab. It cannot control your desktop, personal tabs or signed-in accounts. Sites and their resource hosts see requests from this computer. Access is limited to public HTTPS. Local services, files, passwords, pop-ups, downloads, cross-site form submissions and WebSockets are unavailable. Some pages depend on sign-in, embedded frames, cookies or bot checks and may fail to load.

The browser sends visible text, section headings and control labels to the conversation provider for complex tasks. The provider chooses one action at a time. The app checks it against the current tab. Every request has a limit of nine steps and 105 seconds. You can ask to continue. Multi-step tasks may use several provider requests. Background reads only use GET. An interactive tab can also make a same-site form request during a deliberate action. Public searches can be submitted directly. Other supported submissions need a confirmation while sharing is active.

The [conversation guide](guide.txt) is shared across agents. The two initial profiles each get their own copy of the [academy facts](academy.txt). They cannot see the caller, access applications or make admissions decisions. Check [1122 Academy](https://1122.academy) for current details and [1122 Apply](https://apply.1122.academy) for applications.

## How the local presenter works

- The built-in imagegen tool created [Sami's portrait](media/sami.png) with the [official 1122 artwork](../assets/brand/1122-beor-be.png) as the embroidery reference. The [exact portrait prompt](docs/portrait-prompt.txt) is included.
- The synthetic voice blends Kokoro stock voices am_michael and am_puck. The original [greeting](media/presenter.mp4) and [dialogue reference](media/dialogue/presenter.mp4) were rendered in the [Townbox Vidu Space](https://huggingface.co/spaces/townbox/vidu-s3-mini) at 1184 × 896 and 24 fps. Their adjacent JSON files give the prompts, service metrics and source hashes. These two renders are already included.
- [The face assets](docs/face.md) use a single appearance reference from the dialogue recording. Every head movement shares its first and final resting position. The mouth can return to rest even if an answer is interrupted halfway through a syllable.
- The [body player](static/body.js) uses the [seated portrait](media/body/sami-desk.png), two silent video tracks and 278 speech poses from the original [desk project](../output/1122-desk-call.zip). The [gesture planner](static/gestures.mjs) times arm movements against speech peaks. An interruption silences the voice while the hands return to rest.
- The [provider adapters](providers.py) use the [Codex app-server](https://developers.openai.com/codex/app-server/) or the [Claude Code CLI](https://code.claude.com/docs/en/cli-reference). Each completed line is validated before use. Only the spoken text enters the transcript and voice. The browser starts preparing the matching gesture as the server synthesizes the line.
- [The voice engine](voice.py) uses Whisper base.en to transcribe the caller and the selected local voice to speak. It reads or measures the duration of each speech sound, locates an accented vowel and chooses a path through a graph of mouth shapes. The player uses the same audio clock for the head, expression and speech.
- [The renderer](static/media.js) holds the portrait still and redraws the face region. [The timeline](static/face.mjs) handles interruption and recovery. [The jaw alignment](static/jaw.mjs) follows the cheeks and chin as the head turns.

To rebuild the face view’s browser assets from the included lossless head and speech masters, run the optional steps below from the project root. They require no account or model download. Stop the server before rebuilding the files it serves.

```sh
.venv/bin/python -m pip install opencv-python-headless==5.1.0.95 Pillow==13.0.0
.venv/bin/python call/tools/prepare_motion.py
```

The [motion](docs/motion-prompt.txt) and [dialogue](docs/dialogue-prompt.txt) prompts are included for provenance. The calibration and clip library are specific to Sami. Replacing the portrait alone will not change the moving face.

## Verify the project

`npm run test:call` checks the face assets, speech paths, frame registration, cue timing, interrupted replies, call isolation, request validation and the Vidu protocol. For browser checks, install Playwright and use Chrome or Chromium. The admin check runs in a separate, temporary workspace and tests sign-in, importing notes, setup drafts, provider choices, both camera views and logout. The motion and sound checks use simulated calls. The room check uses a simulated Vidu publisher and the locally installed Agora library.

```sh
.venv/bin/python -m call.tests.browser_admin
.venv/bin/python -m call.tests.browser_operations
.venv/bin/python -m call.tests.browser_research
.venv/bin/python -m call.tests.browser_navigation
.venv/bin/python -m call.tests.browser_motion
.venv/bin/python -m call.tests.browser_tones
npm ci --ignore-scripts
.venv/bin/python -m call.tests.browser_room
```

The research check uses a real Brave process with local test pages and simulated searches. Run `.venv/bin/python -m call.tests.browser_admin --real` to test live Codex and Claude requests with synthetic library facts and local speech. This uses both accounts in an isolated workspace.

The following two checks need the default server running and use real provider turns. They use virtual devices and synthetic voices. The optional MP4 capture requires FFmpeg and records only the isolated test tab. Omit `--demo` to skip recording.

```sh
.venv/bin/python call/tests/browser_controls.py
.venv/bin/python call/tests/record_call.py --demo .work/call/test-call.mp4
```

If Chrome or Chromium is unavailable, run `.venv/bin/python -m playwright install chromium`.

### Attribution

This product is based on Vidu S3. Retain the generated-content identifiers. The [Vidu S3 Community Model License](../docs/vidu/LICENSE) includes geographic and commercial restrictions. Sections I and II exclude the US, UK, EU and Republic of Korea without separate written authorization. See the [notices](../docs/vidu/NOTICE) and [third-party terms](../docs/vidu/THIRD_PARTY_NOTICES.md) before any deployment. The project also uses [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [Whisper base.en](https://huggingface.co/Systran/faster-whisper-base.en), the [Agora Web SDK](https://api-ref.agora.io/en/video-sdk/web/4.x/interfaces/iagorartcclient.html) for live mode, and the bundled Manrope and DM Mono fonts under their included licenses.
