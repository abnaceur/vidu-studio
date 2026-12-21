import { Sound, stopTracks } from "./audio.js"
import { preload, LocalAvatar, LiveAvatar } from "./media.js"
import { research } from "./research.js"

const el = id => document.getElementById(id)
const body = document.body
const bars = [...el("meter").children]
const input = el("question")
const transcript = el("messages")
let mic = true, camera = false, micReady = false, captions = false
let camVersion = 0, stream, toast, disconnectTimer, callTimer, started, socket, avatar
let turn = 0, reply = null, state, speakingSince = 0, quietUntil = 0, line = ""
let live = false, loaded = false, view = "lobby"
let speaker = "Sami", renderer = LocalAvatar, callQuery = ""
const widget = body.dataset.widget
const callRoot = widget ? "/widget/" + widget + "/" : "/"
const agentKey = location.pathname.startsWith("/call/") ? location.pathname.slice(6) : "sami-face"
let portraitCard = null
let progressCue = null
let browsing = false, earlySpeech = false
const web = research(send, notify, topic => {
  input.value = "Search the web and show me the results for " + topic.slice(0,640)
  el("sendForm").requestSubmit()
})


function microphonePacket(audio, id, draft = false) {
  const header = draft ? 8 : 4
  const packet = new ArrayBuffer(header + audio.byteLength)
  // The leading word is zero for a draft, or the turn ID for a finished message.
  new DataView(packet).setUint32(header - 4, id, true)
  new Int16Array(packet, header).set(audio)
  return packet
}

const sound = new Sound({
  canListen() {
    if (view !== "call" || !micReady || performance.now() < quietUntil) return false
    if (state === "listening" || state === "recording") return "listen"
    if (state === "thinking" && (browsing || !el("webStage").hidden) && !line) return "listen"
    if (state === "speaking" && (!sound.muted && sound.echoCancelled) &&
        performance.now() - speakingSince > 500) return "barge"
    if (state === "speaking" && sound.muted) return "listen"
    return false
  },
  onMeter(value) {
    bars.forEach((bar, i) => {
      bar.style.height = (4 + Math.min(1, value) * [7, 14, 18, 14, 7][i]) + "px"
    })
  },
  onStart() {
    if (isAnswering()) interrupt(true)
    setState("recording", "Hearing you…")
  },
  onPause(audio) {
    if (!earlySpeech || view !== "call" || socket?.readyState !== WebSocket.OPEN) return
    socket.send(microphonePacket(audio, ++turn, true))
    return turn
  },
  onFinish(audio, draft) {
    if ((!audio && !draft) || view !== "call") return listen()
    reply = null
    setState("thinking", "Transcribing…")
    if (socket?.readyState === WebSocket.OPEN) {
      web.prepare()
      if (draft) send({type:"speechEnd", id:draft})
      else socket.send(microphonePacket(audio, ++turn))
    }
    else end("The connection closed.")
  }
})

function notify(text, duration = 5200) {
  clearTimeout(toast)
  el("notice").textContent = text
  el("notice").hidden = false
  toast = setTimeout(() => { el("notice").hidden = true }, duration)
}
function icon(id, name, label) {
  const button = el(id)
  button.querySelector("use").setAttribute("href", "#i-" + name)
  if (label) {
    button.title = label
    button.setAttribute("aria-label", label)
  }
}
function pressed(id, on) { el(id).setAttribute("aria-pressed", String(on)) }
function controls() {
  pressed("lobbyMic", mic)
  pressed("lobbyCam", camera)
  pressed("mic", !mic)
  pressed("cam", !camera)
  pressed("volume", sound.muted)
  pressed("cc", captions)
  el("lobbyMic").querySelector("span").textContent = mic ? "Mic on" : "Mic off"
  el("lobbyCam").querySelector("span").textContent = camera ? "Camera on" : "Camera off"
  for (const id of ["lobbyMic","mic"]) icon(id, mic ? "mic" : "mic-off", mic ? "Mute microphone" : "Unmute microphone")
  for (const id of ["lobbyCam","cam"]) icon(id, camera ? "cam" : "cam-off", camera ? "Turn off camera" : "Turn on camera")
  icon("volume", sound.muted ? "muted" : "volume", (sound.muted ? "Unmute " : "Mute ") + speaker)
  icon("cc", "cc", captions ? "Hide captions" : "Show captions")
  el("self").hidden = !(camera && stream)
  el("captionRow").hidden = !(captions && view === "call")
  el("captions").hidden = !(captions && line && view === "call")
}
function display(next) {
  view = body.dataset.view = next
  const on = view === "call", over = view === "ended", linking = view === "connecting"
  el("lobby").hidden = on || over
  el("join").disabled = linking || !loaded
  el("chat").hidden = !(on || over)
  el("connecting").hidden = !linking
  el("tools").hidden = el("chatBottom").hidden = !on
  el("saveAfter").hidden = el("ended").hidden = !over
  el("clock").hidden = !on
  el("presenceText").textContent = portraitCard?.labManager ? "AI lab manager" : portraitCard?.agent ? "AI agent" : portraitCard ? "AI representative" : on ? speaker + " · AI guide" : "Available now"
  el("presence").hidden = el("expand").hidden = linking || over
  controls()
}
function isAnswering() { return state === "thinking" || state === "speaking" }
function setState(next, label) {
  if (next === "speaking" && state !== "speaking") speakingSince = performance.now()
  if (next === "recording" || (next === "thinking" && state === "listening")) avatar?.attend?.()
  if (next === "thinking" && state !== "thinking") avatar?.think?.()
  state = body.dataset.state = next
  for (const bar of bars) bar.style.height = ""
  el("status").textContent = label
  el("stop").hidden = !isAnswering()
}
function showCaption(text) {
  line = text
  el("captions").textContent = line
  el("captions").hidden = !captions || !line || view !== "call"
}
function listen() {
  if (view !== "call") return
  browsing = false
  showCaption("")
  const label = !mic ? "Mic off · Type a message" : micReady ? "Listening" : "Waiting for microphone…"
  setState("listening", label)
}
let closeReview = null
let runningAction = null
const approvals = new Map()
function actionCard(card) {
  if (card.state === "expired" || card.state === "denied") {
    const box = card.state === "expired" ? approvals.get(card.key) : [...approvals.values()].at(-1)
    box?.settle(card.state === "expired" ? "Approval expired" : "Declined")
    return
  }
  const add = (parent, tag, text = "", className = "") => {
    const item = document.createElement(tag)
    item.textContent = text
    if (className) item.className = className
    parent.append(item)
    return item
  }
  if (card.state === "done") {
    const box = runningAction
    runningAction = null
    if (!box) return
    box.classList.replace("running", card.status === 0 || (card.status >= 200 && card.status < 400) ? "succeeded" : "failed")
    box.querySelector(".actionStatus").textContent = card.status === 0 ? "Finished" : "Exit status " + card.status
    box.querySelector("strong").textContent = "Ran · " + card.credential
    if (card.output) {
      const details = add(box, "details")
      add(details, "summary", "Output")
      add(details, "pre", card.output)
    }
    transcript.scrollTop = transcript.scrollHeight
    return
  }
  const box = document.createElement("section")
  box.className = "actionCard " + card.state
  add(box, "strong", (card.state === "approval" ? "Approve this action? · " : "Running · ") + card.credential)
  if (card.purpose) add(box, "p", card.purpose)
  add(box, "small", card.target)
  add(box, "pre", card.command, "command")
  const status = add(box, "p", card.state === "approval" ? "" : "Running…", "actionStatus")
  if (card.state === "running") {
    runningAction = box
    setState("thinking", "Running on " + card.target + "…")
  } else {
    status.textContent = "This changes the system. Review the command, then approve or deny it."
    const buttons = add(box, "div", "", "labActions")
    const decide = decision => {
      box.settle(decision === "approve" ? "Approved" : "Declined")
      interrupt()
      setState("thinking", decision === "approve" ? "Running…" : "Thinking…")
      send({type: "action", id: ++turn, decision, key: card.key})
    }
    add(buttons, "button", "Deny").onclick = () => decide("deny")
    add(buttons, "button", "Approve").onclick = () => decide("approve")
    const expiry = setTimeout(() => box.settle("Approval expired"), card.ttl * 1000)
    box.settle = label => {
      clearTimeout(expiry)
      buttons.remove()
      status.textContent = label
      approvals.delete(card.key)
    }
    approvals.set(card.key, box)
  }
  transcript.append(box)
  transcript.scrollTop = transcript.scrollHeight
}

function labReport(card) {
  if (card.kind === "working") {
    setState("thinking", card.label + "…")
    return
  }
  const preview = card.kind === "preview"
  const report = document.createElement("section")
  report.className = "labReport " + card.kind
  const add = (parent, tag, text) => {
    const item = document.createElement(tag)
    item.textContent = text
    parent.append(item)
    return item
  }
  const machines = (label, hosts) => {
    if (!hosts.length) return
    const details = add(report, "details", "")
    add(details, "summary", label + " (" + hosts.length + ")")
    add(details, "div", hosts.join("  "))
  }
  const operation = card.operation === "shutdown" ? "shutdown" : "restart"
  const labels = {
    ansible:"Ansible reachability", inventory:"Machine inventory", restart:"Restarts confirmed",
    shutdown:"Shutdown requests confirmed", preview:"Review " + operation
  }
  const title = card.metric === "unreachable" ? "Unreachable" : card.metric === "reachable" ? "Reachable" : labels[card.kind]
  add(report, "strong", title + " · " + card.label)
  if (card.summary && card.rows.length > 1) add(report, "p", card.summary)
  for (const row of card.rows || []) {
    const line = add(report, "div", row.lab)
    const counts = card.kind === "inventory" ? row.total :
      row.percent ? row.count + " / " + row.total + " · " + row.percent : row.success + " / " + row.total
    add(line, "b", counts)
    machines(card.kind === "ansible" ? "Unreachable" : "Unconfirmed", row.missing)
    machines("Check failed", row.failed)
  }
  if (preview) {
    const count = card.hosts.length
    const verb = operation === "shutdown" ? "Shut down" : "Restart"
    add(report, "p", verb + " " + count + (count === 1 ? " workstation?" : " workstations?") + " Unsaved work could be lost.")
    machines("View targets", card.hosts)
    const confirm = "Confirm " + operation
    const prompt = add(report, "p", "Say “" + confirm.toLowerCase() + " " + card.code + "” within two minutes or use the button.")
    const buttons = add(report, "div", "")
    buttons.className = "labActions"
    const submit = text => {
      input.value = text
      el("sendForm").requestSubmit()
    }
    add(buttons, "button", "Cancel").onclick = () => submit("Cancel")
    add(buttons, "button", confirm).onclick = () => submit(confirm + " " + card.code)
    const expiry = setTimeout(() => closeReview?.("Preview expired"), card.ttl * 1000)
    closeReview = (label = "Preview closed") => {
      clearTimeout(expiry)
      buttons.remove()
      prompt.textContent = label
      closeReview = null
    }
  } else if (card.kind === "inventory") {
    machines("View machines", card.hosts)
  }
  transcript.append(report)
  transcript.scrollTop = transcript.scrollHeight
}

function addMessage(who, value = "") {
  if (who === "user") closeReview?.()
  if (who === "user") el("topics").hidden = true
  const message = document.createElement("div"), by = document.createElement("span")
  message.className = "message " + who
  by.className = "by"
  by.textContent = who === "user" ? "You" : speaker
  const text = document.createElement("p")
  text.textContent = value
  message.append(by, text)
  transcript.appendChild(message)
  transcript.scrollTop = transcript.scrollHeight
  return text
}
function send(event) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(event))
}
function interrupt(keepCapture = false) {
  if (!isAnswering() || view !== "call") return
  turn++
  send({type: "interrupt"})
  avatar?.stop()
  if (!keepCapture) {
    sound.gate.reset()
    quietUntil = performance.now() + 180
  }
  if (reply && reply.textContent) {
    const tag = document.createElement("small")
    tag.textContent = "Interrupted"
    reply.parentElement.append(tag)
  }
  reply = null
  listen()
}

async function switchMic(enabled) {
  mic = enabled
  micReady = false
  sound.disableMic()
  controls()
  if (view !== "call") return
  if (!isAnswering()) listen()
  if (!mic) return
  try {
    const ok = await sound.enableMic(el("micChoice").value, () => {
      switchMic(false)
      notify("Microphone disconnected. You can type or choose another microphone.")
    })
    if (ok) micReady = true
  } catch {
    if (mic && view === "call") {
      mic = false
      notify("Microphone unavailable. Type a message, or allow the microphone in your browser and unmute.")
    }
  }
  controls()
  if (state === "listening") listen()
}

async function switchCamera(enabled) {
  const myVersion = ++camVersion
  stopTracks(stream)
  stream = null
  el("camera").srcObject = null
  camera = enabled
  controls()
  if (!enabled) return
  const id = el("camChoice").value
  try {
    const capture = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { width: {ideal: 640}, height: {ideal: 480}, ...(id ? {deviceId:{exact:id}} : {facingMode:"user"}) }
    })
    if (myVersion !== camVersion) return stopTracks(capture)
    stream = capture
    el("camera").srcObject = stream
    stream.getVideoTracks()[0].onended = () => {
      if (camVersion === myVersion) {
        switchCamera(false)
        notify("Camera disconnected.")
      }
    }
  } catch {
    if (myVersion !== camVersion) return
    camera = false
    notify("Camera unavailable. You can still talk to " + speaker + ".")
  }
  controls()
}

function duration() {
  const seconds = Math.max(0, Math.floor((Date.now() - started) / 1000))
  const pad = n => String(n).padStart(2, "0")
  return pad(Math.floor(seconds / 60)) + ":" + pad(seconds % 60)
}
function end(reason = "", leaving = false) {
  closeReview?.()
  if (view === "ended" || view === "lobby") return
  const connected = view === "call"
  clearInterval(callTimer)
  clearTimeout(disconnectTimer)
  web.reset()
  exitFocus()
  const old = socket
  send({type:"hangup"})
  socket = null
  const confirm = live && connected && !reason && old?.readyState === WebSocket.OPEN
  if (confirm) {
    el("again").disabled = true
    let received = false
    const timeout = setTimeout(() => old.close(), 20000)
    old.onmessage = e => {
      const event = JSON.parse(e.data)
      if (event.type === "ended") received = event.confirmed
    }
    old.onclose = () => {
      clearTimeout(timeout)
      el("again").disabled = false
      if (view !== "ended") return
      el("ended").querySelector("h2").textContent = received ? "Call ended" : "You left the call"
      if (!received) el("summary").textContent = "Vidu didn’t confirm hang-up. Check your Vidu console."
    }
  } else old?.close()
  avatar?.close()
  avatar = null
  sound.disableMic()
  micReady = false
  switchCamera(false)
  showCaption("")
  input.value = ""
  el("send").disabled = true
  if (connected) {
    el("ended").querySelector("h2").textContent = confirm ? "Ending call…" : live ? "You left the call" : "Call ended"
    el("summary").textContent = reason || ("You spoke with " + speaker + " for " + duration() + ".")
    display("ended")
    el("again").focus({preventScroll:true})
  } else {
    display("lobby")
    if (reason) notify(reason, 8500)
  }
  sound.finishCall(connected && !leaving)
}
function typeMessage(e) {
  e.preventDefault()
  const text = input.value.trim()
  if (view !== "call" || !text) return
  interrupt()
  sound.gate.reset()
  addMessage("user", text)
  reply = null
  input.value = ""
  el("send").disabled = true
  setState("thinking", "Thinking…")
  web.prepare()
  send({type:"say", id: ++turn, text})
}

async function receive(ws, packet) {
  if (ws !== socket) return
  if (packet.type === "fatal") return end(packet.message)
  if (packet.type === "notice") return notify(packet.message)
  if (["screen","frame","tab","field","review","target"].includes(packet.type)) {
    if (view === "call") web.display(packet)
    return
  }
  if (packet.type === "rtc") {
    el("connectText").textContent = "Waiting for Vidu video…"
    await avatar.join(packet)
    if (ws === socket) send({type:"rtcReady"})
    return
  }
  if (packet.type === "ready") {
    if (view !== "connecting" || packet.live !== live) return end("The server changed modes. Refresh this page.")
    clearTimeout(disconnectTimer)
    sound.stopTone()
    earlySpeech = packet.earlySpeech === true
    started = Date.now()
    el("clock").textContent = "00:00"
    callTimer = setInterval(() => { el("clock").textContent = duration() }, 1000)
    display("call")
    el("topics").hidden = !portraitCard || !el("topics").childElementCount
    reply = addMessage("assistant", packet.greeting)
    setState("speaking", speaker + " is speaking")
    switchMic(mic)
    if (packet.synthesized) await avatar.begin?.()
    else await avatar.hello(packet.greeting)
    return
  }
  if (packet.id !== turn || view !== "call") return
  switch (packet.type) {
    case "lab":
      labReport(packet.card)
      break
    case "action":
      actionCard(packet.card)
      break
    case "heard":
      addMessage("user", packet.text)
      break
    case "silent":
      notify("I didn’t catch that. Please try again or type your question.")
      listen()
      break
    case "thinking":
      progressCue = null
      setState("thinking", "Thinking…")
      break
    case "research":
      browsing = true
      setState("thinking", packet.message)
      if (!el("webStage").hidden && !el("openingTab").hidden) el("tabMessage").textContent = packet.message
      break
    case "sources":
      if (!reply) reply = addMessage("assistant")
      web.sources(reply, packet)
      transcript.scrollTop = transcript.scrollHeight
      break
    case "text": {
      avatar.prime?.(packet.cues)
      const nearEnd = transcript.scrollHeight - transcript.scrollTop - transcript.clientHeight < 70
      if (!reply) reply = addMessage("assistant")
      const chunks = reply.textContent.split("\n\n")
      const split = chunks.at(-1).length >= 180 && !packet.delta.startsWith("\n")
      reply.textContent += split ? "\n\n" + packet.delta.trimStart() : packet.delta
      if (nearEnd) transcript.scrollTop = transcript.scrollHeight
      break
    }
    case "gesture":
    case "speech":
    case "liveSpeech":
      if (packet.progress) progressCue = packet
      avatar.push(packet)
      break
    case "complete":
      avatar.complete()
      break
    case "interrupted":
      avatar.stop()
      listen()
      break
    case "error":
      avatar.stop()
      notify(packet.message, 8200)
      listen()
      break
  }
}

async function start() {
  if (!loaded || !["lobby","ended"].includes(view)) return
  el("notice").hidden = true
  el("connectText").textContent = "Connecting to " + speaker + "…"
  display("connecting")
  turn = 0
  web.reset()
  reply = null
  transcript.replaceChildren()
  const current = avatar = new (live ? LiveAvatar : renderer)(sound, {
    speaking(text) {
      if (avatar !== current) return
      if (progressCue?.id === turn && progressCue.text === text) {
        const cue = progressCue
        showCaption(text)
        setTimeout(() => {
          if (avatar === current && turn === cue.id && line === text) showCaption("")
        }, cue.duration * 1000)
        return
      }
      setState("speaking", speaker + (text ? " is speaking" : " is responding"))
      showCaption(text)
    },
    caption: showCaption,
    finished() {
      if (avatar !== current) return
      quietUntil = performance.now() + 220
      sound.gate.reset()
      listen()
    },
    error(message) { if (avatar === current) end(message) }
  })
  disconnectTimer = setTimeout(() => end("Could not connect. Check the local server and try again."), live ? 95000 : 20000)
  try {
    await sound.unlock()
    if (avatar !== current) return
    sound.ring()
    // Open the private socket while the portrait decodes its first frames.
    // Deliver the greeting and audio in arrival order once the player is ready.
    const joining = live ? Promise.resolve() : current.join()
    if (!portraitCard) await joining
    if (avatar !== current) return
    const ws = socket = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + callRoot + "ws?" + callQuery)
    ws.onmessage = e => joining.then(() => receive(ws, JSON.parse(e.data))).catch(err => {
      if (ws === socket && err.name !== "AbortError") end("The video couldn't start. Check playback permissions and try again.")
    })
    ws.onclose = () => { if (ws === socket) end("The connection closed. Try calling again.") }
    ws.onerror = () => { if (ws === socket) end("Could not reach the local call server.") }
    await joining
  } catch (err) {
    if (avatar === current) end(err.message || "Please enable audio playback in your browser.")
  }
}

function saveTranscript() {
  const heading = portraitCard?.labManager ? speaker + " · 42 Abu Dhabi Lab Manager" : portraitCard ? "AI representative of " + speaker : "1122 Academy · Conversation with " + speaker + " (AI)"
  const content = [heading, new Date(started).toLocaleString(), ""]
  for (const m of transcript.querySelectorAll(".message")) {
    content.push(m.querySelector(".by").textContent, m.querySelector("p").textContent)
    if (m.querySelector("small")) content.push("[Interrupted]")
    for (const a of m.querySelectorAll(".webSource a")) {
      content.push("• " + a.querySelector("b").textContent + " · " + a.href)
    }
    content.push("")
  }
  const url = URL.createObjectURL(new Blob([content.join("\n")], {type: "text/plain"}))
  const a = document.createElement("a")
  a.download = (portraitCard ? agentKey : "1122") + "-call-" + new Date(started).toISOString().slice(0,10) + ".txt"
  a.href = url
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1500)
}

async function devices() {
  if (!navigator.mediaDevices?.enumerateDevices) return
  try {
    const choices = await navigator.mediaDevices.enumerateDevices()
    for (const [id, kind] of [["micChoice","audioinput"],["camChoice","videoinput"]]) {
      const select = el(id), prev = select.value
      select.replaceChildren(new Option("System default", ""))
      let n = 1
      for (const item of choices.filter(d => d.kind === kind && d.deviceId && d.deviceId !== "default")) {
        select.add(new Option(item.label || "Device " + n++, item.deviceId))
      }
      if (Array.from(select.options).some(o => o.value === prev)) select.value = prev
    }
  } catch { notify("The browser could not list media devices.") }
}
function dialog(name, title) {
  el("modalTitle").textContent = title
  for (const key of ["settings","help","privacy","contact"]) el(key+"Page").hidden = key !== name
  if (name === "settings") devices()
  el("modal").showModal()
}
function updateFocus() {
  const expanded = Boolean(document.fullscreenElement) || el("stage").classList.contains("focus")
  icon("expand", expanded ? "shrink" : "expand", expanded ? "Exit full screen" : "Full screen")
}
function exitFocus() {
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {})
  el("stage").classList.remove("focus")
  updateFocus()
}

el("expand").onclick = async () => {
  const stage = el("stage")
  if (document.fullscreenElement || stage.classList.contains("focus")) return exitFocus()
  try { await stage.requestFullscreen() } catch { stage.classList.add("focus") }
  updateFocus()
}
document.addEventListener("fullscreenchange", updateFocus)
document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || el("modal").open) return
  if (el("stage").classList.contains("focus")) exitFocus()
  else if (!document.fullscreenElement) interrupt()
})
el("join").onclick = el("again").onclick = start
el("cancel").onclick = el("hangup").onclick = () => end()
el("stop").onclick = () => interrupt()
el("back").onclick = () => { transcript.replaceChildren(); display("lobby") }
el("lobbyMic").onclick = el("mic").onclick = () => switchMic(!mic)
el("lobbyCam").onclick = el("cam").onclick = () => switchCamera(!camera)
el("testTone").onclick = () => sound.test().catch(() => notify("Audio playback is blocked."))
el("micChoice").onchange = () => { if (mic && view === "call") switchMic(true) }
el("camChoice").onchange = () => { if (camera) switchCamera(true) }
el("volume").onclick = () => {
  sound.mute(!sound.muted)
  if (!sound.muted) sound.unlock()
  controls()
}
el("cc").onclick = () => { captions = !captions; controls() }
el("settings").onclick = () => dialog("settings", "Call settings")
el("help").onclick = () => dialog("help", "How it works")
el("privacy").onclick = () => dialog("privacy", "Call privacy")
el("close").onclick = () => el("modal").close()
el("modal").addEventListener("click", e => {
  const box = el("modal").getBoundingClientRect()
  if (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom) el("modal").close()
})
el("save").onclick = el("saveAfter").onclick = saveTranscript
el("sendForm").onsubmit = typeMessage
input.oninput = () => { el("send").disabled = !input.value.trim() }
window.addEventListener("pagehide", () => {
  end("", true)
  switchCamera(false)
  sound.disableMic()
})

function unavailable(message) {
  el("presenceText").textContent = "Unavailable"
  el("note").textContent = message
  el("presence").style.background = "#64252a"
  el("join").disabled = true
}

function presentPortrait(agent, root) {
  const card = portraitCard = agent.card
  const brand = document.querySelector(".brand")
  const initials = document.createElement("b")
  initials.textContent = agent.name.split(/\s+/).slice(0,2).map(part => Array.from(part)[0]).join("").toUpperCase()
  const name = document.createElement("span")
  name.textContent = agent.name
  brand.replaceChildren(initials, name)
  brand.href = card.website || "#"
  brand.setAttribute("aria-label", agent.name + " website")
  const title = card.labManager ? "AI lab manager" : card.agent ? "AI agent" : "AI representative"
  document.title = "Call " + agent.name + " · " + title
  el("description").textContent = card.intro
  el("professionalRole").textContent = agent.role
  el("professionalRole").hidden = false
  el("presenceText").textContent = title
  el("creditVisual").textContent = "LivePortrait"
  const voiceInfo = card.modeledVoice
    ? "This AI representative speaks with a synthetic voice modeled on recordings of " + agent.name + "."
    : "You’re speaking with an AI representative using a synthetic voice."
  el("helpPage").querySelector("p").textContent = card.labManager
    ? card.readOnly ? card.intro : "Ask Flash about any topic, or ask what percentage of machines are unreachable. For lab controls, say or type “Restart lab 1 row 2” or “Shut down lab 1 row 2” with your lab and row numbers. Review the targets before confirming."
    : card.agent ? "You’re speaking with an AI agent using a synthetic portrait and voice. Speak in English or type a request. Review every proposed change before approving it."
    : voiceInfo + " Speak in English or type a question. Confirm decisions directly with " + agent.name + "."
  const link = el("helpPage").querySelector("a")
  link.hidden = !card.website
  link.href = card.website || "#"
  link.firstChild.textContent = card.labManager ? "Campus website " : "Personal website "

  // Keep the original square photograph and the moving area in the same
  // coordinate system at every window size and in full screen.
  const frame = document.createElement("div")
  frame.className = "portraitFrame"
  const poster = el("poster"), speakerLayer = el("speaker")
  poster.before(frame)
  frame.append(poster, speakerLayer)
  poster.src = root + "profile.jpeg"
  poster.alt = "AI portrait of " + agent.name
  if (card.labManager || card.agent) {
    el("contact").hidden = el("compactContact").hidden = true
    if (card.labManager) input.placeholder = "Ask Flash anything…"
  } else {
    el("contact").hidden = false
    el("compactContact").onclick = el("contact").onclick = () => {
      el("copyEmail").textContent = "Copy"
      dialog("contact", "Contact")
    }
    el("contactName").textContent = agent.name
    el("professionalEmail").textContent = card.email
    el("professionalEmail").href = "mailto:" + card.email
    el("copyEmail").onclick = async () => {
      try {
        await navigator.clipboard.writeText(card.email)
        el("copyEmail").textContent = "Copied"
      } catch {
        const selection = window.getSelection()
        selection.selectAllChildren(el("professionalEmail"))
        el("copyEmail").textContent = "Selected"
      }
    }
    el("portfolio").href = card.website
    el("professionalNetwork").href = card.linkedin
    el("repositories").href = card.github
  }
  for (const [label, question] of Object.entries(card.topics)) {
    const button = document.createElement("button")
    button.textContent = label
    button.title = question
    button.onclick = () => {
      if (input.value && !Object.values(card.topics).includes(input.value)) return input.focus()
      input.value = question
      input.oninput()
      input.focus()
      input.setSelectionRange(0,0)
    }
    el("topics").append(button)
  }
}

async function check() {
  display("lobby")
  try {
    const params = new URLSearchParams(widget ? {} : {agent:agentKey})
    const r = await fetch(callRoot + "status?" + params, {cache:"no-store"})
    if (r.status === 401 && !widget) return location.replace(location.pathname.startsWith("/call/") ? "/admin#call/" + agentKey : "/admin")
    if (r.status === 403 && !widget) return location.replace("/admin")
    if (!r.ok) throw Error()
    const {video, provider, agent, ready, liveLimit, brave} = await r.json()
    web.available(brave)
    if (!brave) el("note").lastChild.textContent = "Ask for a web search or type a question."
    const label = provider === "claude" ? "Claude" : "Codex"
    const desk = agent.avatar === "body"
    const personal = agent.avatar === "portrait"
    const root = !personal ? "/media/" : widget ? callRoot + "media/" : "/admin/api/portraits/" + encodeURIComponent(agent.id) + "/"
    callQuery = new URLSearchParams({agent:agent.id, version:agent.version, provider}).toString()
    live = video === "live"
    speaker = agent.name
    document.title = "Call " + speaker + " · 1122 Academy"
    body.dataset.avatar = agent.avatar
    if (!personal) el("poster").src = desk ? "/media/body/sami-desk.png" : "/media/preview.webp"
    el("poster").alt = speaker + ", AI guide in the " + agent.avatar + " view"
    el("agentName").textContent = el("helpSpeaker").textContent = speaker
    if (speaker.length > 10) el("lobby").classList.add("longName")
    el("question").setAttribute("aria-label", "Message " + speaker)
    el("creditProvider").textContent = el("privacyProvider").textContent = label
    if (agent.role !== "1122 Academy guide" || speaker !== "Sami") {
      el("description").textContent = agent.role
    }
    if (personal) presentPortrait(agent, root)
    if (widget) {
      el("helpPage").querySelector("a").hidden = true
      const brand = document.querySelector(".brand")
      brand.textContent = speaker
      brand.removeAttribute("href")
      brand.removeAttribute("aria-label")
      el("note").textContent = "Microphone audio goes to the call server for transcription. You can also type."
      el("helpPage").querySelector("p").textContent = (agent.card?.intro || "Talk with " + speaker + " by voice or text.") +
        " The call server transcribes microphone audio and sends your questions to " + label + ". Avoid sharing sensitive information."
    }
    if (location.pathname.startsWith("/call/")) el("studioLink").querySelector("span").textContent = "Agents"
    const direction = desk ? "Hand gestures follow the rhythm of the voice." :
      "Try asking for a smile or a nod during an answer."
    el("renderInfo").textContent = label + " answers your questions. " + (personal ?
      "LivePortrait animates the photo locally with movement from Vidu S3 footage. The topic buttons suggest questions you can edit before sending." : live ?
      "Vidu S3 renders live video and Agora delivers it." :
      "The voice and Vidu S3 footage play locally. " + direction)
    el("privacyLive").textContent = live ?
      "Live mode sends the agent’s portrait, generated replies and synthetic audio to Vidu. Agora delivers the video." :
      "In this mode, the presenter video and voice play locally. No part of this call is sent to Vidu."
    if (live) {
      el("billing").textContent = "Live Vidu sessions use paid credits. Up to " + Math.ceil(liveLimit/60) + " minutes per call."
      el("billing").hidden = false
    }
    controls()
    if (!ready) return unavailable(widget ? "This agent is offline. Try again later." : "Connect " + label + " in Admin settings, then reload this page.")
    if (!live) {
      if (desk) {
        const player = await import("./body.js")
        renderer = player.LocalAvatar
        player.preload().catch(() => {})
      } else preload(root, agent.preparedPoses).catch(() => {})
    }
    loaded = true
    el("join").disabled = false
  } catch {
    unavailable(widget ? "This call is unavailable. Reload the website to retry." : "Check the local server and reload to retry.")
  } finally {
    delete body.dataset.loading
  }
}

if (widget) {
  const signal = state => parent.postMessage(state, body.dataset.parent)
  el("allowWeb").checked = false
  const launch = el("launcher")
  let checking
  launch.onclick = async () => {
    delete body.dataset.collapsed
    signal("agent-open")
    const audio = sound.unlock().catch(() => {})
    if (!loaded) {
      checking ??= check()
      await checking
    }
    await audio
    if (loaded && !body.hasAttribute("data-collapsed")) start()
  }
  el("closeWidget").onclick = el("cancel").onclick = el("hangup").onclick = () => {
    end()
    el("modal").close()
    body.setAttribute("data-collapsed","")
    signal("agent-close")
    launch.focus({preventScroll:true})
  }
  launch.disabled = false
  signal("agent-ready")
} else check()
