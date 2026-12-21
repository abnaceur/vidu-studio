import { access } from "./access.js"
import { creator } from "./creator.js"
import { operator } from "./operator.js"
const el = id => document.getElementById(id)
const images = {face:"/media/preview.webp", body:"/media/body/sami-desk.png"}
const photo = agent => agent.avatar === "portrait" ?
  "/admin/api/portraits/" + encodeURIComponent(agent.id) + "/profile.jpeg" : images[agent.avatar]
const names = {codex:"Codex", claude:"Claude"}
const loginCommands = {codex:"codex login", claude:"claude auth login"}
const fields = ["name", "role", "greeting", "definition", "knowledge", "sources", "provider"]
let user, workspace, current, draft, draftRequest, toastTimer, pollTimer
let dirty = false, activeHash = "", navigation = 0, viewing = null

function message(id, text = "") {
  el(id).textContent = text
  el(id).hidden = !text
}

function busy(button, value) {
  button.disabled = value
  if (value) button.setAttribute("aria-busy", "true")
  else button.removeAttribute("aria-busy")
}

function toast(text) {
  clearTimeout(toastTimer)
  el("toast").querySelector("span").textContent = text
  el("toast").hidden = false
  toastTimer = setTimeout(() => { el("toast").hidden = true }, 3300)
}

function confirmAction(title, text, action) {
  const box = el("confirm")
  if (box.open) return Promise.resolve(false)
  box.returnValue = "no"
  el("confirmTitle").textContent = title
  el("confirmText").textContent = text
  el("confirmAction").textContent = action
  box.showModal()
  return new Promise(resolve => {
    box.addEventListener("close", () => resolve(box.returnValue === "yes"), {once:true})
  })
}

async function canLeave() {
  return !dirty || confirmAction("Discard changes?", "Your unsaved changes will be lost.", "Discard changes")
}

async function api(path, method = "GET", data, signal) {
  const headers = {}
  if (data) headers["Content-Type"] = "application/json"
  if (user?.csrf && method !== "GET") headers["X-CSRF-Token"] = user.csrf
  let response, result
  try {
    response = await fetch("/admin/api/" + path, {
      method, headers, signal, body: data ? JSON.stringify(data) : undefined, cache:"no-store",
    })
  } catch (error) {
    if (error.name === "AbortError") throw error
    throw Error("Cannot reach the local server. Check the connection and try again.")
  }
  try { result = await response.json() } catch { throw Error("The server did not return a valid response. Reload this page.") }
  if (response.status === 401 && path !== "login") {
    showLogin("Your session ended. Sign in to continue.")
  }
  if (!response.ok) throw Error(result.error || "Something went wrong. Try again.")
  return result
}

function preview(view) {
  el("showcaseImage").src = images[view]
  el("showcaseImage").alt = view === "body" ? "Sami seated at his desk" : "Sami in close-up"
  el("showFace").setAttribute("aria-pressed", String(view === "face"))
  el("showBody").setAttribute("aria-pressed", String(view === "body"))
}

function reveal(visible) {
  el("password").type = visible ? "text" : "password"
  el("reveal").querySelector("use").setAttribute("href", visible ? "#i-hidden" : "#i-eye")
  el("reveal").setAttribute("aria-label", visible ? "Hide password" : "Show password")
}

const sharing = access({api, busy, toast, message, confirmAction, renderAgents, photo, canLeave, setDirty(value) { dirty = value }, remember(hash) { activeHash = hash; history.replaceState(null,"", hash) }})

const portrait = creator({api, message, toast, busy, setDirty(value) { dirty = value }})
const operations = operator({api, message, toast, busy, confirmAction})

function showLogin(error = "") {
  sharing.reset()
  portrait.reset()
  operations.reset()
  ++navigation
  clearTimeout(pollTimer)
  for (const dialog of document.querySelectorAll("dialog[open]")) dialog.close()
  activeHash = ""
  dirty = false
  user = current = workspace = draft = viewing = null
  el("agentForm").reset()
  el("ownPortrait").querySelector("img").removeAttribute("src")
  el("loginForm").reset()
  el("draftForm").reset()
  for (const id of ["cards","providers","teamFilter","userEmail","draftRole","draftDefinition","draftGreeting"]) el(id).replaceChildren()
  el("app").hidden = el("opening").hidden = el("toast").hidden = true
  el("login").hidden = false
  reveal(false)
  preview("body")
  document.title = "Sign in · Agent Studio"
  message("loginError", error)
}

async function signedIn(session) {
  user = session
  el("password").value = ""
  el("userEmail").textContent = user.email
  const member = user.role === "member"
  for (const id of ["navOrgs","navSettings","newAgent"]) el(id).hidden = member
  el("userRole").textContent = member ? "Member" : "Administrator"
  document.querySelector(".initials").textContent = member ? user.email[0].toUpperCase() : "A"
  el("agentHint").textContent = member ? "Select an agent to start a conversation." : "Choose an agent to edit or start a video call."
  el("login").hidden = el("opening").hidden = true
  el("app").hidden = false
  await navigate()
}

el("showFace").onclick = () => preview("face")
el("showBody").onclick = () => preview("body")
el("reveal").onclick = () => reveal(el("password").type === "password")
el("loginForm").onsubmit = async event => {
  event.preventDefault()
  message("loginError")
  busy(el("signIn"), true)
  try {
    const session = await api("login","POST",{email:el("email").value.trim(), password:el("password").value})
    await signedIn(session)
  } catch (error) {
    message("loginError", error.message)
    el("password").select()
  } finally { busy(el("signIn"), false) }
}

el("logout").onclick = async () => {
  if (!await canLeave()) return
  try {
    await api("logout", "POST", {})
    history.replaceState(null, "", "/admin")
    showLogin()
  } catch (error) { message("globalError", error.message) }
}

function renderAgents() {
  const team = workspace.teams?.find(item => item.id === el("teamFilter").value)
  const agents = team ? workspace.agents.filter(agent => team.agents.includes(agent.id)) : workspace.agents
  el("count").textContent = agents.length
  el("searchBox").hidden = agents.length < 4
  const filter = el("search").value.toLowerCase().trim()
  const list = el("cards")
  list.replaceChildren()
  list.classList.toggle("many", agents.length > 2)
  for (const agent of agents) {
    if (filter && !(agent.name + " " + agent.role).toLowerCase().includes(filter)) continue
    const card = el("card").content.firstElementChild.cloneNode(true)
    const local = selector => card.querySelector(selector)
    local(".portrait").dataset.view = agent.avatar
    local("img").src = photo(agent)
    local(".badge use").setAttribute("href", agent.avatar === "body" ? "#i-body" : "#i-face")
    local(".badge span").textContent = {face:"Face view",body:"Body view",portrait:"AI portrait"}[agent.avatar]
    local("h2").textContent = agent.name
    local("p").textContent = agent.role
    if (user.role === "member" || viewing) {
      for (const selector of [".engine",".edit",".publish"]) local(selector).remove()
      local(".call").href = "/call/" + agent.id
      local(".call").setAttribute("aria-label","Open call with " + agent.name)
      list.appendChild(card)
      continue
    }
    const job = workspace.portraitJobs?.[agent.id]
    if (job && !["done", "failed"].includes(job.stage)) {
      local(".badge span").textContent = "Preparing portrait · " + Math.floor(job.percent) + "%"
      local(".badge").classList.add("preparing")
    } else if (job?.stage === "failed") {
      local(".badge span").textContent = "Portrait failed"
    }
    const published = !!workspace.publications[agent.id]
    local(".publish").classList.toggle("published",published)
    local(".publish span").textContent = published ? "CDN on" : "CDN off"
    local(".publish").onclick = () => sharing.website(workspace,agent)
    const key = agent.provider === "default" ? workspace.settings.conversation : agent.provider
    const ready = workspace.providers[key].connected
    local(".engine span").textContent = names[key]
    local(".engine").classList.toggle("offline", !ready)
    local(".engine").title = ready ? "Connected" : "Connection required"
    local(".edit").href = "#edit/" + agent.id
    local(".edit").setAttribute("aria-label", "Edit " + agent.name)
    local(".call").href = ready ? "/call/" + agent.id : "#settings"
    local(".call").setAttribute("aria-label", ready ? "Open call with " + agent.name : "Connect " + names[key])
    if (!ready) {
      local(".call use").setAttribute("href","#i-link")
      local(".call span").textContent = "Connect " + names[key]
    }
    list.appendChild(card)
  }
  el("noResults").textContent = agents.length ? "No agents match your search." :
    viewing ? "No agents are assigned to this organization yet." : "Your administrator hasn’t assigned any agents yet."
  el("noResults").hidden = list.childElementCount > 0
}
el("search").oninput = renderAgents
el("teamFilter").onchange = () => { el("search").value = ""; renderAgents() }

function providerOptions(select, value, inherit = false) {
  select.replaceChildren()
  if (inherit) select.add(new Option("Use default (" + names[workspace.settings.conversation] + ")", "default"))
  for (const [key, name] of Object.entries(names)) {
    const offline = !workspace.providers[key].connected
    const option = new Option(name + (offline ? " (not connected)" : ""), key)
    option.disabled = offline
    select.add(option)
  }
  select.value = value
}

function showEditor(profile) {
  current = profile
  el("agentForm").reset()
  el("draftForm").reset()
  for (const id of ["editError","importError","draftError"]) message(id)
  const original = !!profile?.builtIn
  const personal = profile?.avatar === "portrait"
  el("ownPortrait").hidden = !personal
  el("ownPortrait").querySelector("input").disabled = !personal
  if (personal) el("ownPortrait").querySelector("img").src = photo(profile)
  el("editorTitle").textContent = profile ? "Edit agent" : "New agent"
  el("save").textContent = profile ? "Save changes" : "Create agent"
  el("delete").hidden = !profile || original
  el("draftButton").querySelector("span").textContent = "Draft with " + names[workspace.settings.setup]
  providerOptions(el("provider"), profile?.provider || "default", true)
  el("agentForm").elements.avatar.value = profile?.avatar || "face"
  el("views").disabled = original || personal
  el("viewHelp").textContent = personal ? "This private portrait uses its own local animation and AI-generated voice." :
    profile?.id === "sami-face" ?
    "This agent also answers calls on the local home page without an admin login." :
    original ? "The original body view includes hand gestures." :
    "Both views use Sami’s appearance and voice."
  for (const field of fields) {
    if (field !== "provider") el(field).value = profile?.[field] || ""
  }
  updateCount()
  updateGreeting()
  portrait.show(profile, profile && workspace.portraitJobs?.[profile.id])
  operations.show(profile)
}

function updateGreeting() {
  let name = el("name").value.trim()
  if (current?.builtIn && name === "Sami " + (current.avatar === "face" ? "Face" : "Body")) name = "Sami"
  el("greeting").placeholder = "Hi, I’m " + (name || "Alex") +
    (current?.avatar === "portrait" ? "’s AI representative. How can I help?" : ". How can I help you today?")
}

el("name").oninput = () => {
  updateGreeting()
  if (current?.recordedGreeting && el("greeting").value === current.greeting &&
      el("name").value.trim() !== current.name) el("greeting").value = ""
}

function formData() {
  const result = {avatar: el("agentForm").elements.avatar.value}
  for (const field of fields) result[field] = el(field).value.trim()
  if (current) result.version = current.version
  return result
}

function updateCount() {
  el("charCount").textContent = el("knowledge").value.length.toLocaleString("en-US") + " / 32,000"
}

el("agentForm").oninput = () => { dirty = true; updateCount() }
el("import").onclick = () => el("file").click()
el("file").onchange = async event => {
  message("importError")
  const files = [...event.target.files]
  event.target.value = ""
  if (!files.length) return
  try {
    if (files.some(f => !/\.(txt|md|csv)$/i.test(f.name))) throw Error("Choose TXT, Markdown or CSV files.")
    if (files.reduce((sum,f) => sum+f.size, 0) > 128000) throw Error("Choose smaller files. The knowledge base holds 32,000 characters.")
    const decoder = new TextDecoder("utf-8",{fatal:true})
    const pieces = await Promise.all(files.map(async f => decoder.decode(await f.arrayBuffer()).trim()))
    if (pieces.some(text => !text || text.includes("\0"))) throw Error("Choose nonempty UTF-8 text files.")
    const combined = [el("knowledge").value.trim(), ...pieces].filter(Boolean).join("\n\n")
    if (combined.length > 32000) throw Error("These files would exceed 32,000 characters. Your original text is unchanged.")
    el("knowledge").value = combined
    el("knowledge").scrollTop = el("knowledge").scrollHeight
    updateCount()
    dirty = true
    toast("Text added. Save your changes to keep it.")
  } catch (error) {
    message("importError", error instanceof TypeError ? "Save the file as UTF-8 text and try again." : error.message)
  }
}

el("agentForm").onsubmit = async event => {
  event.preventDefault()
  message("editError")
  busy(el("save"), true)
  const editing = !!current
  try {
    const data = portrait.payload(formData(), current)
    if (!data.name || !data.definition || !data.role) throw Error("Enter a name, role and definition.")
    const saved = await api(editing ? "agents/" + current.id : "agents", editing ? "PUT" : "POST", data)
    dirty = false
    if (saved.portraitJob) {
      toast("Saved. The animation is being prepared.")
      if (editing) {
        current = saved
        portrait.show(saved, saved.portraitJob)
      } else location.hash = "edit/" + saved.id
      return
    }
    toast(editing ? "Changes saved" : "Agent created")
    location.hash = "agents"
  } catch (error) { message("editError", error.message) }
  finally { busy(el("save"), false) }
}

el("delete").onclick = async () => {
  const note = current.avatar === "portrait" ? " The local portrait files will remain on this computer." : ""
  const ok = await confirmAction("Delete this agent?", "“" + current.name + "” and its knowledge base will be permanently deleted." + note, "Delete agent")
  if (!ok) return
  try {
    await api("agents/" + current.id, "DELETE", {version:current.version})
    dirty = false
    toast("Agent deleted")
    location.hash = "agents"
  } catch (error) { message("editError", error.message) }
}

// Setup assistance is a preview. Only the explicit Apply and Save actions modify an agent.
function revise() {
  el("draftForm").hidden = false
  el("review").hidden = true
  message("draftError")
  const key = workspace.settings.setup
  el("generate").disabled = !workspace.providers[key].connected
  if (el("generate").disabled) message("draftError", "Connect " + names[key] + " in Settings to draft a profile.")
}

el("draftButton").onclick = () => {
  const label = names[workspace.settings.setup]
  el("draftTitle").textContent = "Draft with " + label
  el("draftNote").textContent = label + " will use this brief, the current profile and its knowledge base. Review the draft before applying it."
  revise()
  el("draft").showModal()
  el("brief").focus()
}
el("draft").onclose = () => {
  draftRequest?.abort()
  draftRequest = draft = null
  busy(el("generate"), false)
}
for (const close of document.querySelectorAll("[data-close]")) close.onclick = () => close.closest("dialog").close()
el("revise").onclick = () => { revise(); el("brief").focus() }
el("draftForm").onsubmit = async event => {
  event.preventDefault()
  const brief = el("brief").value.trim()
  if (!brief) return message("draftError","Describe what this agent should do.")
  const controller = draftRequest = new AbortController()
  message("draftError")
  busy(el("generate"), true)
  const inputs = formData()
  if (current?.builtIn && inputs.name === "Sami " + (inputs.avatar === "face" ? "Face" : "Body")) inputs.name = "Sami"
  try {
    draft = await api("draft", "POST", {...inputs, brief, setup:workspace.settings.setup}, controller.signal)
    if (controller.signal.aborted) return
    el("draftRole").textContent = draft.role
    el("draftDefinition").textContent = draft.definition
    el("draftGreeting").textContent = draft.greeting
    el("draftForm").hidden = true
    el("review").hidden = false
    el("apply").focus({preventScroll:true})
    el("draft").scrollTop = 0
  } catch (error) {
    if (!controller.signal.aborted) message("draftError", error.message)
  } finally {
    if (controller === draftRequest) busy(el("generate"), false)
  }
}
el("apply").onclick = () => {
  for (const key of ["role","definition","greeting"]) el(key).value = draft[key]
  dirty = true
  el("draft").close()
  toast("Draft applied. Review the profile and save it when ready.")
}

function updateSettingsButton() {
  const choices = ["setup","conversation"]
  const ready = choices.every(id => workspace.providers[el(id).value]?.connected)
  dirty = choices.some(id => workspace.settings[id] !== el(id).value)
  el("saveSettings").disabled = !dirty || !ready
}

function renderSettings(preserve = false) {
  clearTimeout(pollTimer)
  const list = el("providers")
  list.replaceChildren()
  let waiting = false
  for (const [key, provider] of Object.entries(workspace.providers)) {
    const {connected, installed, signedIn, pending, error} = provider
    waiting ||= pending
    const row = el("connection").content.firstElementChild.cloneNode(true)
    const local = selector => row.querySelector(selector)
    local("h3").textContent = names[key]
    local(".providerIcon").classList.add(key)
    local("use").setAttribute("href","#i-" + key)
    local(".engine").classList.toggle("offline", !connected)
    local(".engine span").textContent = connected ? "Connected" : pending ? "Connecting" : installed ? "Not connected" : "Not installed"
    const cli = key === "codex" ? "Codex CLI" : "Claude Code"
    let description = signedIn ? "Use the existing " + cli + " sign-in." : "Connect to open sign-in, or run " + loginCommands[key] + " in a terminal."
    if (connected) description = "Using the local " + cli + " sign-in."
    if (!installed) description = "Install " + cli + " on this computer, then refresh."
    if (pending) description = "Finish sign-in in your browser. If no window opens, run " + loginCommands[key] + " in a terminal."
    local("small").textContent = error ? error + " Run " + loginCommands[key] + "." : description
    const action = local("button")
    action.classList.add(connected || pending ? "secondary" : "light")
    action.textContent = connected ? "Disconnect" : pending ? "Cancel" : "Connect"
    action.setAttribute("aria-label", action.textContent + " " + names[key])
    action.disabled = !installed
    action.onclick = () => changeConnection(action, key)
    list.append(row)
  }
  for (const id of ["setup","conversation"]) {
    providerOptions(el(id), preserve ? el(id).value : workspace.settings[id])
  }
  updateSettingsButton()
  if (waiting) pollTimer = setTimeout(() => refreshSettings(false), 2200)
}

async function changeConnection(button, key) {
  const {connected,pending} = workspace.providers[key]
  if (connected && !await confirmAction("Disconnect " + names[key] + "?",
    "Agents that use " + names[key] + " will pause until you reconnect or choose another provider. Your local account stays signed in.", "Disconnect")) return
  busy(button,true)
  message("connectError")
  const turn = navigation
  try {
    const data = await api("providers/" + key,"PUT",{connected:!connected && !pending})
    if (turn !== navigation) return
    workspace = data
    renderSettings(dirty)
    if (!data.providers[key].pending) toast(names[key] + (data.providers[key].connected ? " connected" : " disconnected"))
  } catch (error) { message("connectError",error.message) }
  finally { busy(button,false) }
}

async function refreshSettings(manual) {
  const turn = navigation
  if (manual) busy(el("refresh"), true)
  message("connectError")
  try {
    const data = await api("workspace?refresh=1")
    if (turn !== navigation) return
    const keep = dirty && data.settings.version === workspace.settings.version
    workspace = data
    renderSettings(keep)
    if (manual) toast("Connections checked")
  } catch (error) { message("connectError", error.message) }
  finally { busy(el("refresh"), false) }
}

el("refresh").onclick = () => refreshSettings(true)
el("settingsForm").onchange = updateSettingsButton
el("settingsForm").onsubmit = async event => {
  event.preventDefault()
  busy(el("saveSettings"), true)
  message("settingsError")
  try {
    const values = {setup:el("setup").value, conversation:el("conversation").value, version:workspace.settings.version}
    workspace = await api("settings","PUT",values)
    renderSettings()
    toast("Default providers saved")
  } catch (error) { message("settingsError",error.message) }
  finally {
    busy(el("saveSettings"), false)
    if (workspace) updateSettingsButton()
  }
}

async function navigate() {
  if (!user) return
  const hash = location.hash || "#agents"
  const call = hash.match(/^#call\/([a-z0-9-]+)$/)
  if (call && !dirty) return location.replace("/call/" + call[1])
  if (activeHash && activeHash !== hash && !await canLeave()) {
    history.replaceState(null,"", activeHash)
    return
  }
  const turn = ++navigation
  clearTimeout(pollTimer)
  activeHash = hash
  dirty = false
  el("draft").close()
  message("globalError")
  message("connectError")
  message("settingsError")
  const admin = user.role === "admin"
  const organization = admin && hash.match(/^#organizations(?:\/([a-z0-9-]+))?$/)
  const preview = admin && hash.match(/^#organizations\/([a-z0-9-]+)\/view$/)
  const edit = admin && hash.match(/^#edit\/([a-z0-9-]+)$/)
  const screen = !admin || preview ? "agents" : organization ? "organizations" : hash === "#settings" ? "settings" : hash === "#new" || edit ? "editor" : "agents"
  try {
    const [data, profile] = await Promise.all([
      preview ? api("organizations/" + preview[1] + "/view") :
        api("workspace" + (screen === "settings" ? "?refresh=1" : "")),
      edit ? api("agents/" + edit[1]) : null,
    ])
    if (turn !== navigation) return
    workspace = data
    viewing = preview ? {id:preview[1], name:data.organization} : null
    el("viewing").hidden = !viewing
    el("newAgent").hidden = !admin || !!viewing
    el("agentHint").textContent = !admin || viewing ? "Select an agent to start a conversation." : "Choose an agent to edit or start a video call."
    if (viewing) {
      el("viewingName").textContent = viewing.name
      el("exitView").href = "#organizations/" + viewing.id
    }
    if (screen === "organizations") sharing.render(data, organization[1])
    if (!admin) el("userRole").textContent = data.organization
    if (screen === "editor") showEditor(profile)
    if (screen === "settings") renderSettings()
    if (screen === "agents") {
      const filter = el("teamFilter")
      filter.hidden = !data.teams?.length
      filter.replaceChildren(new Option("All organizations", ""))
      for (const team of data.teams || []) filter.add(new Option(team.name, team.id))
      el("search").value = ""
      renderAgents()
    }
    for (const id of ["agents","settings","editor","organizations"]) el(id).hidden = id !== screen
    el("navOrgs").removeAttribute("aria-current")
    el("navAgents").removeAttribute("aria-current")
    el("navSettings").removeAttribute("aria-current")
    el(organization || preview ? "navOrgs" : screen === "settings" ? "navSettings" : "navAgents").setAttribute("aria-current","page")
    document.title = (preview ? data.organization + " (member view)" : organization ? "Organizations" : screen === "settings" ? "Settings" : screen === "editor" ? el("editorTitle").textContent : "Agents") + " · Agent Studio"
    window.scrollTo(0,0)
  } catch (error) {
    if (turn === navigation) {
      message("globalError", error.message)
      window.scrollTo(0,0)
    }
  }
}
window.addEventListener("hashchange", navigate)
window.addEventListener("beforeunload", event => {
  if (dirty) { event.preventDefault(); event.returnValue = true }
})
window.addEventListener("pageshow", event => { if (event.persisted) location.reload() })
document.addEventListener("visibilitychange", async () => {
  if (!user || document.hidden) return
  const previous = user
  try {
    const session = await api("session")
    if (previous === user && (!session.signedIn || session.csrf !== user.csrf)) showLogin("Your session changed. Sign in again.")
  } catch (error) { message("globalError",error.message) }
})

async function start() {
  try {
    const session = await api("session")
    if (session.signedIn) await signedIn(session)
    else showLogin(session.configured ? "" : "Run npm run admin:setup in the project folder to create your administrator login.")
  } catch (error) { showLogin(error.message) }
}
start()
