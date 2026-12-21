// Roles, trusted organizations and credentials of one agent. Secrets are write-only here.
const el = id => document.getElementById(id)
const add = (parent, tag, text = "", className = "") => {
  const child = document.createElement(tag)
  child.textContent = text
  if (className) child.className = className
  parent.append(child)
  return child
}
const kinds = {"ssh-key": "SSH key", "ssh-password": "SSH password", "api-token": "API token"}
const modes = {read: "Read-only", approved: "Approved", denied: "Declined"}

export function operator({api, message, toast, busy, confirmAction}) {
  let agent = null, settings = null, editing = null, turn = 0

  function reset() {
    ++turn
    agent = settings = editing = null
    el("accessBody").hidden = true
    el("accessState").textContent = ""
    for (const id of ["trustList", "credentialList", "activityList"]) el(id).replaceChildren()
    el("roles").value = ""
    message("accessError")
  }

  async function show(profile) {
    reset()
    if (!profile) {
      el("accessIntro").textContent = "Create the agent first, then give it credentials for servers, networks, websites and platforms."
      return
    }
    agent = profile.id
    el("accessIntro").textContent = "Let this agent manage servers, networks, websites and platforms. Read-only commands run at once. Every change waits for the caller to approve it on screen."
    const current = turn
    try {
      const result = await api("agents/" + agent + "/access")
      if (current === turn) render(result)
    } catch (error) { if (current === turn) message("accessError", error.message) }
  }

  function render(result) {
    settings = result
    el("accessBody").hidden = false
    el("roles").value = result.roles
    el("trustList").replaceChildren()
    for (const org of result.available) {
      const row = add(el("trustList"), "label", "", "check")
      const box = add(row, "input")
      box.type = "checkbox"
      box.value = org.id
      box.checked = result.organizations.includes(org.id)
      row.append(" Members of " + org.name)
    }
    el("trustNote").textContent = result.available.length
      ? "Members of trusted organizations can use these credentials in their calls. Website visitors never can."
      : "Only you can use these credentials. Assign this agent to an organization to trust its members."
    el("credentialCount").textContent = result.credentials.length
    el("accessState").textContent = result.credentials.length ? "Active for " + (result.organizations.length ? "you and " + result.organizations.length + " organization" + (result.organizations.length === 1 ? "" : "s") : "you only") : "No credentials"
    el("credentialList").replaceChildren()
    for (const item of result.credentials) {
      const row = add(el("credentialList"), "div", "", "orgBar credential")
      const info = add(row, "div")
      add(info, "b", item.label)
      const where = item.kind === "api-token" ? item.host : item.username + "@" + item.host + (item.port && item.port !== 22 ? ":" + item.port : "")
      add(info, "small", kinds[item.kind] + " · " + where + (item.kind !== "api-token" ? (item.pinned ? " · host key saved" : " · host key saved on first use") : ""))
      const buttons = add(row, "div")
      add(buttons, "button", "Edit", "textButton").onclick = () => open(item)
      const remove = add(buttons, "button", "Remove", "textButton destructive")
      remove.type = "button"
      remove.onclick = async () => {
        if (!await confirmAction("Remove " + item.label + "?", "The agent will no longer be able to use this credential. The encrypted secret is deleted.", "Remove credential")) return
        try {
          render(await api("agents/" + agent + "/credentials/" + item.id, "DELETE", {}))
          toast("Credential removed")
        } catch (error) { message("accessError", error.message) }
      }
      for (const button of buttons.querySelectorAll("button")) button.type = "button"
    }
    if (!result.credentials.length) add(el("credentialList"), "p", "No credentials yet. Add an SSH key, an SSH password or an API token.")
    el("activityList").replaceChildren()
    for (const entry of result.log) {
      const row = add(el("activityList"), "div", "", "activity")
      add(row, "small", new Date(entry.at * 1000).toLocaleString() + " · " + entry.caller + " · " + modes[entry.mode] + (entry.status === null ? "" : " · exit " + entry.status))
      add(row, "code", entry.credential + ": " + entry.command)
    }
    if (!result.log.length) add(el("activityList"), "p", "No actions yet.")
    el("saveRoles").disabled = true
  }

  function changed() {
    if (!settings) return
    const chosen = Array.from(el("trustList").querySelectorAll("input:checked"), box => box.value).sort()
    el("saveRoles").disabled = el("roles").value.trim() === settings.roles && chosen.join() === [...settings.organizations].sort().join()
  }
  el("roles").addEventListener("input", event => { event.stopPropagation(); changed() })
  el("trustList").addEventListener("change", event => { event.stopPropagation(); changed() })
  el("roles").addEventListener("change", event => event.stopPropagation())

  el("saveRoles").onclick = async () => {
    message("accessError")
    busy(el("saveRoles"), true)
    try {
      const organizations = Array.from(el("trustList").querySelectorAll("input:checked"), box => box.value)
      render(await api("agents/" + agent + "/access", "PUT", {roles: el("roles").value, organizations, version: settings.version}))
      toast("Roles and access saved")
    } catch (error) { message("accessError", error.message) }
    finally { busy(el("saveRoles"), false); changed() }
  }

  function kindChanged() {
    const kind = el("credentialKind").value, api = kind === "api-token"
    el("portField").hidden = api
    el("hostLabel").textContent = api ? "API base address" : "Host or IP address"
    el("credentialHost").placeholder = api ? "https://api.example.com/v1" : "10.0.0.12"
    el("userLabel").textContent = api ? "Header name (optional)" : "User name"
    el("credentialUser").placeholder = api ? "Leave blank for Authorization: Bearer" : "ubuntu"
    el("secretLabel").textContent = {"ssh-key": "Private key", "ssh-password": "Password", "api-token": "Token"}[kind]
    el("credentialSecret").rows = kind === "ssh-key" ? 5 : 1
    el("credentialSecret").placeholder = kind === "ssh-key" ? "-----BEGIN OPENSSH PRIVATE KEY-----" : ""
    el("secretHint").textContent = editing ? "Leave blank to keep the saved secret." :
      kind === "ssh-key" ? "Use a key without a passphrase. Consider a dedicated user with only the rights the agent needs." : ""
  }
  el("credentialKind").onchange = kindChanged

  function open(item) {
    editing = item
    el("credentialForm").reset()
    el("credentialTitle").textContent = item ? "Edit " + item.label : "Add credential"
    el("saveCredential").textContent = item ? "Save credential" : "Add credential"
    el("credentialKind").value = item?.kind || "ssh-key"
    el("credentialLabel").value = item?.label || ""
    el("credentialHost").value = item?.host || ""
    el("credentialPort").value = item?.port || 22
    el("credentialUser").value = item?.username || ""
    el("credentialNotes").value = item?.notes || ""
    el("credentialSecret").required = !item
    kindChanged()
    message("credentialError")
    el("credentialDialog").showModal()
  }
  el("addCredential").onclick = () => open(null)
  el("credentialDialog").onclose = () => { el("credentialSecret").value = "" }
  el("credentialForm").onsubmit = async event => {
    event.preventDefault()
    message("credentialError")
    busy(el("saveCredential"), true)
    const kind = el("credentialKind").value
    const data = {
      kind, label: el("credentialLabel").value.trim(), host: el("credentialHost").value.trim(),
      username: el("credentialUser").value.trim(), notes: el("credentialNotes").value.trim(),
      secret: el("credentialSecret").value,
    }
    if (kind !== "api-token") data.port = Number(el("credentialPort").value)
    try {
      const path = "agents/" + agent + "/credentials" + (editing ? "/" + editing.id : "")
      render(await api(path, editing ? "PUT" : "POST", data))
      el("credentialDialog").close()
      toast(editing ? "Credential saved" : "Credential added")
    } catch (error) { message("credentialError", error.message) }
    finally { busy(el("saveCredential"), false) }
  }

  return {show, reset}
}
