const el = id => document.getElementById(id)
const add = (parent, tag, text = "", className = "") => {
  const child = document.createElement(tag)
  child.textContent = text
  child.className = className
  parent.append(child)
  return child
}
const label = (n, noun) => n + " " + noun + (n === 1 ? "" : "s")

export function access({api, busy, toast, message, confirmAction, renderAgents, photo, setDirty, remember, canLeave}) {
  let data, org, editing, member, agent
  function reset() {
    data = org = editing = member = agent = null
    for (const id of ["orgList","assignList","orgUsers","orgTitle","userNote"]) el(id).replaceChildren()
    for (const id of ["orgForm","userForm","cdnForm"]) el(id).reset()
    el("snippet").value = ""
  }
  function menu() {
    el("orgList").replaceChildren()
    for (const item of data.organizations) {
      const link = add(el("orgList"), "a")
      link.href = "#organizations/" + item.id
      if (org.id === item.id) link.setAttribute("aria-current","page")
      add(link, "b", item.name)
      add(link, "small", label(item.users.length, "member") + " · " + label(item.agents.length, "agent"))
    }
  }
  const path = () => "organizations/" + org.id
  const selected = () => Array.from(el("assignList").querySelectorAll("input:checked"), input => input.value)
  function changed() {
    const list = selected()
    const dirty = list.length !== org.agents.length || list.some(id => !org.agents.includes(id))
    setDirty(dirty)
    el("saveAccess").disabled = !dirty
    el("assignmentCount").textContent = label(list.length, "agent") + " selected"
  }
  function render(workspace, key) {
    data = workspace
    org = data.organizations.find(item => item.id === key) || data.organizations[0]
    el("emptyOrgs").hidden = !!org
    el("orgLayout").hidden = !org
    if (!org) return
    menu()
    el("orgTitle").textContent = org.name
    el("viewOrg").href = "#organizations/" + org.id + "/view"
    el("viewOrg").setAttribute("aria-label", "View " + org.name + " as a member")
    el("assignList").replaceChildren()
    for (const a of data.agents) {
      const row = add(el("assignList"),"label")
      const img = add(row,"img")
      img.src = photo(a)
      img.alt = ""
      const info = add(row, "div")
      add(info,"b",a.name)
      add(info,"small",a.role)
      const check = add(row,"input")
      check.type = "checkbox"
      check.checked = org.agents.includes(a.id)
      check.value = a.id
      check.setAttribute("aria-label",a.name)
    }
    changed()
    users()
  }
  el("assignForm").onchange = changed
  async function save(button, error, fn) {
    message(error)
    busy(button, true)
    try { await fn() }
    catch (e) { message(error, e.message) }
    finally { busy(button, false) }
  }
  el("assignForm").onsubmit = async e => {
    e.preventDefault()
    const current = org
    await save(el("saveAccess"),"globalError",async () => {
      const result = await api(path(), "PUT", {name:org.name, version:org.version, agents:selected()})
      if (current !== org) return
      data.organizations = result.organizations
      render(data,current.id)
      toast("Agent access updated")
    })
    if (org) changed()
  }
  async function openOrg(item) {
    if (!await canLeave()) return
    if (org) render(data, org.id)
    editing = item
    el("orgDialogTitle").textContent = item ? "Rename organization" : "New organization"
    el("saveOrg").textContent = item ? "Save name" : "Create organization"
    el("orgName").value = item?.name || ""
    message("orgError")
    el("orgDialog").showModal()
  }
  el("newOrg").onclick = () => openOrg(null)
  el("renameOrg").onclick = () => openOrg(org)
  el("orgForm").onsubmit = e => {
    e.preventDefault()
    save(el("saveOrg"), "orgError", async () => {
      const result = await api(editing ? path() : "organizations", editing ? "PUT" : "POST", {
        name:el("orgName").value.trim(), agents:editing?.agents || [], version:editing?.version
      })
      el("orgDialog").close()
      data.organizations = result.organizations
      render(data,result.id)
      remember("#organizations/" + result.id)
      toast(editing ? "Organization renamed" : "Organization created")
    })
  }
  el("removeOrg").onclick = async () => {
    if (!await confirmAction("Delete " + org.name + "?", "This removes the organization and its memberships. User accounts, other memberships, agents and website embeds will stay in Studio.", "Delete organization")) return
    save(el("removeOrg"),"globalError",async () => {
      const result = await api(path(),"DELETE",{version:org.version})
      data.organizations = result.organizations
      setDirty(false)
      render(data)
      remember("#organizations")
      toast("Organization removed")
    })
  }
  function users() {
    el("memberCount").textContent = org.users.length
    el("orgUsers").replaceChildren()
    for (const user of org.users) {
      const row = add(el("orgUsers"),"div","","orgBar")
      const name = add(row,"b",user.email)
      if (user.role === "admin") add(name,"small","Administrator")
      const buttons = add(row,"div")
      if (user.role !== "admin") add(buttons,"button","Reset password","textButton").onclick = () => openUser(user)
      const remove = add(buttons,"button","Remove","textButton destructive")
      remove.onclick = async () => {
        if (await confirmAction("Remove this user?","Remove " + user.email + " from " + org.name + "? Their account and other memberships will remain.","Remove user")) {
          save(remove,"globalError",async () => {
            refreshUsers(await api(path()+"/users/"+user.id,"DELETE",{}))
            toast("User removed")
          })
        }
      }
    }
    if (!org.users.length) add(el("orgUsers"),"p","No members yet.")
  }
  function refreshUsers(result) {
    org.users = result.organizations.find(item => item.id === org.id).users
    users()
    menu()
  }
  let accounts, lookup
  const selectedAccount = () => el("userChoices").querySelector("input:checked")?.value
  function showChoices() {
    const query = el("findUser").value.trim().toLowerCase()
    const previous = selectedAccount()
    const choices = el("userChoices")
    choices.replaceChildren()
    for (const account of accounts || []) {
      if (!account.email.toLowerCase().includes(query)) continue
      const row = add(choices, "label")
      const radio = add(row, "input")
      radio.type = "radio"
      radio.name = "existing"
      radio.value = account.id
      radio.checked = account.id === previous
      add(row, "b", account.email)
      if (account.role === "admin") add(row, "small", "Administrator")
    }
    el("saveUser").disabled = !selectedAccount()
    el("choiceNote").textContent = !accounts ? "Loading accounts…" :
      !accounts.length ? "All platform users are already members." :
      !choices.childElementCount ? "No matching users. Try another email or create a new account." :
      "They’ll keep their password and access to their other organizations."
  }
  async function accountMode(existing) {
    message("userError")
    el("newAccount").setAttribute("aria-pressed", String(!existing))
    el("existingAccount").setAttribute("aria-pressed", String(existing))
    el("createFields").hidden = existing
    el("existingFields").hidden = !existing
    el("userMail").disabled = existing || !!member
    el("newPassword").disabled = existing
    el("saveUser").textContent = member ? "Reset password" : existing ? "Assign user" : "Create account"
    el("saveUser").disabled = existing
    if (!existing) {
      el(member ? "newPassword" : "userMail").focus()
      return
    }
    el("findUser").focus()
    showChoices()
    if (accounts || lookup) return
    const request = lookup = new AbortController()
    try {
      const result = await api("users", "GET", undefined, request.signal)
      if (lookup !== request) return
      const assigned = new Set(org.users.map(user => user.id))
      accounts = result.users.filter(user => !assigned.has(user.id))
      if (!el("existingFields").hidden) showChoices()
    } catch (error) {
      if (request.signal.aborted || el("existingFields").hidden) return
      el("choiceNote").textContent = ""
      message("userError", error.message)
    } finally {
      if (lookup === request) lookup = null
    }
  }
  function openUser(user) {
    member = user
    el("accountModes").hidden = el("shareLogin").hidden = !!user
    el("userTitle").textContent = user ? "Reset password" : "Add user"
    el("userNote").textContent = user ? "This changes the account password across all organizations and signs the user out." : "Give a user access to " + org.name + "."
    el("userMail").value = user?.email || ""
    el("newPassword").value = el("findUser").value = ""
    el("userDialog").showModal()
    accountMode(false)
  }
  el("newAccount").onclick = () => accountMode(false)
  el("existingAccount").onclick = () => accountMode(true)
  el("findUser").oninput = showChoices
  el("userChoices").onchange = () => { el("saveUser").disabled = !selectedAccount() }
  el("newUser").onclick = () => openUser(null)
  el("userDialog").onclose = () => {
    lookup?.abort()
    lookup = accounts = null
    el("userChoices").replaceChildren()
    el("newPassword").value = el("userMail").value = el("findUser").value = ""
  }
  el("userForm").onsubmit = async e => {
    e.preventDefault()
    const existing = !el("existingFields").hidden
    const payload = existing ? {userId:selectedAccount()} : {
      email:el("userMail").value.trim(), password:el("newPassword").value
    }
    if (existing && !payload.userId) return
    await save(el("saveUser"),"userError",async () => {
      const result = await api(path()+"/users"+(member ? "/"+member.id : ""), member ? "PUT" : "POST", payload)
      el("userDialog").close()
      refreshUsers(result)
      toast(member ? "Password reset" : existing ? "User assigned" : "Account created")
    })
  }
  const base = () => data.publicOrigin || location.origin
  el("copyLogin").onclick = async () => {
    try {
      await navigator.clipboard.writeText(base() + "/admin")
      toast("Sign-in link copied")
    } catch { window.prompt("Copy this sign-in link",base()+"/admin") }
  }
  function website(workspace, item) {
    data = workspace
    agent = item
    const active = data.publications[item.id]
    el("cdnTitle").textContent = "Website embed · " + item.name
    el("origins").value = active ? active.origins.join("\n") : ""
    el("embedCode").hidden = el("disableCdn").hidden = !active
    el("localCdn").hidden = !!data.publicOrigin
    el("saveCdn").textContent = active ? "Save websites" : "Activate CDN"
    el("copyCode").textContent = "Copy code"
    el("snippet").value = active ? '<script async src="' + base() + '/cdn/' + active.token + '.js"></script>' : ""
    message("cdnError")
    if (!el("cdnDialog").open) el("cdnDialog").showModal()
  }
  async function update(button,enabled,rotate=false) {
    const token = data.publications[agent.id]?.token
    const origins = el("origins").value.split(/\r?\n/).map(x => x.trim()).filter(Boolean)
    await save(button,"cdnError",async () => {
      const result = await api("agents/"+agent.id+"/cdn","PUT",{enabled,token,origins,rotate})
      data.publications = result.publications
      renderAgents()
      website(data,agent)
      if (enabled) {
        el("embedCode").scrollIntoView({block:"nearest"})
        el("copyCode").focus()
      } else {
        el("cdnDialog").close()
        toast("Website embed disabled")
      }
    })
  }
  el("cdnForm").onsubmit = e => { e.preventDefault(); update(el("saveCdn"),true) }
  el("disableCdn").onclick = async () => {
    if (await confirmAction("Disable this embed?", "Current website calls will end and the old script will stop working.", "Disable CDN")) update(el("disableCdn"),false)
  }
  el("rotateCdn").onclick = async () => {
    if (await confirmAction("Replace this link?", "Replace the script on every website. The current link will stop working.", "Replace link")) update(el("rotateCdn"),true,true)
  }
  el("copyCode").onclick = async () => {
    try {
      await navigator.clipboard.writeText(el("snippet").value)
      el("copyCode").textContent = "Copied"
    } catch {
      el("snippet").select()
      el("copyCode").textContent = "Code selected"
    }
  }
  return {render, website, reset}
}
