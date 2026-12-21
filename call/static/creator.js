// Generate an agent's own portrait, then follow the local animation job.
const el = id => document.getElementById(id)
const wait = ms => new Promise(resolve => setTimeout(resolve, ms))

// Large photos are reduced in the browser. The portrait is redrawn at 1254 px anyway.
async function shrink(file) {
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) throw Error("Choose a JPEG, PNG or WebP photo.")
  if (file.size > 25 * 1024 * 1024) throw Error("Choose a photo under 25 MB.")
  const bitmap = await createImageBitmap(file).catch(() => { throw Error("This photo couldn’t be read.") })
  if (Math.min(bitmap.width, bitmap.height) < 256) throw Error("Use a photo at least 256 pixels on each side.")
  const scale = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height))
  const canvas = document.createElement("canvas")
  canvas.width = Math.round(bitmap.width * scale)
  canvas.height = Math.round(bitmap.height * scale)
  canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height)
  bitmap.close()
  return canvas.toDataURL("image/jpeg", 0.9)
}

export function creator({api, message, toast, busy, setDirty}) {
  let draft = null, reference = null, polling = 0, agent = null, jobTimer = null

  function reset() {
    ++polling
    clearTimeout(jobTimer)
    draft = reference = agent = null
    el("portraitDescription").value = ""
    el("referenceBox").hidden = el("portraitResult").hidden = el("portraitJob").hidden = true
    el("referencePreview").removeAttribute("src")
    el("portraitImage").removeAttribute("src")
    message("portraitError")
    busy(el("generatePortrait"), false)
    el("generatePortrait").querySelector("span").textContent = "Generate portrait"
  }

  let help = ""
  function toggle() {
    const custom = el("agentForm").elements.avatar.value === "custom"
    if (!custom && el("viewHelp").dataset.custom) el("viewHelp").textContent = help
    else if (custom && !el("viewHelp").dataset.custom) help = el("viewHelp").textContent
    if (custom) el("viewHelp").textContent = "The agent gets its own animated likeness and a synthetic voice."
    el("viewHelp").dataset.custom = custom ? "1" : ""
    el("creator").hidden = !custom
  }

  // The editor calls this for every agent it opens.
  function show(profile, job) {
    reset()
    agent = profile?.id || null
    const original = !!profile?.builtIn, personal = profile?.avatar === "portrait"
    el("customPortrait").hidden = original || personal
    el("customPortrait").querySelector("input").disabled = original || personal || !!(job && !["done", "failed"].includes(job.stage))
    toggle()
    if (job) follow(job)
  }

  function follow(job) {
    clearTimeout(jobTimer)
    const box = el("portraitJob")
    box.hidden = false
    box.dataset.stage = job.stage
    el("jobImage").src = "/admin/api/agents/" + encodeURIComponent(agent) + "/portrait-job.png"
    el("jobStage").textContent = job.stage === "done" ? "Portrait ready" : job.stage === "failed" ? "Portrait failed" : "Preparing the animation · " + Math.floor(job.percent) + "%"
    el("jobBar").style.width = job.percent + "%"
    box.querySelector(".progress").setAttribute("aria-valuenow", String(Math.floor(job.percent)))
    const elapsed = Math.max(0, Date.now() / 1000 - job.started)
    el("jobMessage").textContent = job.message + (["done", "failed"].includes(job.stage) ? "" : " · " + Math.round(elapsed / 60) + " min elapsed")
    el("retryJob").hidden = job.stage !== "failed"
    el("dismissJob").hidden = !["done", "failed"].includes(job.stage)
    if (!["done", "failed"].includes(job.stage)) {
      const turn = polling
      jobTimer = setTimeout(async () => {
        if (turn !== polling || el("editor").hidden) return
        try {
          const result = await api("agents/" + agent + "/portrait-job")
          if (turn === polling && result.job) follow(result.job)
        } catch (error) { message("portraitError", error.message) }
      }, 4000)
    } else if (job.stage === "done") {
      el("jobMessage").textContent = "The agent now uses its own animated portrait. Reopen the editor to see it."
    }
  }

  el("agentForm").addEventListener("change", event => {
    if (event.target.name === "avatar") toggle()
  })
  el("pickPhoto").onclick = () => el("referencePhoto").click()
  el("referencePhoto").onchange = async event => {
    const file = event.target.files[0]
    event.target.value = ""
    if (!file) return
    message("portraitError")
    try {
      reference = await shrink(file)
      el("referencePreview").src = reference
      el("referenceBox").hidden = false
      setDirty(true)
    } catch (error) { message("portraitError", error.message) }
  }
  el("clearPhoto").onclick = () => {
    reference = null
    el("referenceBox").hidden = true
    el("referencePreview").removeAttribute("src")
  }

  el("generatePortrait").onclick = async () => {
    message("portraitError")
    const description = el("portraitDescription").value.trim()
    if (!description && !reference) return message("portraitError", "Describe the agent or upload a reference photo.")
    const button = el("generatePortrait"), turn = ++polling
    busy(button, true)
    draft = null
    el("portraitResult").hidden = false
    el("portraitImage").hidden = true
    el("portraitState").textContent = "Generating…"
    el("portraitMessage").textContent = "Codex is drawing the portrait. This usually takes one to three minutes."
    try {
      let result = await api("portrait-drafts", "POST", {description, reference})
      while (result.state === "generating") {
        await wait(3000)
        if (turn !== polling) return
        result = await api("portrait-drafts/" + result.id)
        el("portraitMessage").textContent = result.message
      }
      if (result.state !== "ready") throw Error(result.message)
      draft = result.id
      el("portraitImage").src = result.image
      el("portraitImage").hidden = false
      el("portraitState").textContent = "Portrait ready"
      el("portraitMessage").textContent = "Save the agent to prepare its animation, or generate another portrait."
      button.querySelector("span").textContent = "Generate again"
      setDirty(true)
      toast("Portrait ready")
    } catch (error) {
      if (turn !== polling) return
      el("portraitResult").hidden = true
      message("portraitError", error.message)
    } finally {
      if (turn === polling) busy(button, false)
    }
  }

  el("retryJob").onclick = async () => {
    try { follow((await api("agents/" + agent + "/portrait-job", "POST", {})).job) }
    catch (error) { message("portraitError", error.message) }
  }
  el("dismissJob").onclick = async () => {
    try {
      await api("agents/" + agent + "/portrait-job", "DELETE", {})
      el("portraitJob").hidden = true
    } catch (error) { message("portraitError", error.message) }
  }

  // Extra fields for the save request. A custom portrait keeps the current view until it is ready.
  function payload(data, current) {
    if (data.avatar !== "custom") return data
    if (!draft) throw Error("Generate the portrait and wait until it is ready before saving.")
    return {...data, avatar: current && current.avatar !== "portrait" ? current.avatar : "face", portraitDraft: draft}
  }

  return {show, reset, payload, follow}
}
