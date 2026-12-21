// Share only server-rendered Brave frames. The call never requests desktop capture.
const el = id => document.getElementById(id)
const origins = {page:"Read in Brave", search:"Web result", saved:"Saved link", shared:"Shared link"}
const label = (tag, text) => Object.assign(document.createElement(tag), {textContent:text})
function svg(id) {
  const ns = "http://www.w3.org/2000/svg"
  const icon = document.createElementNS(ns, "svg")
  const use = document.createElementNS(ns, "use")
  use.setAttribute("href", "#i-" + id)
  icon.append(use)
  return icon
}
function link(url) {
  if (!url) return null
  try {
    const target = new URL(url)
    return target.protocol === "https:" && !target.username && !target.password ? target : null
  } catch { return null }
}

export function research(send, notify, search) {
  const screen = el("webStage"), frame = el("screenFrame"), pane = el("webPane")
  const show = el("showNext"), web = el("webNext"), enabled = el("allowWeb")
  let serial = 0, brave = false, active = false, startY, lastScroll = 0
  const selected = button => button.getAttribute("aria-pressed") === "true"
  const control = (action, extra) => send({type:"screen", action, serial, ...extra})
  const clear = () => {
    for (const button of [show,web]) button.setAttribute("aria-pressed","false")
  }
  function prepare() {
    send({type:"options", web:selected(web), show:selected(show), enabled:enabled.checked})
    clear()
  }
  function settings() {
    clear()
    web.disabled = !enabled.checked
    show.disabled = !brave
    document.body.classList.toggle("noWeb", !enabled.checked)
    document.body.classList.toggle("noBrave", !brave)
    el("question").placeholder = enabled.checked ? "Ask or paste a public link…" : "Type a message…"
    show.title = brave ? "Show the next answer in Brave" : "Brave is unavailable on this computer"
    if (!enabled.checked) hide()
    sharing(!resume.hidden)
  }
  enabled.onchange = () => {
    settings()
    send({type:"options", enabled:enabled.checked})
  }
  for (const button of [web,show]) button.onclick = () => {
    button.setAttribute("aria-pressed", String(!selected(button)))
    if (selected(button)) {
      const hint = selected(web) && selected(show) ? "I’ll search and show the next answer in Brave." :
        button === web ? "I’ll search the web for your next question." : "I’ll show the next answer in Brave."
      notify(hint, 2400)
    }
    if (matchMedia("(pointer:fine)").matches) el("question").focus()
  }


  const toggle = el("shareScreen"), resume = el("resumeShare"), tools = el("tabTools")
  const sheet = el("browserSheet"), text = el("browserText"), options = el("browserSelect")
  const title = el("browserTitle"), hint = el("browserHint"), accept = el("applyAction")
  let mode = "", field = null, review = null, current = null, nextPoint, pointerTimer, targetTimer
  const target = el("agentTarget")
  const visible = () => !screen.hidden
  function sharing(retained=false) {
    const on = visible()
    toggle.hidden = !brave || (!enabled.checked && !on)
    toggle.setAttribute("aria-pressed", String(on))
    toggle.title = on ? "Stop sharing" : retained ? "Resume sharing" : "Share Brave tab"
    toggle.setAttribute("aria-label", toggle.title)
    resume.hidden = !retained || on || !enabled.checked
  }
  function closeSheet(cancel=true) {
    if (cancel && review) control("review", {key:review.key, allow:false})
    mode = text.value = ""
    review = field = null
    sheet.hidden = true
    tools.setAttribute("aria-expanded","false")
    options.replaceChildren()
    text.type = "text"
    if (sheet.contains(document.activeElement)) pane.focus({preventScroll:true})
  }
  function openSheet(next, packet) {
    if (review && next !== "review") return
    closeSheet(false)
    mode = next
    const menu = mode === "menu", confirm = mode === "review"
    const choose = mode === "field" && packet.options.length > 0
    const find = mode === "find"
    field = mode === "field" ? packet : null
    review = confirm ? packet : null
    sheet.hidden = false
    tools.setAttribute("aria-expanded","true")
    title.textContent = confirm ? "Allow this action?" : menu ? "Brave tab" : find ? "Find on page" :
      field.name || (choose ? "Choose an option" : "Enter public text")
    hint.hidden = !confirm && !field
    hint.textContent = confirm ? packet.host + " · " + packet.label :
      field ? "Use public information only. The website receives what you enter." : ""
    options.hidden = !choose
    if (choose) {
      for (const option of field.options) options.add(new Option(option,option))
    }
    text.hidden = choose || confirm
    text.placeholder = menu ? "Enter a website or search…" : find ? "Text to highlight…" : "Enter text…"
    text.setAttribute("aria-label", menu ? "Website or search" : title.textContent)
    if (menu && current?.url) text.value = current.url
    el("cancelAction").hidden = !confirm
    accept.textContent = confirm ? "Allow once" : menu ? "Go" : find ? "Find" : field?.search ? "Search" : "Apply"
    el("browserLinks").hidden = !menu
    const focus = confirm ? el("cancelAction") : choose ? options : text
    focus.focus({preventScroll:true})
    if (focus === text) text.select()
  }
  function stopSharing(discard=false) {
    closeSheet()
    control(discard ? "close" : "stop")
    hide(!discard && active)
  }
  toggle.onclick = () => visible() ? stopSharing() : control("resume")
  resume.onclick = () => control("resume")
  tools.onclick = () => sheet.hidden ? openSheet("menu") : closeSheet()
  el("findText").onclick = () => openSheet("find")
  el("dismissSheet").onclick = el("cancelAction").onclick = () => closeSheet()
  sheet.onclick = e => { if (e.target === sheet) closeSheet() }
  sheet.onkeydown = e => {
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeSheet() }
  }
  el("browserForm").onsubmit = e => {
    e.preventDefault()
    const value = options.hidden ? text.value : options.value
    if (review) {
      control("review", {key:review.key,allow:true})
    } else if (field) {
      control("field",{x:field.x,y:field.y,name:field.name,url:field.url,value,enter:field.search})
    } else if (!value.trim()) return
    else if (mode === "find") control("find",{value})
    else if (/^(?:https?:\/\/)?[^\s/]+\.[^\s/]+(?:[/?#][^\s]*)?$/i.test(value.trim())) {
      control("address",{url:value.trim()})
    } else if (/^(\w+:|localhost\b|[0-9]+\.)/i.test(value.trim())) {
      notify("Enter a public website address or a search topic.")
      return
    } else search(value.trim())
    closeSheet(false)
  }
  function hide(retained=false) {
    active = false
    current = null
    closeSheet(false)
    screen.hidden = el("moveVideo").hidden = el("tabPointer").hidden = target.hidden = true
    el("picture").classList.remove("sharing","flipped","notes","tabHome")
    frame.removeAttribute("src")
    el("screenURL").removeAttribute("href")
    el("screenHost").textContent = frame.alt = ""
    sharing(retained)
  }
  function updateAddress(packet) {
    current = packet
    const url = link(packet.url)
    const external = el("screenURL"), name = packet.title || "Brave"
    el("screenHost").textContent = url ? url.hostname.replace(/^www\./, "") : name
    if (url) external.href = url.href
    else external.removeAttribute("href")
    external.title = url ? name + " · Open in a new tab" : name
    if (active) frame.alt = "Shared Brave tab showing " + name
    const notes = packet.pageKind === "notes" || (active && !url && !packet.pageKind)
    el("picture").classList.toggle("notes", notes)
    el("picture").classList.toggle("tabHome", packet.pageKind === "home")
    if (notes) el("picture").classList.remove("flipped")
    tools.hidden = notes || !enabled.checked
  }
  function display(packet) {
    if (packet.serial < serial) return
    if (packet.type !== "screen") {
      if (packet.serial !== serial || !active) return
      if (packet.type === "frame") frame.src = "data:image/jpeg;base64," + packet.image
      else if (packet.type === "target") indicate(packet)
      else if (packet.type === "tab") updateAddress(packet)
      else if (packet.type === "field") openSheet("field", packet)
      else if (packet.type === "review") {
        if (!packet.closed) openSheet("review",packet)
        else if (review?.key === packet.key) closeSheet(false)
      }
      return
    }
    serial = packet.serial
    target.hidden = true
    if (packet.state === "closed") {
      hide(packet.retained)
      if (packet.message) notify(packet.message)
      return
    }
    closeSheet(false)
    active = packet.state === "active"
    updateAddress(packet)
    el("picture").classList.add("sharing")
    screen.hidden = el("moveVideo").hidden = false
    frame.hidden = !active
    el("openingTab").hidden = active
    for (const button of screen.querySelectorAll(".tabActions button")) button.disabled = !active
    tools.disabled = !active
    sharing()
    if (active) {
      frame.src = "data:image/jpeg;base64," + packet.image
    } else {
      frame.removeAttribute("src")
      el("tabMessage").textContent = (packet.title || "Opening Brave") + "…"
    }
  }
  function fittedFrame() {
    const rect = frame.getBoundingClientRect()
    const scale = Math.min(rect.width/frame.naturalWidth, rect.height/frame.naturalHeight)
    const width = scale * frame.naturalWidth, height = scale * frame.naturalHeight
    return {rect,width,height,padX:(rect.width-width)/2,padY:(rect.height-height)/2}
  }
  function indicate(box) {
    if (!sheet.hidden || !frame.naturalWidth) return
    const {width,height,padX,padY} = fittedFrame()
    Object.assign(target.style, {
      left:(padX+box.x*width-3)+"px", top:(padY+box.y*height-3)+"px",
      width:(box.width*width+6)+"px", height:(box.height*height+6)+"px"
    })
    target.hidden = false
    clearTimeout(targetTimer)
    targetTimer = setTimeout(()=>{target.hidden=true}, 560)
  }
  function point(event) {
    if (!active || !enabled.checked || !sheet.hidden || current?.pageKind==="notes" || !frame.naturalWidth) return
    const {rect,width,height,padX,padY} = fittedFrame()
    const left = event.clientX - rect.left, top = event.clientY - rect.top
    const x = (left - padX) / width
    const y = (top - padY) / height
    if (x < 0 || x > 1 || y < 0 || y > 1) return
    const ring=el("tabPointer")
    ring.style.left=left+"px"
    ring.style.top=top+"px"
    ring.hidden=false
    clearTimeout(pointerTimer)
    pointerTimer=setTimeout(()=>{ring.hidden=true}, 430)
    control("point",{x,y})
  }
  pane.onpointerdown = event => {
    if (event.isPrimary && event.button === 0) nextPoint = [event.clientX, event.clientY]
  }
  pane.onpointerup = event => {
    if (nextPoint && event.isPrimary && Math.hypot(event.clientX-nextPoint[0],event.clientY-nextPoint[1])<7) point(event)
    nextPoint = null
  }
  pane.onpointercancel = () => {nextPoint=null}

  function scroll(delta) {
    const now = performance.now()
    if (active && Math.abs(delta) > 4 && now - lastScroll > 290) {
      lastScroll = now
      control(delta > 0 ? "down" : "up")
    }
  }
  for (const button of screen.querySelectorAll("button[data-action]")) {
    button.onclick = () => {
      const action = button.dataset.action
      if (action === "stop" || action === "close") return stopSharing(action==="close")
      closeSheet()
      control(action)
    }
  }
  el("moveVideo").onclick = () => el("picture").classList.toggle("flipped")
  pane.addEventListener("wheel", event => {
    event.preventDefault()
    scroll(event.deltaY)
  }, {passive:false})
  pane.onkeydown = event => {
    const key = {ArrowUp:"up", PageUp:"up", ArrowDown:"down", PageDown:"down", Home:"top", End:"bottom",
      "+":"zoomIn", "=":"zoomIn", "-":"zoomOut"}[event.key]
    if (key) { event.preventDefault(); control(key) }
    else if (["Enter", "Backspace", " ", "ArrowLeft", "ArrowRight"].includes(event.key)) {
      event.preventDefault()
      control("press", {value:event.key === " " ? "Space" : event.key})
    }
  }
  pane.ontouchstart = event => { startY = event.touches[0].clientY }
  pane.ontouchend = event => {
    const delta = startY - event.changedTouches[0].clientY
    if (Math.abs(delta) > 20) scroll(delta)
  }

  function sources(text, packet) {
    const list = document.createElement("div")
    list.className = "webSources"
    list.setAttribute("role", "group")
    list.setAttribute("aria-label", "Sources for this answer")
    for (const item of packet.items) {
      const url = link(item.url)
      if (!url) continue
      const row = document.createElement("div")
      row.className = "webSource"
      const a = document.createElement("a")
      a.target = "_blank"
      a.rel = "noopener noreferrer"
      a.href = url.href
      a.title = item.title + " · Open in a new tab"
      const site = url.hostname.replace(/^www\./, "")
      const name = label("span", site + " · " + origins[item.origin])
      a.append(name, label("b", item.title), svg("external"))
      const button = document.createElement("button")
      button.title = "Show in Brave"
      button.setAttribute("aria-label", "Show " + item.title + " in Brave")
      button.append(svg("screen"))
      button.onclick = () => send({type:"screen", action:"present", key:item.key})
      row.append(a,button)
      list.append(row)
    }
    if (packet.note) list.append(label("div", packet.note))
    text.after(list)
  }

  function reset() {
    hide()
    serial = 0
    clear()
  }
  return {display, sources, prepare, reset, available(value) { brave = value; settings() }}
}
