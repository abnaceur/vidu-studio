// The host page manages only the frame size. Audio, chat and the call stay in the frame.
;(() => {
  const source = new URL(document.currentScript.src)
  const match = source.pathname.match(/^\/cdn\/([a-zA-Z0-9_-]+)\.js$/)
  if (!match) return
  const mount = () => {
    const frame = document.createElement("iframe")
    frame.title = "AI video call"
    frame.referrerPolicy = "origin"
    frame.allow = "microphone; camera; autoplay; fullscreen"
    frame.src = source.origin + "/embed/" + match[1]
    Object.assign(frame.style, {
      display:"none", position:"fixed", border:"0", margin:"0", padding:"0",
      maxWidth:"none", maxHeight:"none", zIndex:"2147483646", background:"transparent",
      colorScheme:"light", boxSizing:"border-box", right:"16px", bottom:"16px",
    })
    const resize = event => {
      if (event.source !== frame.contentWindow || event.origin !== source.origin) return
      if (event.data === "agent-open") {
        Object.assign(frame.style, {
          width:"min(440px, 100vw - 32px)", height:"min(800px, 100dvh - 32px)",
          borderRadius:"22px", boxShadow:"0 12px 60px #12183138, 0 0 0 1px #10182818",
        })
      } else if (event.data === "agent-ready" || event.data === "agent-close") {
        Object.assign(frame.style, {
          display:"block", width:"min(196px, 100vw - 32px)", height:"56px",
          borderRadius:"30px", boxShadow:"0 6px 24px #172a7633",
        })
      }
    }
    window.addEventListener("message", resize)
    document.body.append(frame)
  }
  if (document.body) mount()
  else document.addEventListener("DOMContentLoaded", mount, {once:true})
})()
