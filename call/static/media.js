import {JawAtlas} from "./jaw.mjs"
import {FaceTimeline, jawAt, poseName, restClips, welcomeQuestion} from "./face.mjs"

const byId = id => document.getElementById(id)
const poster = byId("poster"), speaker = byId("speaker"), remote = byId("remote")
const drawing = speaker.getContext("2d", {alpha: false})

function show(layer) {
  for (const item of [speaker, remote]) item.classList.toggle("show", item === layer)
}

let mediaRoot = "/media/"
async function media(path) {
  const response = await fetch(mediaRoot + path)
  if (!response.ok) throw Error("Please refresh the call to reload the presentation.")
  return response
}

async function bitmap(path) {
  return createImageBitmap(await (await media(path)).blob())
}

// Keep the common loops and greeting decoded. Load additional gestures off
// the animation path. Never seek, wait on a decoder or paint a partial frame
// while a word is playing.
const pinned = [...restClips, "nod-smile", "tilt-curious"]
const introduction = ["rest-neutral", "nod-smile", "tilt-curious"]
// Listening and thinking movements of newer portraits. Kept once decoded.
const resting = ["listen-warm", "think-thinking"]

async function mouthAssets(layout, prepared) {
  const standard = async () => new JawAtlas(await bitmap("atlas.webp"))
  if (!prepared) return standard()
  try {
    const cache = new JawAtlas()
    const [motion, first] = await Promise.all([layout, media("opening.poses").then(r => r.arrayBuffer())])
    cache.add(first, motion.mouth, true)
    cache.complete = async () => {
      try {
        cache.add(await (await media("reply.poses")).arrayBuffer(), motion.mouth, false)
      } catch {
        // If the portrait changed while joining, the original sheet is
        // still available. Basic poses already cover every spoken sound.
        const full = await standard()
        cache.sheet = full.sheet
        delete cache.tiles
      }
      delete cache.complete
    }
    return cache
  } catch {
    return standard()
  }
}

let assets
export function preload(root = mediaRoot, prepared = false) {
  if (assets) return assets
  mediaRoot = root
  const layout = media("motion.json").then(r => r.json())
  const required = prepared ? introduction : pinned
  assets = Promise.all([
    layout,
    root === "/media/" ? media("welcome.wav").then(r => r.arrayBuffer()) : null,
    mouthAssets(layout, prepared),
    Promise.all(required.map(async name => [name, await bitmap("face/" + name + ".webp")])),
    poster.decode()
  ]).catch(e => { assets = null; throw e })
  return assets
}

export class LocalAvatar {
  constructor(sound, callbacks) {
    this.sound = sound
    this.callbacks = callbacks
    this.lines = []
    this.pending = 0
    this.loading = new Map()
    this.load = Promise.resolve()
    this.revision = 0
    this.tick = this.tick.bind(this)
  }

  async join() {
    const [layout, wav, mouth, clips] = await preload()
    if (this.closed) return
    this.layout = layout
    this.mouth = mouth
    this.bank = new Map(clips)
    this.controller = new FaceTimeline(layout, this.bank)
    if (wav) this.introduction = await this.sound.context.decodeAudioData(wav.slice(0))
    if (this.closed) return
    speaker.width = layout.head.width
    speaker.height = layout.head.height
    drawing.setTransform(1,0,0,1,0,0)
    drawing.globalAlpha = 1
    const {display:[x,y,w,h], width, height} = layout.head
    const cx = width/w, cy = height/h
    Object.assign(speaker.style, {
      left: 100*x/poster.naturalWidth + "%", top: 100*y/poster.naturalHeight + "%",
      width: 100*w/poster.naturalWidth + "%", height: 100*h/poster.naturalHeight + "%"
    })
    // Convert from the full-resolution portrait to the smaller moving region.
    this.transforms = new Map(layout.clips.map(clip => [clip.name,
      clip.transforms.map(([a,b,c,d,e,f]) => [a*cx,b*cy,c*cx,d*cy,(e-x)*cx,(f-y)*cy])]))
    drawing.imageSmoothingEnabled = true
    // Warm the jaw and head textures before starting the shared clock.
    const rest = this.controller.clips.get("rest-neutral")
    drawing.drawImage(this.mouth.sample(0, rest.grids[0], layout.mouth), 0, 0)
    drawing.drawImage(this.bank.get(rest.name), 0, 0, width, height, 0, 0, width, height)
  }

  begin() {
    if (!this.lines.length) this.controller.anticipate(this.sound.context.currentTime)
    this.tick()
    show(speaker)
  }

  async prepareRemaining() {
    // Start only once the introduction is scheduled. A quick redial reuses
    // the decoded tiles. Additional expressions still load on demand.
    const mouth = this.mouth
    if (mouth.complete && !mouth.loading) {
      mouth.loading = mouth.complete().catch(() => {}).finally(() => { delete mouth.loading })
    }
    for (const name of ["breath-neutral", "blink-blink", "steady-neutral", "nod-neutral",
                        "listen-neutral", "attend-neutral", "steady-smile", ...resting]) {
      if (this.closed) break
      if (!this.controller.clips.has(name)) continue
      if (!this.bank.has(name)) await this.sheet(name).catch(() => {})
    }
  }

  hello(text) {
    const ctx = this.sound.context
    const now = ctx.currentTime, start = now + .1
    for (const [head, expression, accent] of [
      ["nod", "smile", .54], ["steady", "blink", 2.25], ["tilt", "curious", 4.06]
    ]) {
      const cue = {head, expression}
      this.controller.direct({now,ready:start,accent,cue,asset:this.bank.get(poseName(cue))})
    }
    const audio = this.sound.play(this.introduction, start, 5.35)
    this.lines.push({...audio, frames:this.layout.intro, text, intro:true})
    this.done = true
    speaker.dataset.turn = "welcome"
    this.begin()
  }

  prime(cues = []) {
    // This runs while the server is generating the voice. If early decoding
    // fails, the corresponding speech packet gets one more chance to load it.
    if (cues.length && !this.lines.length) this.controller.anticipate(this.sound.context.currentTime)
    for (const cue of cues) this.sheet(poseName(cue, this.controller?.clips)).catch(() => {})
  }

  async sheet(name) {
    if (this.bank.has(name)) return this.bank.get(name)
    if (this.loading.has(name)) return this.loading.get(name)
    if (!this.controller.clips.has(name)) throw Error("Unknown gesture")
    const task = bitmap("face/" + name + ".webp").then(sheet => {
      if (this.closed) { sheet.close(); return }
      this.bank.set(name, sheet)
      if (this.bank.size > pinned.length+3) {
        // Queued clips retain their own reference until the final frame.
        this.bank.delete([...this.bank.keys()].find(key => !pinned.includes(key) && !resting.includes(key)))
      }
      return sheet
    }).finally(() => this.loading.delete(name))
    this.loading.set(name, task)
    return task
  }

  attend() { this.controller?.attend(this.sound.context.currentTime) }

  think() {
    const face = this.controller
    if (!face?.clips.has("think-thinking")) return
    // Decode the glance once, then keep it with the other resting movements.
    this.sheet("think-thinking").then(() => face.think(this.sound.context.currentTime)).catch(() => {})
  }

  // Speech has its own clock. A slow image decode must not block a word
  // or push a later phrase back. Only lines still playing can gain a cue.
  directSpeech(now) {
    for (const line of this.lines) {
      const movement = line.movement
      if (!movement) continue
      if (!movement.asset) break
      this.controller.direct({...movement, now, ready:line.start, audioEnd:line.end})
      delete line.movement
    }
  }

  push(packet) {
    const token = this.revision
    this.pending++
    this.load = this.load.then(async () => {
      if (this.closed || token !== this.revision) return
      const cue = packet.cue
      const name = poseName(cue, this.controller.clips)
      const silent = packet.type === "gesture"
      const accent = packet.accent?.[1] ?? .28
      if (!silent && packet.id > 0 && mediaRoot !== "/media/") {
        const now = this.sound.context.currentTime
        const ready = Math.max(now+.06, (this.lines.at(-1)?.end ?? 0) + .035)
        const line = this.sound.queue(packet, ready)
        const movement = line.movement = {cue, accent, asset:this.bank.get(name)}
        this.lines.push(line)
        this.pending--
        if (!movement.asset) {
          this.sheet(name).then(asset => { movement.asset = asset }).catch(() => {
            // Keep the normal idle motion and synchronized mouth if a clip fails.
            delete line.movement
          })
        }
        this.directSpeech(now)
        return
      }
      const asset = await this.sheet(name)
      if (this.closed || token !== this.revision) return
      const now = this.sound.context.currentTime
      const previous = this.lines.at(-1)
      const ready = Math.max(now+.06, (previous?.end ?? 0) + .035)
      const timing = this.controller.direct({now, ready, cue, accent, asset, silent})
      const line = silent ? {start:timing.start, end:timing.finish, text:""}
                          : this.sound.queue(packet, timing.start)
      this.lines.push(line)
      const question = mediaRoot !== "/media/" ? welcomeQuestion(packet, this.layout.fps) : null
      if (question !== null && line.start + question > timing.finish + .7) {
        this.controller.direct({now, ready:line.start, accent:question,
          cue:{head:"tilt", expression:"curious"}, asset:this.bank.get("tilt-curious")})
      }
      if (packet.id === 0 && this.bank.size < pinned.length) this.prepareRemaining()
      this.pending--
    }).catch(() => {
      if (!this.closed && token === this.revision) {
        this.callbacks.error("The video could not load. Refresh and try again.")
      }
    })
  }

  complete() { this.done = true }

  // Use the sound reaching the output, including device latency where the
  // browser supplies it. Never accumulate time by adding display-frame deltas.
  clock() {
    const ctx = this.sound.context
    const timestamp = ctx.getOutputTimestamp?.()
    let time = ctx.currentTime
    if (timestamp && timestamp.contextTime > 0 && timestamp.performanceTime > 0) {
      const audible = timestamp.contextTime + (performance.now()-timestamp.performanceTime)/1000
      if (Math.abs(audible-time) < .4) time = Math.min(time, audible)
    }
    this.now = Math.max(this.now ?? 0, time)
    return this.now
  }

  update(now) {
    while (this.lines.length && this.lines[0].end <= now) this.lines.shift()
    this.directSpeech(now)
    if (this.done && !this.lines.length && !this.pending) {
      this.done = false
      this.callbacks.finished()
    }
    const line = this.lines[0]
    if (line && now >= line.start && !line.started) {
      line.started = true
      this.callbacks.speaking(line.intro ? line.text.split(" What")[0] : line.text)
    }
    if (line?.intro && !line.next && now >= line.start + 3.55) {
      line.next = true
      this.callbacks.caption("What would you like to talk about?")
    }
    const state = line?.intro ? "welcome" : line?.started ? (line.frames ? "answer" : "gesture") : "listen"
    if (speaker.dataset.turn !== state) speaker.dataset.turn = state
    return line
  }

  tick() {
    if (this.closed) return
    const now = this.clock()
    const line = this.update(now)
    const pose = this.controller.at(now)
    let jaw = jawAt(line, now, this.layout, this.mouth.tiles)
    if (this.release) {
      const i = Math.floor((now - this.release.time)*48)
      const ids = this.release.path
      if (i < 0 || i >= ids.length || jaw) this.release = null
      else jaw = {id: ids[i], mix: this.release.mix * Math.min(1, (ids.length-i)/2)}
    }
    if (this.last?.clip !== pose.clip || this.last.index !== pose.index ||
        jaw?.id !== this.lastJaw?.id || jaw?.mix !== this.lastJaw?.mix) {
      this.paint(pose, jaw)
    }
    this.last = pose
    this.lastJaw = jaw
    this.raf = requestAnimationFrame(this.tick)
  }

  paint({clip, index, asset}, jaw) {
    const {head, mouth} = this.layout
    const sheet = asset || this.bank.get(clip.name)
    const w = head.width, h = head.height
    drawing.setTransform(1,0,0,1,0,0)
    drawing.globalAlpha = 1
    drawing.drawImage(sheet,(index%head.cols)*w,Math.floor(index/head.cols)*h,w,h,0,0,w,h)
    if (jaw && jaw.mix > 0) {
      drawing.setTransform(...this.transforms.get(clip.name)[index])
      drawing.globalAlpha = jaw.mix
      drawing.drawImage(this.mouth.sample(jaw.id, clip.grids[index], mouth), 0, 0)
    }
    if (speaker.dataset.motion !== clip.name) speaker.dataset.motion = clip.name
  }

  stop() {
    this.revision++
    this.pending = 0
    this.done = false
    this.load = Promise.resolve()
    for (const line of this.lines) line.cancel?.(this.closed)
    this.lines = []
    if (!this.sound.context) return
    const now = this.clock()
    this.controller?.interrupt(now)
    const base = this.lastJaw?.id
    if (base != null && this.layout.mouth.release[base]) {
      let path = this.layout.mouth.release[base]
      // An immediate interruption can precede the second pose download.
      // Fade the current mouth into the resting face until all poses exist.
      if (this.mouth.tiles && path.some(id => !this.mouth.tiles[id])) path = [base, base, 0]
      this.release = {path, time:now, mix:this.lastJaw.mix}
    }
  }

  close() {
    this.closed = true
    this.stop()
    cancelAnimationFrame(this.raf)
    this.bank?.clear()
    delete speaker.dataset.motion
    delete speaker.dataset.turn
    show(null)
  }
}

function agoraSDK() {
  return new Promise((resolve, reject) => {
    if (window.AgoraRTC) return resolve(window.AgoraRTC)
    const script = document.createElement("script")
    script.src = "/sdk/agora.js"
    script.onload = () => resolve(window.AgoraRTC)
    script.onerror = () => reject(Error("The optional RTC library is unavailable."))
    document.head.append(script)
  })
}

// This path subscribes only. It never publishes local tracks to the RTC room.
export class LiveAvatar {
  constructor(sound, callbacks) {
    this.sound = sound
    this.callbacks = callbacks
    this.closed = false
  }
  async join(room) {
    const sdk = await agoraSDK()
    if (this.closed) return
    sdk.setLogLevel(4)
    sdk.disableLogUpload?.()
    const client = this.client = sdk.createClient({mode: "rtc", codec: "vp8"})
    const firstPicture = new Promise((resolve, reject) => {
      this.timeout = setTimeout(() => reject(Error("No video from Vidu.")), 35000)
      client.on("user-published", async (user, type) => {
        if (type !== "audio" && type !== "video") return
        try {
          await client.subscribe(user, type)
          if (this.closed) return
          const track = type === "video" ? user.videoTrack : user.audioTrack
          const stream = new MediaStream([track.getMediaStreamTrack()])
          if (type === "audio") {
            this.audio?.disconnect()
            this.audio = this.sound.context.createMediaStreamSource(stream)
            this.analyser = this.sound.context.createAnalyser()
            this.analyser.fftSize = 1024
            this.analyser.smoothingTimeConstant = .1
            this.audio.connect(this.analyser)
            this.analyser.connect(this.sound.gain)
          } else {
            remote.srcObject = stream
            await remote.play()
            if (this.closed) return
            if (remote.requestVideoFrameCallback) {
              remote.requestVideoFrameCallback(() => resolve())
            } else resolve()
          }
        } catch (e) { reject(e) }
      })
      client.on("connection-state-change", state => {
        if (state === "DISCONNECTED" && !this.closed) this.callbacks.error("Vidu video disconnected.")
      })
    })
    const uid = room.user_id
    await Promise.all([client.join(room.app_id, room.channel_id, room.token, uid), firstPicture])
    clearTimeout(this.timeout)
    if (!this.closed) show(remote)
  }
  hello(text) {
    this.push({text, duration: 5.4})
  }
  push(packet) {
    clearTimeout(this.endTimer)
    this.expected = Math.max(this.expected || 0, performance.now()) + packet.duration * 1000
    this.callbacks.speaking(packet.text)
  }
  complete() {
    if (!this.expected) return this.callbacks.finished()
    const deadline = this.expected + 9000
    const samples = new Float32Array(1024)
    let quiet = 0
    const check = () => {
      const now = performance.now()
      this.analyser?.getFloatTimeDomainData(samples)
      const hasAudio = samples.some(v => Math.abs(v) > .009)
      quiet = hasAudio ? 0 : quiet + 1
      if ((now > this.expected+720 && quiet > 6) || now >= deadline) {
        this.expected = 0
        this.callbacks.finished()
      } else this.endTimer = setTimeout(check, 100)
    }
    check()
  }
  stop() {
    this.expected = 0
    clearTimeout(this.endTimer)
  }
  close() {
    this.closed = true
    this.stop()
    clearTimeout(this.timeout)
    this.audio?.disconnect()
    this.analyser?.disconnect()
    this.client?.leave().catch(() => {})
    remote.srcObject = null
    show(null)
  }
}
