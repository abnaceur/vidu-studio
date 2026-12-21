import { accents, GesturePlanner } from "./gestures.mjs"

const byId = id => document.getElementById(id)
const speaker = byId("speaker"), remote = byId("remote")
function video(id, name, loop) {
  const node = document.createElement("video")
  Object.assign(node, {id, className:"layer", muted:true, playsInline:true, loop,
    preload:"auto", src:"/media/body/" + name + ".mp4"})
  speaker.before(node)
  return node
}
const listener = video("listener","listening",true)
const body = video("body","body",false)
speaker.width = 1184
speaker.height = 896
const drawing = speaker.getContext("2d", {alpha: false})

function show(layer) {
  for (const item of [speaker, remote]) item.classList.toggle("show", item === layer)
}

let assets
export function preload() {
  if (assets) return assets
  assets = Promise.all([
    fetch("/media/body/motion.json").then(r => r.json()),
    fetch("/media/welcome.wav").then(r => r.arrayBuffer()),
    fetch("/media/body/atlas.webp").then(r => r.blob()).then(blob => createImageBitmap(blob))
  ]).catch(e => { assets = null; throw e })
  return assets
}

// A video element can already have advanced currentTime while the compositor
// is still painting a previous frame. The face must follow the decoded frame.
class Track {
  constructor(video, fps) {
    this.video = video
    this.fps = fps
    this.frame = null
    this.watch = this.watch.bind(this)
  }
  watch(_, info) {
    this.frame = Math.round(info.mediaTime * this.fps)
    this.request = this.video.requestVideoFrameCallback(this.watch)
  }
  get index() {
    if (this.video.seeking || this.video.readyState < 2) return -1
    return this.frame ?? Math.floor(this.video.currentTime * this.fps + .0001)
  }
  cue(first) {
    this.pause()
    this.video.currentTime = first / this.fps
  }
  play(first, rate) {
    this.cue(first)
    this.video.playbackRate = rate
    return this.resume()
  }
  resume() {
    if (this.video.requestVideoFrameCallback) {
      this.request = this.video.requestVideoFrameCallback(this.watch)
    }
    return this.video.play()
  }
  pause() {
    this.video.pause()
    if (this.request != null) this.video.cancelVideoFrameCallback(this.request)
    this.request = this.frame = null
  }
}

export class LocalAvatar {
  constructor(sound, callbacks) {
    this.sound = sound
    this.callbacks = callbacks
    this.timeline = []
    this.tick = this.tick.bind(this)
    this.closed = false
  }

  async join() {
    const [layout, wav, atlas] = await preload()
    if (this.closed) return
    this.layout = layout
    this.atlas = atlas
    this.planner = new GesturePlanner(layout.performance)
    this.fps = layout.performance.fps
    this.action = new Track(body, this.fps)
    this.idle = new Track(listener, this.fps)
    // Warm the decoded texture before the first synthesized phrase.
    drawing.setTransform(1, 0, 0, 1, 0, 0)
    drawing.drawImage(atlas, 0, 0, layout.width, layout.height, 0, 0, layout.width, layout.height)
    this.welcome = await this.sound.context.decodeAudioData(wav.slice(0))
    if (!body.canPlayType('video/mp4; codecs="avc1.640028"')) {
      throw Error("Please use a browser with H.264 video support.")
    }
    if (body.error || listener.error) throw Error("The video could not load. Refresh to try again.")
  }

  async begin() {
    await this.idle.play(0, 1)
    if (this.closed) return
    show(speaker)
    this.tick()
  }

  async hello(text) {
    const pose = this.layout.performance.actions.find(a => a.role === "welcome")
    this.startPose(pose)
    this.greeting = true
    await Promise.all([this.idle.play(0, 1), this.action.play(pose.start, 1)])
    if (this.closed) return
    show(speaker)
    this.tick()
    if (!this.greeting) return
    const ctx = this.sound.context
    const source = this.intro = ctx.createBufferSource()
    source.buffer = this.welcome
    source.connect(this.sound.gain)
    const offset = Math.min(body.currentTime, .5)
    source.start(ctx.currentTime + 1/this.fps, offset, 5.36 - offset)
    this.callbacks.speaking(text.split(" What")[0])
    this.nextCaption = setTimeout(() => {
      if (this.greeting) this.callbacks.caption("What would you like to talk about?")
    }, 3550 - offset*1000)
    source.onended = () => {
      source.disconnect()
      if (!this.greeting) return
      this.intro = null
      this.greeting = false
      this.callbacks.finished()
    }
  }

  attend() { this.planner.attend(this.sound.context.currentTime) }

  push(packet) {
    if (packet.type === "gesture") {
      this.attend()
      return
    }
    const previous = this.timeline.at(-1)
    const current = this.sound.queue(packet, previous ? previous.end + .035 : 0)
    current.accents = accents(current.buffer)
    this.timeline.push(current)
    current.ended.then(() => {
      if (!this.closed) this.update(this.sound.context.currentTime)
    })
  }

  update(now) {
    while (this.timeline.length && now >= this.timeline[0].end - .001) this.timeline.shift()
    if (this.done && !this.timeline.length) {
      this.done = false
      this.planner.interrupt()
      this.callbacks.finished()
    }
  }

  complete() {
    this.done = true
    this.update(this.sound.context.currentTime)
  }

  startPose(pose) {
    this.current = pose
    this.landing = pose.landings.at(-1)
    this.cued = null
  }

  // Arm movements play forward through the recovery. The jaw and audio can
  // stop at any point, even halfway through a gesture.
  select(now) {
    if (this.current) {
      const frame = this.action.index
      if (body.ended || frame >= this.current.start + this.landing.after) {
        this.action.pause()
        this.planner.settled(this.current, now)
        this.current = null
        if (this.cued) this.idle.resume().catch(e => {
          if (!this.closed && e.name !== "AbortError") this.callbacks.error("Please reconnect to the call.")
        })
      }
    }
    if (!this.current) {
      const cue = this.planner.next(now, this.timeline)
      if (cue) {
        const {pose, rate} = cue
        this.startPose(pose)
        this.action.play(pose.start, rate).catch(e => {
          if (!this.closed && e.name !== "AbortError" && this.current === pose) {
            this.callbacks.error("Video playback stopped. Please reconnect.")
          }
        })
      }
    }
    if (this.current && this.action.index >= this.current.start) {
      // While the gesture is visible, prime the hidden video at the closest
      // matching head and hand position. Interruptions can change that frame.
      if (this.cued !== this.landing) {
        this.idle.cue(this.landing.idle)
        this.cued = this.landing
      }
      return [body, this.action.index, this.layout.transforms, this.current.name]
    }
    return [listener, this.idle.index, this.layout.idleTransforms, "rest"]
  }

  tick() {
    if (this.closed) return
    const now = this.sound.context.currentTime
    this.update(now)
    const segment = this.timeline[0]
    const pos = segment ? now - segment.start : -1
    const turn = this.greeting ? "welcome" : pos >= 0 ? "answer" : "listen"
    if (speaker.dataset.turn !== turn) speaker.dataset.turn = turn
    if (segment && !segment.started && pos >= -.03) {
      segment.started = true
      this.callbacks.speaking(segment.text)
    }
    const [video, index, transforms, name] = this.select(now)
    const neutral = this.layout.performance.closed
    const jaw = pos >= 0 ? segment.frames[Math.floor(pos*this.fps)] ?? neutral
      : this.greeting || video === listener ? null : neutral
    if (index >= 0 && index < transforms.length &&
        (this.video !== video || this.frame !== index || this.jaw !== jaw)) {
      drawing.setTransform(1, 0, 0, 1, 0, 0)
      drawing.drawImage(video, 0, 0)
      if (jaw !== null) {
        const {width, height, cols} = this.layout
        drawing.setTransform(...transforms[index])
        drawing.drawImage(this.atlas, (jaw % cols) * width, Math.floor(jaw / cols) * height,
                          width, height, 0, 0, width, height)
      }
      this.jaw = jaw
      this.frame = index
      this.video = video
      if (speaker.dataset.motion !== name) speaker.dataset.motion = name
    }
    this.raf = requestAnimationFrame(this.tick)
  }

  stop() {
    clearTimeout(this.nextCaption)
    if (this.intro) {
      this.intro.onended = null
      this.intro.stop()
      this.intro.disconnect()
    }
    this.intro = null
    this.greeting = false
    for (const item of this.timeline) item.cancel(this.closed)
    this.timeline = []
    this.done = false
    this.planner?.interrupt()
    if (!this.closed && this.current) {
      // Cut only at an annotated point where both hands are already at rest.
      const frame = this.action.index
      const safe = this.current.landings.find(point => this.current.start + point.after > frame + 1)
      if (safe && safe.after < this.landing.after) this.landing = safe
      body.playbackRate = 1.12
    }
  }

  close() {
    this.closed = true
    this.stop()
    cancelAnimationFrame(this.raf)
    this.action?.pause()
    this.idle?.pause()
    delete speaker.dataset.turn
    delete speaker.dataset.motion
    show(null)
  }
}
