// Every movement begins and ends on the same calibrated Vidu face. A clip is
// sampled by the audio clock, including its return to rest. No video seeks.
const clamp = (n, min, max) => Math.max(min, Math.min(n, max))
export const restClips = ["rest-neutral", "breath-neutral", "attend-neutral", "blink-blink", "listen-neutral"]

// Presenters made before the richer expressions show the closest basic one.
export const fallback = {happy:"smile", warm:"smile", concerned:"serious", surprised:"curious", thinking:"neutral"}

export function poseName({head, expression}, clips) {
  if (head === "steady" && expression === "blink") return "blink-blink"
  const name = head + "-" + expression
  if (!clips || clips.has(name) || !fallback[expression]) return name
  return poseName({head, expression:fallback[expression]})
}

// Natural blinking is irregular: mostly every 2.5 to 6 seconds, sometimes twice.
const blinkGaps = [4.3, 3.1, 5.4, .38, 3.8, 2.7, 6.1, 3.4, 4.8, .42, 2.9, 5.2]

// A two-sentence portrait welcome can nod in introduction and look
// inquisitive as the question starts. Use the actual pause in the audio.
export function welcomeQuestion({id, text, frames}, fps) {
  if (id !== 0 || !frames || !/[.!]\s+[^.!?]+\?\s*$/.test(text)) return null
  let begin = 0, best = 0, peak = null
  for (let i = 0; i < frames.length; i++) {
    if (frames[i] === 0) continue
    const pause = i - begin
    if (begin > fps && pause >= 3 && pause > best && frames.length-i >= fps) {
      best = pause
      peak = i/fps + .40
    }
    begin = i + 1
  }
  return peak
}

export class FaceTimeline {
  constructor({fps, clips}, decoded) {
    this.fps = fps
    this.decoded = decoded
    this.clips = new Map(clips.map(clip => [clip.name, clip]))
    this.queue = []
    this.idles = this.blinks = this.reactions = 0
    this.nextBlink = 2.9
    this.lastReaction = -Infinity
    this.speechDue = 0
  }
  anticipate(now) {
    // Finish the current movement. Avoid starting another full idle cycle
    // just before the first speech cue. Resume normal breathing on a delay.
    this.speechDue = now + .8
  }
  add(clip, start, duration, kind, asset) {
    const entry = { clip, start, end: start + duration, kind, asset }
    this.queue.push(entry)
    return entry
  }
  at(now) {
    while (this.queue.length && this.queue[0].end <= now) this.queue.shift()
    if (!this.queue.length) {
      if (now < this.speechDue) return {clip: this.clips.get("rest-neutral"), index: 0, kind: "rest"}
      const clip = this.idle(now)
      this.add(clip, now, clip.length / this.fps, "idle")
    }
    const event = this.queue[0]
    // An occasional short hold at rest (< 225 ms) is preferable to a
    // sped-up twitch to fill a tiny gap before a deliberate movement.
    if (now < event.start) return {clip: this.clips.get("rest-neutral"), index: 0, kind: "rest"}
    const progress = (now - event.start) / (event.end - event.start)
    // Center the nearest sample on the cue time. The implicit end sample
    // is the shared first frame, so the turn never stops one frame short.
    const index = Math.round(progress * event.clip.length) % event.clip.length
    return {clip: event.clip, index, kind: event.kind, asset: event.asset}
  }
  idle(time) {
    if (time >= this.nextBlink && (!this.decoded || this.decoded.has("blink-blink"))) {
      this.nextBlink = time + blinkGaps[this.blinks++ % blinkGaps.length]
      return this.clips.get("blink-blink")
    }
    const cycle = [1, 0, 2, 1, 2, 0, 1]
    const name = restClips[cycle[this.idles++ % cycle.length]]
    return this.clips.get(!this.decoded || this.decoded.has(name) ? name : "rest-neutral")
  }
  // Fill the time before an emphasized word using whole breathing or gaze
  // movements. Each one reaches its neutral endpoint before the next starts.
  fill(from, to) {
    let remaining = to - from
    while (remaining > .94) {
      const clip = this.idle(from)
      const length = Math.min(clip.length / this.fps, remaining - .32)
      this.add(clip, from, length, "idle")
      from += length
      remaining = to - from
    }
    if (remaining >= .225) {
      const clip = remaining < .54 ? this.clips.get("rest-neutral") : this.idle(from)
      this.add(clip, from, remaining, "idle")
    }
  }
  // On interruption, abandon only future directions. Keep the current
  // physical movement going, so there is no instantaneous reset of the head.
  interrupt(now) {
    this.speechDue = 0
    this.queue = this.queue.filter(e => e.start <= now && now < e.end)
    if (this.queue[0]) this.queue[0].kind = "recovery"
  }
  attend(now) {
    if (this.decoded && !this.decoded.has("listen-neutral")) return
    if (now - this.lastReaction < 4 || this.queue.some(e => e.kind === "directed" && e.end > now)) return
    this.interrupt(now)
    const start = Math.max(this.queue.at(-1)?.end ?? now, now + .32)
    // Alternate an attentive nod with a warmer one when the presenter has it.
    const warm = this.reactions++ % 2 && this.usable("listen-warm")
    const clip = this.clips.get(warm ? "listen-warm" : "listen-neutral")
    this.add(clip, start, clip.length / this.fps, "reaction")
    this.lastReaction = now
  }
  usable(name) {
    return this.clips.has(name) && (!this.decoded || this.decoded.has(name))
  }
  // While a reply is being prepared, glance up and aside as people do when
  // they think, then return to the caller. Speech replaces it if not started.
  think(now) {
    if (!this.usable("think-thinking") || this.queue.some(e => e.kind === "directed" && e.end > now)) return
    const clip = this.clips.get("think-thinking")
    const start = Math.max(this.queue.at(-1)?.end ?? now, now + .45)
    this.speechDue = 0
    this.add(clip, start, clip.length / this.fps, "reaction")
    this.lastReaction = start
  }
  // All times are seconds on AudioContext.currentTime. The requested head
  // position coincides with the actual stressed vowel of the selected word.
  direct({now, ready, cue, accent = 0, asset, silent = false, audioEnd}) {
    this.speechDue = 0
    while (this.queue.length && this.queue[0].end <= now) this.queue.shift()
    this.queue = this.queue.filter(e => e.kind !== "reaction" || e.start <= now)
    const clip = this.clips.get(poseName(cue, this.clips))
    if (!clip) throw Error("Unknown head movement")
    // A portrait may already be speaking when the head clip finishes
    // decoding. Use the real audio start and never rewind a playing line.
    const earliest = audioEnd == null ? Math.max(ready, now + .055) : ready
    const previous = this.queue.at(-1)
    const length = clip.length / this.fps
    const lead = clip.peak / this.fps
    // A steady line can start while a preceding gesture finishes. Never
    // insert a long audio pause just for a tiny breathing movement.
    if (clip.name === "steady-neutral" && !silent && previous && previous.end > earliest + accent - lead) {
      return {start: earliest, finish: earliest, peak: null}
    }
    const desired = earliest + accent - lead
    const available = previous?.end ?? now
    const start = Math.max(available, desired, now)
    if (audioEnd != null && start + lead >= audioEnd) {
      return {start: earliest, finish: earliest, peak: null}
    }
    this.fill(available, start)
    const event = this.add(clip, start, length, "directed", asset)
    const peak = start + lead
    if (cue.expression === "blink") this.nextBlink = event.end + 3.6
    return {start: audioEnd != null ? ready : silent ? start : peak - accent, finish: event.end, peak}
  }
}

export function jawAt(line, now, layout, tiles) {
  if (!line?.frames?.length || now < line.start || now >= line.end) return null
  const elapsed = now - line.start
  const frame = elapsed * layout.fps
  const index = clamp(Math.floor(frame), 0, line.frames.length - 1)
  const first = line.frames[index], second = line.frames[index+1] ?? first
  const t = frame - index
  const mid = layout.mouth.midpoints?.[first]?.[second]
  let id = t >= .75 ? second : first
  if (mid != null && t >= .25 && t < .75) {
    id = !tiles || tiles[mid] ? mid : t < .5 ? first : second
  }
  // Ease into and out of articulation during the voice's natural padding.
  const mix = clamp(Math.min(elapsed / .054, (line.end - now) / .09), 0, 1)
  return {id, mix: Math.round(mix*32)/32}
}
