// A body take includes the preparation, the stroke (peak), and the return to
// the desk. All times on this class's public interface use the audio clock.
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x))

export function accents(buffer) {
  // Keep the local peaks of a short RMS envelope. Work only on the synthesized
  // voice, before the speaker gain, so mute doesn't change the body language.
  const data = buffer.getChannelData(0), rate = buffer.sampleRate
  const hop = Math.round(rate * .025)
  const energy = []
  for (let from = 0; from < data.length; from += hop) {
    let sum = 0
    for (let j = from; j < Math.min(data.length, from + hop); ++j) sum += data[j] ** 2
    energy.push(Math.sqrt(sum / hop))
  }
  const smooth = energy.map((v, i) => .5*v + .25*((energy[i-1] || 0) + (energy[i+1] || 0)))
  const peak = Math.max(.01, ...smooth)
  const result = []
  smooth.forEach((level, i) => {
    if (level > .26 * peak && level > (smooth[i-1] || 0) && level >= (smooth[i+1] || 0)) {
      result.push({time: (i + .5) * hop / rate, level: level / peak})
    }
  })
  return result
}

function intent(text) {
  if (/\?|\b(what|would you|how about|try|help|welcome|interested|like to)\b/i.test(text)) return "offer"
  if (/\b(and|both|between|two|together|each|or|team|different|options)\b/i.test(text)) return "explain"
  return "beat"
}

export class GesturePlanner {
  constructor(performance) {
    this.hands = performance.actions.filter(a => ["offer","explain","beat"].includes(a.role))
    this.listening = performance.actions.filter(a => a.role === "listen")
    this.fps = performance.fps
    this.recent = []
    this.used = new WeakSet()
    this.count = this.nods = 0
    this.lastNod = this.available = -Infinity
    this.interrupt()
  }
  interrupt() {
    this.reaction = this.plan = null
    this.inTurn = 0
    // A new turn may start before the hands have settled after the old one.
    // Keep the physical rest interval even if the caller interrupts.
  }
  settled(pose, now) {
    if (pose.role !== "listen") this.available = Math.max(this.available, now + .78)
  }
  attend(now) {
    if (this.listening.length && this.reaction == null && now - this.lastNod > 4.5) {
      this.reaction = now + .44 + (this.nods % 3)*.14
    }
  }
  choose(segment, now) {
    const remaining = segment.end - Math.max(segment.start, now)
    // No long sweep on a single word or at the end of a short phrase.
    const options = this.hands.filter(a => a.peak / this.fps < remaining + .08 &&
      a.frames / this.fps < remaining + 1.05)
    if (!options.length) return null
    const desired = intent(segment.text)
    const score = a => (a.role === desired ? 1.2 : 0)
      - (this.recent[0] === a.name ? 6 : this.recent[1] === a.name ? 1.4 : 0)
      - Math.max(0, a.frames / this.fps - remaining - .4) * 1.25
    const pose = options.reduce((a,b) => score(b) > score(a) ? b : a)
    const pre = pose.peak / this.fps
    const earliest = Math.max(segment.start - .03, now)
    const target = earliest + pre + (this.inTurn ? .14 : .04)
    let best = -Infinity, peak = target
    for (const accent of segment.accents) {
      const time = segment.start + accent.time
      if (time < earliest + .86*pre || time > target + .46) continue
      const value = accent.level - 1.18*Math.abs(target-time)
      if (value > best) { best = value; peak = time }
    }
    const rate = clamp(pre / Math.max(.01, peak-earliest), .93, 1.08)
    return {pose, rate, when: Math.max(earliest, peak - pre/rate)}
  }
  next(now, timeline) {
    if (!timeline.length) {
      this.plan = null
      if (this.reaction == null || now < this.reaction) return null
      const late = now - this.reaction
      this.reaction = null
      if (late > 1.5) return null
      this.lastNod = now
      return {pose: this.listening[this.nods++ % this.listening.length], rate: .96}
    }
    this.reaction = null
    if (now < this.available || !this.hands.length || (this.hands.length === 1 && this.inTurn)) return null
    if (this.plan && !timeline.includes(this.plan.segment)) this.plan = null
    if (!this.plan) {
      const segment = timeline.find(t => !this.used.has(t) &&
        t.end - Math.max(t.start, now) >= .47 && t.start < now + .12)
      if (!segment) return null
      const choice = this.choose(segment, now)
      this.used.add(segment)
      if (choice) this.plan = {...choice, segment}
    }
    if (!this.plan || now < this.plan.when) return null
    const cue = this.plan
    this.plan = null
    if (now - cue.when > .35) return null
    this.inTurn++
    this.recent = [cue.pose.name, this.recent[0]]
    // A real pause between gestures. Never cut into the previous arm recovery.
    const rest = [1.22,1.91,1.02,1.65,1.48][this.count++ % 5]
    this.available = now + cue.pose.frames / this.fps / cue.rate + rest
    return cue
  }
}
