// A 20 ms block contains 320 samples at 16 kHz. Only a settled pause commits a turn.
export class VoiceGate {
  constructor({ onStart, onPause, onFinish, onMeter, canListen }) {
    this.onPause = onPause
    this.onStart = onStart
    this.onFinish = onFinish
    this.onMeter = onMeter
    this.canListen = canListen
    this.noise = .002
    this.reset()
  }
  reset() {
    this.buffers = []
    this.hits = this.quiet = this.voiced = 0
    this.active = false
    this.draft = null
    this.hesitated = false
  }
  push(pcm) {
    const mode = this.canListen()
    if (!mode) {
      if (this.buffers.length) this.reset()
      return
    }
    let power = 0
    for (let i = 0; i < pcm.length; i++) power += pcm[i] * pcm[i]
    const rms = Math.sqrt(power / pcm.length) / 32768
    if (mode === "listen") this.onMeter(Math.min(1, rms * 14))
    // Be conservative when the far end is speaking. Hardware echo cancellation
    // is also requested. Short breaths and single clicks do not start turns.
    const threshold = Math.max(this.active ? .006 : .009, Math.min(.055, this.noise * 3.6))
    const loud = rms > (mode === "barge" ? Math.max(.045, threshold * 1.9) : threshold)
    this.buffers.push(pcm)
    if (!this.active) {
      if (!loud && mode === "listen") this.noise = .976 * this.noise + .024 * Math.min(rms, .016)
      this.hits = Math.max(0, this.hits + (loud ? 1 : -1))
      if (this.buffers.length > 23) this.buffers.shift()
      if (this.hits < (mode === "barge" ? 13 : 4)) return
      this.active = true
      this.voiced = this.hits
      this.onStart()
    }
    if (loud) {
      if (this.quiet >= 10) this.hesitated = true
      this.draft = null
      this.voiced++
      this.quiet = 0
    } else this.quiet++
    const valid = this.voiced >= 7
    const limit = this.buffers.length >= 1350
    if (!limit && valid && this.quiet === 10 && this.onPause) {
      // Retain every block. If speech resumes, a later draft replaces this one.
      this.draft = this.onPause(this.samples()) || null
    }
    if (!limit && this.quiet < (this.hesitated ? 33 : 26)) return
    const draft = this.draft
    const audio = valid && !draft ? this.samples() : null
    this.reset()
    this.onFinish(audio, draft)
  }
  samples() {
    const audio = new Int16Array(this.buffers.length * 320)
    this.buffers.forEach((block, i) => audio.set(block, i * 320))
    return audio
  }
}

export function stopTracks(stream) {
  for (const track of stream?.getTracks() || []) track.stop()
}

// Render the whole cadence, including the pause, so the audio clock can
// repeat it even while the browser is busy decoding the first video frame.
function callTone(ctx, ringing) {
  const rate = ctx.sampleRate
  const buffer = ctx.createBuffer(1, Math.round(rate * (ringing ? 3 : .51)), rate)
  const samples = buffer.getChannelData(0)
  function note(start, hz, length, volume, release) {
    const offset = Math.round(start * rate)
    for (let i = 0; i < length * rate; i++) {
      const t = i / rate
      const fade = Math.min(1, t / .012, (length - t) / release)
      const envelope = .5 - .5 * Math.cos(Math.PI * fade)
      samples[offset + i] += volume * envelope * Math.sin(2 * Math.PI * hz * t)
    }
  }
  if (ringing) {
    for (const start of [0, .6]) {
      note(start, 440, .4, .055, .03)
      note(start, 480, .4, .055, .03)
    }
  } else {
    note(0, 659.25, .15, .105, .13)
    note(.11, 523.25, .15, .105, .13)
    note(.22, 392, .23, .105, .21)
  }
  return buffer
}

export class Sound {
  constructor(handlers) {
    this.gate = new VoiceGate(handlers)
    this.micVersion = 0
    this.muted = false
  }

  async unlock() {
    if (!this.context) {
      this.context = new AudioContext({ latencyHint: "interactive" })
      this.gain = this.context.createGain()
      this.gain.connect(this.context.destination)
      this.mute(this.muted)
    }
    // A quick redial or speaker test takes ownership of the audio clock.
    if (this.tone?.ending) this.stopTone()
    if (this.suspending) await this.suspending
    if (this.context.state !== "running") await this.context.resume()
  }

  ring() {
    if (this.muted) return
    this.ringback ??= callTone(this.context, true)
    this.tone = this.play(this.ringback, this.context.currentTime, Infinity)
  }

  stopTone() {
    this.tone?.cancel()
    this.tone = null
  }

  async finishCall(connected) {
    const ctx = this.context
    if (!ctx) return
    if (connected && !this.muted && ctx.state === "running") {
      this.hangup ??= callTone(ctx, false)
      this.tone = this.play(this.hangup, ctx.currentTime)
    } else {
      this.tone?.cancel()
    }
    const tone = this.tone
    if (tone) {
      tone.ending = true
      await tone.ended
      if (this.tone !== tone) return
      this.tone = null
    }
    if (ctx.state === "running") this.suspending = ctx.suspend().catch(() => {})
  }

  mute(yes) {
    this.muted = yes
    if (this.gain) this.gain.gain.setTargetAtTime(yes ? 0 : 1, this.context.currentTime, .008)
  }

  async test() {
    await this.unlock()
    const ctx = this.context
    for (const [index, hz] of [523.25, 659.25].entries()) {
      const wave = ctx.createOscillator(), env = ctx.createGain(), start = ctx.currentTime + index * .15
      wave.connect(env).connect(ctx.destination)
      wave.frequency.value = hz
      env.gain.setValueAtTime(0, start)
      env.gain.linearRampToValueAtTime(.09, start+.02)
      env.gain.exponentialRampToValueAtTime(.0001, start+.38)
      wave.start(start)
      wave.stop(start + .4)
      wave.onended = () => { wave.disconnect(); env.disconnect() }
    }
  }

  async enableMic(id, lost) {
    this.disableMic()
    const generation = this.micVersion
    const ctx = this.context
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true,
               channelCount: 1, ...(id ? { deviceId: {exact: id} } : {}) },
      video: false
    })
    if (generation !== this.micVersion) { stopTracks(stream); return false }
    this.input = stream
    try {
      this.worklet ??= ctx.audioWorklet.addModule("/static/worklet.js")
      await this.worklet
      if (generation !== this.micVersion) return false
      this.capture = new AudioWorkletNode(ctx, "call-capture", {numberOfInputs: 1, numberOfOutputs: 1})
      this.source = ctx.createMediaStreamSource(stream)
      this.source.connect(this.capture)
      // Worklet writes nothing to its output. Keep the audio graph running.
      this.capture.connect(ctx.destination)
      this.capture.port.onmessage = e => {
        if (generation === this.micVersion) this.gate.push(e.data)
      }
      const track = stream.getAudioTracks()[0]
      track.onended = () => { if (generation === this.micVersion) lost() }
      this.echoCancelled = track.getSettings().echoCancellation === true
      return true
    } catch (e) {
      if (generation === this.micVersion) this.disableMic()
      throw e
    }
  }

  disableMic() {
    this.micVersion++
    this.gate.reset()
    if (this.capture) {
      this.capture.port.onmessage = null
      this.capture.port.close()
      this.capture.disconnect()
    }
    this.source?.disconnect()
    stopTracks(this.input)
    this.input = this.source = this.capture = null
  }

  // Schedule PCM on a single audio clock. The video renderer reads that clock
  // for each frame and does not estimate progress with wall-clock timers.
  queue(packet, startAt) {
    let bytes
    if (Uint8Array.fromBase64) {
      bytes = Uint8Array.fromBase64(packet.pcm)
    } else {
      const data = atob(packet.pcm)
      bytes = new Uint8Array(data.length)
      for (let i = 0; i < data.length; ++i) bytes[i] = data.charCodeAt(i)
    }
    const samples = new Int16Array(bytes.buffer)
    const ctx = this.context
    const buffer = ctx.createBuffer(1, samples.length, 24000)
    const dst = buffer.getChannelData(0)
    for (let i = 0; i < samples.length; i++) dst[i] = samples[i] / 32768
    const start = Math.max(ctx.currentTime + .045, startAt || 0)
    return {...this.play(buffer, start), buffer, text: packet.text, frames: packet.frames}
  }

  play(buffer, start, duration = buffer.duration) {
    const ctx = this.context
    const node = ctx.createBufferSource(), level = ctx.createGain()
    node.buffer = buffer
    node.connect(level).connect(this.gain)
    const cleanup = () => {
      node.disconnect()
      level.disconnect()
    }
    const ended = new Promise(resolve => {
      node.onended = () => { cleanup(); resolve() }
    })
    node.loop = duration === Infinity
    if (node.loop) node.start(start)
    else node.start(start, 0, duration)
    // A short fade on interruption prevents clicks. Remove unheard future
    // speech immediately, including on a hang-up followed by another call.
    const cancel = closing => {
      const now = ctx.currentTime
      if (closing || start > now) {
        node.stop()
        cleanup()
      } else {
        level.gain.setValueAtTime(1, now)
        level.gain.linearRampToValueAtTime(0, now + .016)
        node.stop(now + .017)
      }
    }
    return { start, end: start + duration, cancel, ended }
  }
}
