// Average each input interval into one 16 kHz sample. A fractional cursor
// preserves duration on 44.1 kHz devices too. No microphone monitoring.
class CallCapture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.ratio = sampleRate / 16000
    this.left = this.ratio
    this.sum = 0
    this.count = 0
    this.packet = new Int16Array(320)
  }

  process(inputs) {
    const channels = inputs[0]
    if (!channels?.length) return true
    for (const value of channels[0]) {
      let units = 1
      while (units > 1e-7) {
        const portion = Math.min(units, this.left)
        this.sum += value * portion
        this.left -= portion
        units -= portion
        if (this.left < 1e-7) {
          this.packet[this.count++] = Math.round(Math.min(1, Math.max(-1, this.sum / this.ratio)) * 32767)
          this.left = this.ratio
          this.sum = 0
          if (this.count === 320) {
            this.port.postMessage(this.packet, [this.packet.buffer])
            this.packet = new Int16Array(320)
            this.count = 0
          }
        }
      }
    }
    return true
  }
}
registerProcessor("call-capture", CallCapture)
