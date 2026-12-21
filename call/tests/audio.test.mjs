import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import test from "node:test"

// The browser loads audio.js as an ES module. Node also runs this suite on v20.
const module = readFileSync(new URL("../static/audio.js",import.meta.url))
const { VoiceGate } = await import("data:text/javascript;base64," + module.toString("base64"))

function simulate(early=true) {
  const drafts = [], turns = []
  const gate = new VoiceGate({
    canListen: () => "listen", onStart() {}, onMeter() {},
    onPause: early ? pcm => drafts.push(pcm) : null,
    onFinish: (pcm, id) => turns.push({pcm, id}),
  })
  const blocks = (n, level=0) => {
    for (let i=0; i<n; i++) gate.push(new Int16Array(320).fill(level))
  }
  return {gate, blocks, drafts, turns}
}

test("transcription gets a head start without committing while the caller hesitates", () => {
  const {blocks, drafts, turns} = simulate()
  blocks(30, 4000)
  blocks(9)
  assert.equal(drafts.length, 0)
  blocks(1)
  assert.equal(drafts.length, 1)
  blocks(15)
  assert.equal(turns.length, 0)
  blocks(1)
  assert.deepEqual(turns, [{pcm:null, id:1}])
})

test("speech resuming after 400 ms replaces the draft and retains the complete phrase", () => {
  const {blocks, drafts, turns} = simulate()
  blocks(22, 3000)
  blocks(20)
  blocks(25, 4000)
  blocks(32)
  assert.equal(turns.length, 0)
  assert.equal(drafts.length, 2)
  assert.equal(drafts[1][0], 3000)
  assert.equal(drafts[1][44*320], 4000)
  blocks(1)
  assert.deepEqual(turns, [{pcm:null, id:2}])
})

test("microphone reset discards uncommitted speech and short clicks stay silent", () => {
  const {blocks,gate,drafts,turns} = simulate()
  blocks(2,3500)
  blocks(40)
  assert.equal(drafts.length,0)
  blocks(20,4200)
  blocks(12)
  gate.reset()
  blocks(40)
  assert.equal(drafts.length,1)
  assert.equal(turns.length,0)
})

test("the non-speculative path still sends one complete microphone buffer", () => {
  const {blocks,drafts,turns} = simulate(false)
  blocks(20,3000)
  blocks(26)
  assert.equal(drafts.length,0)
  assert.equal(turns.length,1)
  assert.equal(turns[0].pcm.length,46*320)
})
