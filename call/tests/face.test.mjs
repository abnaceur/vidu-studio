import assert from "node:assert/strict"
import test from "node:test"
import {readFileSync} from "node:fs"
import {FaceTimeline, jawAt, poseName, welcomeQuestion} from "../static/face.mjs"
import {JawAtlas, register} from "../static/jaw.mjs"

const layout = JSON.parse(readFileSync(new URL("../media/motion.json", import.meta.url)))
const cues = ["steady", "nod", "shake", "tilt"].flatMap(head =>
  ["neutral", "smile", "curious", "serious", "blink"].map(expression => ({head,expression})))

test("An imminent reply does not wait behind a new idle movement", () => {
  const face = new FaceTimeline(layout)
  const cue = {head:"nod", expression:"smile"}
  face.anticipate(10)
  assert.equal(face.at(10.3).kind, "rest")
  assert.equal(face.queue.length, 0)
  const accent = .72
  const line = face.direct({now:10.4, ready:10.46, cue, accent})
  assert.ok(Math.abs(line.start - 10.46) < 1e-6)
  assert.equal(face.at(line.start + accent).index, face.clips.get("nod-smile").peak)
  const waiting = new FaceTimeline(layout)
  waiting.anticipate(11)
  assert.equal(waiting.at(12).kind, "idle")
})

test("An already scheduled voice keeps its start time as later expressions arrive", () => {
  const cue = {head:"nod",expression:"smile"}
  const face = new FaceTimeline(layout)
  const onTime = face.direct({now:10, ready:10.06, audioEnd:14, cue, accent:1.4})
  assert.equal(onTime.start, 10.06)
  assert.ok(Math.abs(onTime.peak - 11.46) < .001)
  const late = face.direct({now:16.2, ready:15, audioEnd:18, cue, accent:.2})
  assert.equal(late.start, 15)
  assert.ok(late.peak > 16.2 && late.peak < 18)
  const stale = face.direct({now:20, ready:19, audioEnd:20.04, cue, accent:.1})
  assert.equal(stale.peak, null)
  assert.equal(face.queue.length, 0)
})

test("Only decoded idle loops are selected while a portrait joins", () => {
  const bank = new Map([["rest-neutral", true]])
  const face = new FaceTimeline(layout, bank)
  face.attend(0)
  assert.equal(face.queue.length, 0)
  assert.equal(face.idle(5).name, "rest-neutral")
  bank.set("blink-blink",true)
  assert.equal(face.idle(6).name, "blink-blink")
})

test("The first pose download covers speech while transitions are still loading", () => {
  const mouth = {width:1, height:1, midpoints:[{1:2},{0:2},{}]}
  const partial = new JawAtlas()
  const bad = new Uint32Array([1,1,2,0,0,1,2])
  assert.throws(() => partial.add(bad.buffer, mouth, true))
  assert.equal(partial.tiles.length, 0)
  const opening = new Uint32Array([1,1,2,0,1,101,102])
  partial.add(opening.buffer, mouth, true)
  assert.equal(partial.tiles[0].buffer, opening.buffer)
  const line = {start:1, end:2, frames:[0,1]}
  const pose = () => jawAt(line, 1.06, {fps:10,mouth}, partial.tiles).id
  assert.equal(pose(), 1)
  assert.throws(() => partial.add(opening.buffer, mouth, false))
  partial.add(new Uint32Array([1,1,1,2,103]).buffer, mouth, false)
  assert.equal(pose(), 2)
})

test("Only a paused two-part introduction gets a second expression", () => {
  const speech = {id:0, text:"I’m your AI representative. How can I help?",
    frames:Array(112).fill(7).fill(0, 15, 25).fill(0, 62, 72)}
  assert.equal(welcomeQuestion(speech, 24), 3.4)
  assert.equal(welcomeQuestion({...speech, id:1}, 24), null)
  assert.equal(welcomeQuestion({...speech, text:"Hello."}, 24), null)
  assert.equal(welcomeQuestion({...speech, frames:Array(96).fill(7)}, 24), null)
})

test("Every direction peaks at the selected sound and goes back to rest", () => {
  for (const cue of cues) {
    for (const accent of [.04, .62, 3.851, 6.6]) {
      const face = new FaceTimeline(layout)
      const now = 51.317
      const time = face.direct({now, ready:now + .12, cue, accent})
      assert.ok(time.start >= now + .12 - 1e-7)
      const pose = face.at(time.start + accent)
      assert.equal(pose.clip.name, poseName(cue))
      assert.equal(pose.index, pose.clip.peak)
      assert.equal(face.at(time.finish-1/24).index, pose.clip.length-1)
      assert.equal(face.at(time.finish-.00001).index, 0)
      assert.equal(face.at(time.finish).index, 0)
    }
  }
})

test("A caller can interrupt an answer at any head angle, including during a silent cue", () => {
  for (const cue of cues) {
    const face = new FaceTimeline(layout)
    const first = face.direct({now:0, ready:.1, cue, silent:true})
    face.direct({now:.02, ready:2, cue, accent:.31})
    const before = face.at(first.peak)
    face.interrupt(first.peak)
    assert.equal(face.queue.length, 1)
    const next = face.at(first.peak)
    assert.equal(next.index, before.index)
    assert.equal(next.clip, before.clip)
    assert.equal(next.kind, "recovery")
    assert.equal(face.at(first.finish).index, 0)
    assert.equal(face.at(first.finish+2).kind, "idle")
  }
})

test("Consecutive lines preserve the order and timing of their gestures", () => {
  const face = new FaceTimeline(layout)
  let ready = .1
  const spoken = []
  for (const cue of cues.slice(5)) {
    const accent = .115
    const line = face.direct({now:0, ready, cue, accent})
    assert.ok(line.start >= ready-1e-7)
    spoken.push([line.start + accent, cue])
    ready = line.start + .45
  }
  for (const [peak, cue] of spoken) {
    const pose = face.at(peak)
    assert.equal(pose.clip.name, poseName(cue))
    assert.equal(pose.index, pose.clip.peak)
  }
})

test("Speech and greeting transitions visit intermediate poses on the audio clock", () => {
  const {mouth, fps, intro} = layout
  const transitions = [...mouth.edges, ...intro.slice(1).map((id,i) => [intro[i], id])]
  for (const [a,b] of transitions) {
    const line = {frames:[a,b], start:3, end:4}
    const id = fraction => jawAt(line, 3+fraction/fps, layout).id
    assert.equal(id(0), a)
    assert.equal(id(.5), mouth.midpoints[a][b])
    assert.notEqual(id(.5), a)
    assert.notEqual(id(.5), b)
    assert.equal(id(.9), b)
    assert.equal(jawAt(line, 2, layout), null)
    assert.equal(jawAt(line, 4, layout), null)
  }
})

test("The cheek grid samples the neutral pose exactly and follows subpixel motion", () => {
  const size = 32
  const rgba = Buffer.alloc(size*size*4)
  for (let i = 0; i < rgba.length; i+=4) {
    rgba[i] = i/4%size * 5
    rgba[i+1] = Math.floor(i/4/size)*5
    rgba[i+3] = 255
  }
  const out = new Uint8ClampedArray(rgba.length)
  for (const offset of [0, 3, -5, 8]) {
    register(rgba, out, new Array(18).fill(offset), size, size)
    for (let y = 2; y < size-3; y++) {
      for (let x = 2; x < size-3; x++) {
        const idx = 4*(y*size+x)
        assert.equal(out[idx], 5*x+offset)
        assert.equal(out[idx+1], 5*y+offset)
        assert.equal(out[idx+3], 255)
      }
    }
  }
})

test("Newer expressions use their own clips, or the closest basic one on older presenters", () => {
  const face = new FaceTimeline(layout)
  assert.equal(poseName({head:"nod", expression:"happy"}, face.clips), "nod-smile")
  assert.equal(poseName({head:"tilt", expression:"concerned"}, face.clips), "tilt-serious")
  assert.equal(poseName({head:"steady", expression:"surprised"}, face.clips), "steady-curious")
  assert.equal(poseName({head:"shake", expression:"thinking"}, face.clips), "shake-neutral")
  assert.equal(poseName({head:"steady", expression:"blink"}, face.clips), "blink-blink")
  const line = face.direct({now:10, ready:10.06, audioEnd:14, cue:{head:"nod", expression:"warm"}, accent:1})
  assert.ok(line.peak > 10)
  const clips = [...layout.clips, {...layout.clips.find(c => c.name === "nod-smile"), name:"nod-happy"},
                 {...layout.clips.find(c => c.name === "listen-neutral"), name:"listen-warm"},
                 {...layout.clips.find(c => c.name === "tilt-curious"), name:"think-thinking"}]
  const rich = new FaceTimeline({...layout, clips})
  assert.equal(poseName({head:"nod", expression:"happy"}, rich.clips), "nod-happy")
  assert.equal(poseName({head:"nod", expression:"happy"}), "nod-happy")
})

test("The face glances aside to think and alternates warm listening nods", () => {
  const older = new FaceTimeline(layout)
  older.think(5)
  assert.equal(older.queue.length, 0)
  const clips = [...layout.clips, {...layout.clips.find(c => c.name === "listen-neutral"), name:"listen-warm"},
                 {...layout.clips.find(c => c.name === "tilt-curious"), name:"think-thinking"}]
  const face = new FaceTimeline({...layout, clips})
  face.think(5)
  assert.equal(face.queue.at(-1).clip.name, "think-thinking")
  assert.ok(Math.abs(face.queue.at(-1).start - 5.45) < 1e-9)
  // A reply that arrives before the glance starts replaces it.
  face.direct({now:5.2, ready:5.3, cue:{head:"nod", expression:"smile"}, accent:.3})
  assert.ok(!face.queue.some(e => e.clip.name === "think-thinking"))
  const listener = new FaceTimeline({...layout, clips})
  const names = []
  for (const now of [10, 15, 20, 25]) {
    listener.attend(now)
    names.push(listener.queue.at(-1).clip.name)
  }
  assert.deepEqual(names, ["listen-neutral", "listen-warm", "listen-neutral", "listen-warm"])
})
