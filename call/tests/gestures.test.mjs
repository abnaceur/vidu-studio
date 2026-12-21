import test from "node:test"
import assert from "node:assert/strict"
import { accents, GesturePlanner } from "../static/gestures.mjs"

const actions = [
  {name:"lift",role:"beat",peak:12,frames:36},
  {name:"palms",role:"explain",peak:15,frames:48},
  {name:"present",role:"offer",peak:14,frames:41},
  {name:"nod",role:"listen",peak:9,frames:32},
]
const controller = () => new GesturePlanner({fps:24,actions})
const utterance = (text="It's simple.", end=5) => ({text,start:0,end,accents:[]})

test("choose a matching gesture, with room to complete it", () => {
  const p = controller()
  assert.equal(p.choose(utterance(),0).pose.name,"lift")
  assert.equal(p.choose(utterance("Would you like to try?"),0).pose.name,"present")
  assert.equal(p.choose(utterance("Two different options"),0).pose.name,"palms")
  assert.equal(p.next(0,[utterance("Hi",.25)]),null)
  assert.equal(p.next(3,[utterance("A short pause.",3.1)]),null)
})

test("time the hand stroke against actual speech peaks", () => {
  const wave = new Float32Array(24000*2)
  for(let j=0;j<1000;j++) wave[19200+j]=.3*Math.sin(j/28)*Math.sin(Math.PI*j/1000)
  const buffer = {sampleRate:24000,getChannelData:()=>wave}
  const s = {...utterance(),accents:accents(buffer)}
  const planner=controller()
  assert.equal(s.accents.length,1)
  const action=planner.choose(s,0)
  assert.ok(Math.abs(action.when+action.pose.peak/24/action.rate-.82)<.04)
  assert.equal(planner.next(0,[s]),null)
  planner.interrupt()
  assert.equal(planner.next(1,[]),null)
  assert.equal(planner.plan,null)
  assert.equal(accents({...buffer,getChannelData:()=>new Float32Array(2400)}).length,0)
})

test("leave quiet gaps, avoid repeats, and forget stale cues on interruption", () => {
  const p=controller(), starts=[]
  const phrases = Array.from({length:8}, (_,i)=>({
    ...utterance("How can I help?",3*i+3), start:i*3
  }))
  for (let i=0; i<60*24; i++) {
    const action=p.next(i/60,phrases.filter(t=>t.end>i/60))
    if (!action) continue
    const prev=starts.at(-1)
    if (prev) {
      assert.notEqual(prev.name, action.pose.name)
      assert.ok(i/60-prev.end>=1)
    }
    assert.ok(action.rate>=.93 && action.rate<=1.08)
    starts.push({name:action.pose.name,end:i/60+action.pose.frames/24/action.rate})
  }
  assert.ok(starts.length>=6 && starts.length<=8)
  p.interrupt()
  assert.equal(p.next(25,[]),null)
  p.attend(26)
  p.interrupt()
  assert.equal(p.next(26.6,[]),null)
})

test("acknowledge the caller once and suppress nodding during speech", () => {
  const p=controller()
  p.attend(0)
  assert.equal(p.next(.2,[]),null)
  assert.equal(p.next(.6,[]).pose.role,"listen")
  p.attend(1)
  assert.equal(p.next(2,[]),null)
  p.attend(7)
  p.next(7.8,[utterance("That works.",12)])
  assert.equal(p.next(8,[]),null)
})

test("a single long spoken phrase gets just one movement", () => {
  const p=controller()
  const line = utterance("That is how it works.", 8)
  const cues = Array.from({length:8*60},(_,i)=>p.next(i/60,[line])).filter(Boolean)
  assert.equal(cues.length,1)
})

test("a new question does not cancel the rest between gestures", () => {
  const p = controller()
  const first = utterance()
  const cue = p.next(0, [first]) || p.next(.025, [first])
  assert.equal(cue.pose.name, "lift")
  p.interrupt()
  p.settled(cue.pose, 1.4)
  const line = {...utterance("Two different options", 7), start: 1.8}
  assert.equal(p.next(1.8, [line]), null)
  assert.equal(p.next(2.3, [line]), null)
  assert.equal(p.next(3, [line]).pose.name, "palms")
  p.settled({role: "welcome"}, 12)
  assert.equal(p.next(12.4, [{...utterance("Thanks", 16), start: 12.4}]), null)
})
