"""Compile expressive 3D head movements. Frames are on a 24 Hz time scale.

Usage: python -m call.tools.rig.tracks RIG_FOLDER. Writes states.json and tracks.json.
Every state is named by a hash of its controls, so adding takes never changes the
name of an existing pose and frames that were already rendered are reused."""
from pathlib import Path
from itertools import product
from hashlib import sha1
import json, math
import numpy as np
from scipy.interpolate import PchipInterpolator
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
# frame, pitch down, yaw, roll, neck x/y (relative projected displacement), scale
def base(t=0):return [t,0,0,0,0,0,1]
head={
 'nod': (10, [base(), [4,-1.15,-.5,-.45,0,-.002,1.001], [10,7.0,.7,.55,.001,.006,1.007], [17,-.45,.25,.65,0,-.001,1.003], [21,.78,-.18,.2,0,.001,1], base(28)]),
 'shake': (7,[base(),[7,.25,7.2,-1,-.004,.001,1.001],[15,.85,-6.9,.97,.004,.001,1.001],[23,-.42,3.1,-.23,-.001,0,1],base(31)]),
 'tilt': (13,[base(),[4,-.42,.2,1,.001,-.001,1.001],[13,-1.9,2.7,5.35,.007,-.002,1.006],[18,-.9,3.1,5.18,.007,-.001,1.007],[27,.4,.8,.96,.001,.001,1.001],base(32)]),
 'steady': (10,[base(),[10,-.55,.28,-.14,-.001,-.0015,1.002],[17,.21,.36,-.24,-.001,.0005,1.002],base(26)]),
 'listen': (8,[base(),[3,-.3,-.4,-.3,-.001,-.001,1.003],[8,3.3,-.9,-1.1,-.002,.002,1.009],[14,-.38,-.38,-.82,0,-.001,1.006],base(19)]),
 'breath': (9,[base(), [9,-.6,-.45,.24,-.001,-.0018,1.003],base(18)]),
 'attend': (9,[base(),[9,.95,.68,-.86,.002,.001,1.004],base(20)]),
 'rest': (8,[base(), [8,-.22,.35,-.32,.001,-.0005,1.001],base(14)]),
 'blink': (6,[base(),[6,.72,-.42,-.51,-.001,.0018,1.002],base(14)]),
 'think': (14,[base(),[6,-1.6,2.2,1.1,.003,-.002,1.001],[14,-3.1,4.6,2.3,.006,-.003,1.002],[24,-2.8,4.2,2.1,.005,-.003,1.002],[33,-.6,.9,.4,.001,-.001,1.0],base(40)]),
}
steps={'nod':[0,4,6,8,10,13,17,21,24,28],
       'shake':[0,3,5,7,9,11,13,15,18,21,23,27,31],
       'tilt':[0,4,7,10,13,18,21,24,27,32],
       'steady':[0,4,7,10,14,17,21,26],
       'listen':[0,3,6,8,11,14,19],
       'breath':[0,5,9,14,18], 'attend':[0,5,9,14,20], 'rest':[0,4,8,14], 'blink':[0,3,4,5,6,7,9,11,14]}
motions=[('breath','neutral'),('blink','blink'),('nod','smile'),('tilt','curious'),('shake','serious'),('rest','neutral'),('listen','neutral'),('attend','neutral'),
         ('steady','neutral'),('steady','smile'),('steady','curious'),('steady','serious'),('nod','neutral'),('shake','neutral'),('tilt','neutral')]
motions.extend([item for item in product(['nod','tilt','shake'],['smile','curious','serious','blink']) if item not in motions])
# Expressions added later. Appending keeps every earlier take and pose unchanged.
LATER=['happy','warm','concerned','surprised','thinking']
motions.extend(product(['steady','nod','tilt','shake'],LATER))
motions.extend([('listen','warm'),('think','thinking')])
def ease(t):
 t=float(np.clip(t,0,1))
 return t*t*(3-2*t)
def value(h,e,t):
 peak,points=head[h]
 length=points[-1][0]
 if t in (0,length):return [*base()[1:],'neutral',0]
 q=np.array(points,dtype=float)
 c=PchipInterpolator(q[:,0],q[:,1:],axis=0)(t)
 if e=='blink':
    edges=[peak-3,peak-1,peak,peak+2,peak+5]
    weight=PchipInterpolator(edges,[0,.94,1,.56,0])(t) if edges[0]<t<edges[-1] else 0
 elif e=='neutral':weight=0
 else:
    weight=ease(t/peak)*ease((length-t)/(length*.42))
 return [*[round(float(x),5) for x in c],e if weight>.001 else 'neutral',round(float(weight),4)]
states={}
def sample(h,e,t):
 v=value(h,e,t)
 key=sha1(json.dumps(v).encode()).hexdigest()[:14]
 states[key]=v
 return key
if __name__=='__main__':
 takes=[]
 for h,e in motions:
    peak,points=head[h]
    frames=list(range(points[-1][0]+1))
    if e=='blink':frames=sorted(set(frames+[peak-3,peak-2,peak-1,peak,peak+1,peak+2,peak+4,peak+5]))
    keys=[sample(h,e,i) for i in frames]
    takes.append(dict(name=h+'-'+e,head=h,expression=e,peak=peak,length=frames[-1],sourceFrames=frames,keys=keys))
 (root/'states.json').write_text(json.dumps(states,indent=1))
 (root/'tracks.json').write_text(json.dumps(takes,indent=1))
 print(len(states),'distinct 3D control states over',len(takes),'takes covering',sum(x['length'] for x in takes),'video frames')
