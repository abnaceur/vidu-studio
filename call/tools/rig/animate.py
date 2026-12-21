"""Bake the 3D head and mouth performances for one portrait. Runs inside the offline render container.

Usage: replay.py perform '[left, top, right, bottom]'. The box is the face crop in the 1254 px portrait."""
import json, sys, time
from pathlib import Path
import torch
from PIL import Image
import numpy as np
import portrait
from gpu import Fast

lp=Path('/lp')
dest=Path('/render')
source="person"
original=portrait.inputs
BOX=tuple(json.loads(sys.argv[2]))
assert len(BOX)==4 and BOX[2]-BOX[0]==BOX[3]-BOX[1]>=256
def inputs(key, size):
    if key==source:
        return Image.open('/profile.jpeg').convert('RGB').crop(BOX)
    return original(key,size)
portrait.inputs=inputs

actor=Fast()
expression=lambda name: actor.pose(name)['exp']
lip=[6,12,14,17,19,20]
eyes=[11,13,15,16,18]
neutral=expression(source)
rest=neutral.clone()
rest[:,lip,:]=expression('t94')[:,lip,:]
driving=np.load(lp/'driving.npz')
def performance(key):
    if key=='t94': return rest
    batch=torch.from_numpy(driving[key]).permute(2,0,1).float().unsqueeze(0).contiguous()/255.
    driver=actor.motion(batch)['exp'].view(1,21,3)
    target=rest.clone()
    target[:,lip,:]=driver[:,lip,:]
    return target

def shot(name,*args,**kwargs):
    file=dest/(str(name)+'.png')
    if file.is_file(): return
    frame=actor.render(source,*args,**kwargs)
    Image.fromarray(frame).save(file.with_suffix('.tmp'),format='PNG',compress_level=1)
    file.with_suffix('.tmp').replace(file)

def expressions(rest):
    """Facial expressions as edits of the model's 3D keypoints, relative to the portrait at rest.
    1-2 brows, 11/15 eyes and gaze, 13/16 lower lids and cheeks, 3/7 cheeks, 14/17/20 mouth corners."""
    # Use the original, camera-facing face at rest. Expression deltas use the
    # model's 3D forehead, eye, cheek, and mouth landmarks in its own space.
    smile=rest.clone()
    smile[:,[20,14,17,13,16,3,7],1]+=torch.tensor([-.010,-.016,.004,-.003,-.003,-.0035,-.0035])*1.13
    smile[:,17,2]+=.0022
    smile[:,[1,2],1]-=.0023
    curious=rest.clone()
    curious[:,[1,2],1]-=torch.tensor([.0095,.0145])
    curious[:,[11,15],1]-=.0021
    curious[:,[13,16],1]+=.0006
    serious=rest.clone()
    serious[:,[1,2],1]+=.0046
    serious[:,1,0]+=.0027
    serious[:,2,0]-=.0027
    serious[:,[13,16],1]-=.0012
    serious[:,[14,20],1]+=.0034
    blink=rest.clone()
    blink[:,eyes,:]=torch.lerp(neutral,expression('g156'),1.205)[:,eyes,:]
    def mix(*parts):
        out=rest.clone()
        for weight,target in parts:
            out+=weight*(target-rest)
        return out
    squint=torch.lerp(rest,blink,.2)
    # A full, Duchenne smile: raised cheeks narrow the eyes and lift the brows a little.
    happy=mix((1.42,smile),(1,squint))
    happy[:,[1,2],1]-=.0022
    # A gentle, attentive smile with slightly raised inner brows.
    warm=mix((.62,smile),(.5,squint))
    warm[:,[1,2],1]-=.0026
    # Sympathy or worry: inner brows up and drawn together, corners a little down.
    concerned=rest.clone()
    concerned[:,[1,2],1]-=.0105
    concerned[:,1,0]+=.0042
    concerned[:,2,0]-=.0042
    concerned[:,[14,20],1]+=.0036
    concerned[:,[13,16],1]-=.0010
    # Brows high and eyes wide open.
    surprised=rest.clone()
    surprised[:,[1,2],1]-=torch.tensor([.0205,.0235])
    surprised[:,[11,15],1]-=.0060
    surprised[:,[13,16],1]+=.0016
    # Thinking: the gaze moves up and aside, one brow lifts, lips press slightly.
    thinking=rest.clone()
    thinking[:,[11,15],0]-=.0085
    thinking[:,[11,15],1]-=.0040
    thinking[:,1,1]-=.0085
    thinking[:,2,1]-=.0025
    thinking[:,[14,20],1]+=.0016
    return {'neutral':rest,'smile':smile,'curious':curious,'serious':serious,'blink':blink,
            'happy':happy,'warm':warm,'concerned':concerned,'surprised':surprised,'thinking':thinking}

if sys.argv[1]=='preview':
    # One frame per expression at full strength, for tuning.
    for name,target in expressions(neutral.clone()).items():
        shot('x-'+name,(0,0,0),target,1,0,0)

if sys.argv[1]=='perform':
    rest=neutral.clone()
    speech=json.loads(Path('/build/speech.json').read_text())
    started=time.time()
    n=0
    def bake(name,*args,**kwargs):
        global n
        if (dest/(name+'.png')).exists():return
        shot(name,*args,**kwargs)
        n+=1
        if n%25==1:print('poses',n,name,round(time.time()-started,2))
    poses=[]
    for i,pose in enumerate(speech['poses']):
        key=pose['donor']
        if i==0:mouth=rest.clone()
        else:
            mouth=performance(key)
            amount=.91 if pose['label'] in ('C','M') else 1.0
            mouth[:,lip,:]=torch.lerp(neutral,mouth,amount)[:,lip,:]
        poses.append(mouth)
        bake('m'+str(i),exp=mouth)
    donors=expressions(rest)
    controls=json.loads((lp/'states.json').read_text())
    for key,values in controls.items():
        pitch,yaw,roll,dx,dy,scale,mode,level=values
        target=torch.lerp(rest,donors[mode],float(level))
        # Keep listening and emphasis toward the caller, with just a little
        # counter-rotation of the eyes during nods and lateral movement.
        if mode!='blink':
            target[:,[11,15],0]+=yaw*.00024
            target[:,[11,15],1]-=pitch*.00016
        bake('h'+key,(.88*pitch,.87*yaw,.86*roll),target,scale,dx,dy)
    print('heads ready',round(time.time()-started,2))
    for i,(a,b,_) in enumerate(speech['edges'],start=len(poses)):
        bake('m'+str(i),exp=torch.lerp(poses[a],poses[b],.5))
    for pose,seq in enumerate(speech['release'][1:],1):
        for i,idx in enumerate(seq[:-1]):
            bake('m'+str(idx),exp=torch.lerp(poses[pose],rest,(i+1)/5.))
    print('done',n,round(time.time()-started,2))

