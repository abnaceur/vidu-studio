"""Report the 3D face scale and offset that LivePortrait sees inside a crop. Runs in the container."""
import json, sys
import numpy as np
import portrait
from PIL import Image
box = json.loads(sys.argv[1])
image = Image.open('/profile.jpeg').convert('RGB')
portrait.inputs = lambda key, size: image.crop(tuple(box))
motion = portrait.model(portrait.MotionExtractor, 'motion_extractor')
x = portrait.inp('person', 0)
q = motion(x)
print(json.dumps(dict(scale=float(q['scale'].flatten()[0]), t=[float(v) for v in q['t'].flatten()[:2]],
      angles=[portrait.angle(q[n]) for n in ('pitch', 'yaw', 'roll')])))
