import torch, time
import numpy as np
from gpu import Fast
from portrait import rotation
from src.modules import dense_motion,util
torch.set_num_threads(1)
def render(self,src,rot=(0,0,0),exp=None,scale=1,dx=0,dy=0,stitch=1):
    q=self.pose(src)
    original=self.project(q,q['angles'],q['exp'])
    target=self.project(q,q['angles']+np.array(rot),q['exp'] if exp is None else exp,scale,dx,dy)
    if stitch:
        correction=self.stitch(torch.cat([original.flatten(1),target.flatten(1)],1))
        target+=stitch*correction[:,:63].view(1,21,3)
        target[:,:2]+=0
        target[...,:2]+=stitch*correction[:,None,63:]
    if not hasattr(self,'graph'):
        torch.cuda.set_per_process_memory_fraction(.38)
        self.a=original.cuda()
        self.b=target.cuda()
        self.feat=self.features(src)
        grids={}
        make=util.make_coordinate_grid
        def fixed(shape,ref):
            if tuple(shape) not in grids:grids[tuple(shape)]=make(shape,ref)
            return grids[tuple(shape)]
        util.make_coordinate_grid=dense_motion.make_coordinate_grid=fixed
        def run():
            volume=self.volume(self.feat,kp_source=self.a,kp_driving=self.b)
            result=self.decoder(volume['out'])[0].float()
            return (result.clamp(0,1).permute(1,2,0)*255).round().byte().contiguous()
        s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i in range(3):run()
        torch.cuda.current_stream().wait_stream(s)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.image=run()
    self.b.copy_(target)
    self.graph.replay()
    return self.image.cpu().numpy()
Fast.render=render
exec(open("/build/animate.py").read())
