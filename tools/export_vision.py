"""Compile our compact visual classifiers to fixed-size Core ML batches."""
import json
import argparse
from pathlib import Path
import torch
from torch import nn
from app import MODEL,ROOT
from tools.train_team import Net
from tools.train_bodies import net
from tools.train_vitals import model as vitals
from tools.export_apple import ct
import numpy as np

SHAPES={'hand':(9,48,40),'team':(12,48,40),'vitals':(12,40,64),'bodies':(6,64,64)}

def build(name):
    n,h,w=SHAPES[name]
    if name=='hand':
        count=len(json.loads((MODEL/'hand.json').read_text()))
        m=Net(count)
        m[5]=nn.Linear(480,288)
        m[-1]=nn.Linear(288,count)
    elif name=='team':m=Net()
    elif name=='bodies':m=net(209)
    elif name=='vitals':m=vitals()
    else:raise KeyError(name)
    m.load_state_dict(torch.load(ROOT/f'.cache/{name}.pt',weights_only=True,map_location='cpu'))
    m.eval()
    with torch.no_grad():
        x=torch.randn(n,3,h,w)
        traced=torch.jit._trace.trace(m,x,check_trace=False)
        out=ct.convert(traced,inputs=[ct.TensorType(name='bgr',shape=x.shape,dtype=np.float32)],
                       outputs=[ct.TensorType(name='scores',dtype=np.float32)],convert_to='mlprogram',
                       minimum_deployment_target=ct.target.macOS14,compute_units=ct.ComputeUnit.ALL)
        path=ROOT/f'.cache/fine/{name}.mlpackage'
        out.save(str(path))
        print('Saved',name,x.shape,m(x).shape,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(802)
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='*')
    for name in ap.parse_args().names or SHAPES.keys():build(name)
