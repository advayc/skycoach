"""Split the public Plan C policy so timing decisions can skip the expensive position head."""
from __future__ import annotations

import sys
from unittest.mock import patch
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from towerbench.bots.refs._planc import planc_crforge as pc

torch.set_num_threads(2)

class Action(torch.nn.Module):
    def __init__(self, net, keys):
        super().__init__()
        self.net = net
        self.keys = keys

    def forward(self, h, c, *features):
        obs = dict(zip(self.keys, features))
        out, (nh, nc) = self.net.forward_policy(obs, (h, c))
        logits = self.net.policy_logits(out["card"])
        return logits, nh, nc, out["f16"], out["skip"], out["hand"]

class Place(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, nh, memory, meta, hand, choice):
        return self.net.place_logits(dict(h=nh, f16=memory, skip=meta, hand=hand), choice)

def synthetic(n, b):
    shape={
        'scal':(15,), 'hand_id':(5,), 'hand_form':(5,), 'hand_num':(5,3),
        'deck_id':(8,), 'deck_form':(8,), 'opp_id':(8,), 'opp_form':(8,),
        'opp_num':(8,3), 'ab_id':(2,), 'ab_num':(2,2), 'pend_id':(2,),
        'pend_num':(2,3),'last_id':(1,), 'last_num':(2,), 'card_mask':(7,),
        'tstate':(), 'ent_id':(n,1), 'ent_num':(n,18), 'ab_ext':(2,3), 'hand_ext':(5,2),
        'opp_ext':(8,2), 'ent_ext':(n,11), 'ent_combat':(n,30), 'opp_cycle':(8,5)}
    o={}
    for k,dims in shape.items():
        if k.endswith('_id') or k=='tstate':
            o[k]=torch.randint(0, 12, (b,*dims), dtype=torch.int16)
        elif k.endswith('_form'):
            o[k]=torch.randint(0,3,(b,*dims),dtype=torch.int8)
        else:
            o[k]=torch.rand(b,*dims)
    o['card_mask']=torch.ones(b,7,dtype=torch.bool)
    o['ent_combat'].zero_()
    o['ent_num'][:,:,0] = 1
    o['ent_num'][:,-2:,0]=0
    return o

@torch.no_grad()
def convert(source,prefix,sha):
    torch.manual_seed(73)
    net, cfg, digest, step = pc.load_planc_model(source,threads=2,expected_sha256=sha)
    net.ent_trim=False
    print(step, digest, cfg.obs,net.noop_bias,flush=True)
    action_o=['logits','nh','nc','memory','meta','hand']
    o=synthetic(12,2)
    action_i=['h','c',*o]
    place_i=['nh','memory','meta','hand','choice']
    action=Action(net,list(o)).eval()
    place=Place(net).eval()
    x=(*net.init_state(2,'cpu'),*o.values())
    y=action(*x)
    z=(y[1],*y[3:],torch.tensor([1,4]))
    def export(mod,args,inputs,outputs,file):
        dynamic={k:{0:'batch'} for k in inputs+outputs}
        for k in dynamic:
            if k.startswith('ent_'): dynamic[k][1]='entities'
            if k in ('memory','meta'): dynamic[k][1]='tokens'
        def trace_eye(n, m=None, *, dtype=None, device=None, **kwargs):
            a=torch.arange(n,device=device)
            b=torch.arange(n if m is None else m,device=device)
            return (a[:,None]==b[None,:]).to(dtype or torch.float32)
        with patch.object(torch, "eye", trace_eye):
            torch.onnx.export(mod,args,file,opset_version=18,dynamo=False,
                          input_names=inputs,output_names=outputs,dynamic_axes=dynamic)
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=2
        sess=ort.InferenceSession(file,opt,providers=['CPUExecutionProvider'])
        print(file,[n.name for n in sess.get_inputs()],flush=True)
        return sess
    a=export(action,x,action_i,action_o,prefix+'-action.onnx')
    p=export(place,z,place_i,['tiles'],prefix+'-place.onnx')
    for n,b in [(12,2),(7,1),(21,5),(32,1),(44,2)]:
        ob=synthetic(n,b)
        x=(*net.init_state(b,'cpu'),*ob.values())
        y=action(*x)
        feed={name:arr.numpy() for name,arr in zip(action_i,x)}
        r=a.run(None,{k.name:feed[k.name] for k in a.get_inputs()})
        choice=torch.randint(1,5,(b,))
        ref=place(y[1],*y[3:],choice).numpy()
        t=p.run(None,dict(zip(place_i,[r[1],*r[3:],choice.numpy()])))[0]
        print(n,b,'max abs',np.max(abs(r[0]-y[0].numpy())),np.max(abs(ref-t)),flush=True)
        for got,want in zip(r,y):np.testing.assert_allclose(got,want.numpy(),atol=0.002,rtol=.001)
        np.testing.assert_allclose(t,ref,atol=0.002,rtol=.001)
if __name__=='__main__':
    tag=sys.argv[1] if len(sys.argv)>1 else 'entityv2'
    name='planc' if tag=='entityv2' else 'kplan'
    convert(Path('.cache/research/'+name+'.pt'),'.cache/'+name,pc.CHECKPOINTS[tag]['sha256'])
