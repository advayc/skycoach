"""Export static Core ML weights and reduce class scores on device."""
import sys
from pathlib import Path
from tools.export_detector import ALLOWED,torch
import coremltools as ct
import numpy as np

class Reduce(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,x):
        y=self.model(x)
        score,label=y[:,4:,:].max(1,keepdim=True)
        return torch.cat([y[:,:4,:],score,label.float()],1)

def export(source,dest):
    with torch.serialization.safe_globals(ALLOWED):
        raw=torch.load(source,weights_only=True,map_location='cpu')['model']
    export_model(raw,dest)

def export_model(raw,dest):
    m=raw.float().eval().fuse(verbose=False)
    m.model[-1].export=True
    m.model[-1].format='onnx'
    with torch.no_grad():
        x=torch.zeros(1,3,800,512)
        r=Reduce(m).eval()
        assert r(x).shape==(1,6,8400)
        net=torch.jit._trace.trace(r,x,check_trace=False)
        ml=ct.convert(net,inputs=[ct.TensorType(name='rgb',shape=x.shape,dtype=np.float32)],
            outputs=[ct.TensorType(name='dets',dtype=np.float32)],minimum_deployment_target=ct.target.macOS14,
            compute_units=ct.ComputeUnit.ALL,convert_to='mlprogram')
        ml.save(str(dest))
if __name__=='__main__':
    export(Path(sys.argv[1]),Path(sys.argv[2]))
