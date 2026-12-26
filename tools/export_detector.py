"""One-time conversion from inspected tensor checkpoints. Runtime uses only ONNX."""
import json, os, sys
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/yolo").resolve()))
import torch
from torch import nn
from ultralytics.nn.modules import Conv, Concat, Detect, C2f, Bottleneck, DFL, SPPF
from ultralytics.nn.tasks import DetectionModel

torch.set_num_threads(3)
ALLOWED=[Conv, Concat, Detect, C2f, Bottleneck, DFL, SPPF, DetectionModel, nn.Sequential,
         nn.Upsample, nn.MaxPool2d, nn.Conv2d, nn.SiLU, nn.BatchNorm2d, nn.ModuleList]

def convert(file, res):
    with torch.serialization.safe_globals(ALLOWED):
        ckpt=torch.load(file, weights_only=True, map_location="cpu")
    model=ckpt["model"].float().eval()
    names=[model.names[i] for i in range(len(model.names))]
    print(len(names),names,flush=True)
    model.fuse(verbose=False)
    detect=model.model[-1]
    detect.export=True
    detect.format='onnx'
    width=round(res*568/896/32)*32
    x=torch.zeros(1,3,res,width)
    with torch.no_grad():
        print(model(x).shape)
        output=file.with_suffix(f'.{res}.onnx')
        torch.onnx.export(model,(x,),str(output),input_names=['rgb'],output_names=['detections'],
                          opset_version=17,dynamo=False)
        output.with_suffix('.json').write_text(json.dumps(names))
if __name__=="__main__":
    for src in sys.argv[1:]:
        for res in [640,800,512]:
            convert(Path(src),res)
