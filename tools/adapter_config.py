"""Keep simulator setup independent of model conversion and training imports."""
import json
from pathlib import Path
from app import ROOT,DATA
from towerbench.bots.refs._planc import planc_crforge as pc

def prepare():
    import torch
    src=ROOT/'.cache/research/planc.pt'
    if pc.sha256_file(src)!=pc.CHECKPOINTS['entityv2']['sha256']:raise ValueError('Unexpected Plan C checkpoint')
    raw=torch.load(src,weights_only=True,map_location='cpu')['cfg']
    env={**pc.ENV_DEFAULTS,**(raw.get('env') or {})}
    used={k:env[k] for k in pc.ENV_DEFAULTS}
    obs={k:raw['obs'][k] for k in ['wait_norm_s','since_norm_s','king_shots','show_effects'] if k in raw['obs']}
    target=DATA/'adapter.json'
    target.write_text(json.dumps(dict(env=used,obs=obs),indent=2)+'\n')

if __name__=='__main__':prepare()
