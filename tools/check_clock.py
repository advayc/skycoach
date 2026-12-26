"""Check the relation between engine ticks and the clock a viewer sees."""
import json
import numpy as np
from tools.catalog import TABLES,INSTALL,ROOT
from app.catalog import DECKS,CARDS,FORMS
from crforge_env import VectorBattle,LadderConfig,SideSetup

def measure():
    rows=[]
    decks=DECKS[:2]
    setup=SideSetup(towers=decks[0]['tower'],king_level=13,tower_level=13,card_levels=[13]*8)
    with VectorBattle(1,1,tables=TABLES,install=INSTALL,config=LadderConfig(decision_ticks=5,level=13,tower_level=13)) as v:
        v.reset([123],*[[[CARDS[k]['row'] for k in d['cards']]] for d in decks],
                       *[[[FORMS[k] for k in d['forms']]] for d in decks],[setup],[setup])
        header=v.schema.header_fields
        for i in range(1250):
            row={key:int(v.observations[0,0,header.index(key)]) for key in ['tick','time_ms','section_left_ms','overtime','full_bar_ms']}
            if row['tick'] in (0,20,65,70,75,80,85,90,95,100,2395,2400,2440,2475,2480,3595,3600,3675,3680,3700,4800,6000,6090):
                row['can_play']=bool(v.masks[0,0,1:2305].any())
                rows.append(row)
                print(row,flush=True)
            v.actions[:]=0
            v.step()
            if v.dones[0]:break
    (ROOT/'reports/clock.json').write_text(json.dumps(rows,indent=1)+'\n')

if __name__=='__main__':measure()
