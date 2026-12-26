"""Manual tests of handheld replay layouts. See tests/phone-labels.txt."""
from tools.phone_video import TARGET,INDICES
from app import ROOT
from app.hud import Hud,portrait
from app.arena import Arena
import json,cv2
KEYS=dict(zip('FPRMBKEZGTSXDL CI'.replace(' ',''),'fireball pekka battle-ram minions bandit golden-knight electro-wizard zap royal-ghost tornado guards electro-giant baby-dragon lightning goblin-cage ice-wizard'.split()))
def data():
    h=Hud()
    field=Arena(h.digits)
    for line in (ROOT/'tests/phone-labels.txt').read_text().splitlines():
        if not line or line.startswith('#'):continue
        if ' ' not in line:idx=int(line);i=0;continue
        t,e,k=line.split()
        img=cv2.imread(str(TARGET/f'label-{idx}-{i}.jpg'))
        img,_=portrait(img)
        hand=h.read(img)
        got=[card.key for card in hand.hand[:4]]
        want=[KEYS[a] for a in k]
        truth=60*int(t.split(':')[0])+int(t[-2:])
        f=field.read(img,hand)
        yield dict(match=idx,frame=i,clock=truth,read_clock=hand.seconds,ot=t.startswith('+'),read_ot=hand.overtime,
               elixir=int(e),read_elixir=hand.elixir,hand=want,read_hand=got,towers=f.anchor_count,
               correct=sum(a==b for a,b in zip(got,want)))
        i+=1

def main():
    rows=list(data())
    assert len(rows)==48
    summary=dict(matches=len(INDICES),frames=len(rows),slots=4*len(rows),correct=sum(d['correct'] for d in rows),hands=sum(d['correct']==4 for d in rows),
        clocks=sum(d['clock']==d['read_clock'] for d in rows),clocks_phase=sum(d['clock']==d['read_clock'] and d['ot']==d['read_ot'] for d in rows),
        mana=sum(d['elixir']==d['read_elixir'] for d in rows),towers=sum(d['towers']>=3 for d in rows),
        source='AlphaClash. 3 Galaxy S21+ TV recordings at 4× with seven-card overlap. Hand checks cover only the bottom side.')
    print(summary)
    for d in rows:
        if d['correct']<4 or d['clock']!=d['read_clock'] or d['elixir']!=d['read_elixir'] or d['ot']!=d['read_ot'] or d['towers']<3:print(d)
    (ROOT/'reports/phone.json').write_text(json.dumps(dict(summary=summary,frames=rows),indent=1)+'\n')
if __name__=='__main__':main()
