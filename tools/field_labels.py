"""Create blind reference sheets from public video for manual annotation.

Only the source pixels and sidecar rosters appear. Open the sheet before using
the record scorer. Group a swarm as a single presence of its unit type.
"""
import sys, json
import cv2, numpy as np
from tools.coverage import POOL, select, decks

FRAMES=(18,38,55)
def sheets(sets,part):
    for i in range(0,len(sets[part]),2):
        ids=sets[part][i:i+2]
        lines=[]
        for key in ids:
            row=[]
            for j in FRAMES:
                img=cv2.imread(str(POOL/str(key)/f'{j:03d}.jpg'))
                if img is None:break
                img=cv2.resize(img[215:1060],(456,714),interpolation=cv2.INTER_AREA)
                row.append(img)
            if len(row)==3:lines.append(np.hstack(row))
        if len(lines)==len(ids):
            cv2.imwrite(str(POOL/f'{part}-{i//2}.jpg'),np.vstack(lines),[cv2.IMWRITE_JPEG_QUALITY,96])

if __name__=='__main__':
    rows,sets=select()
    for part in sys.argv[1:] or ['development']:
        sheets(sets,part)
        (POOL/f'{part}-rosters.json').write_text(json.dumps({i:decks(rows[i]) for i in sets[part]}))
