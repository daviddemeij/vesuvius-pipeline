"""Install a verified lower-loss solution for the paired 846B flattening runs."""
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from ..io import require,atomic
from ..io import sha
from .solve import SOL,loss


def accept():
    root=Path('candidate')
    while not (root/'complete.json').exists():
        if Path('polish.status').exists():
            require(Path('polish.status').read_text().strip()=='0','Check the warm solve')
        time.sleep(20)
    check=json.loads((root/'complete.json').read_text())
    source=json.loads(Path('capture/complete.json').read_text())
    require(check['source']==source and (source["run"]=="four-grid-846b" or sha("capture/complete.json")=="bfda248b72b91080c733f3fecf23f9966f281f30dd9d0c8c5dfe655f1a040c10"),"Source changed")
    require(check["cross_weight"]==int(os.getenv('WINDING_CROSS','1')),"Wrong graph")
    e=np.load(SOL/'edges.npy',mmap_mode='r')
    y=np.load(root/'turn.npy')
    missed=loss(e,y)/e["w"].sum(dtype='f8')
    stages=check['stages']
    baseline=stages['aligned'] if stages.get('direct') else stages['coarse']
    require(abs(missed-check['missed'])<1e-8 and missed<baseline,"Unexpected objective")
    require(len(e)==check["links"] and len(y)==check['patches'],'Graph size mismatch')
    for f in ('turn.npy','cc.npy','grade.npy'):
        dest=SOL/f
        if not dest.exists():shutil.copyfile(root/f,dest)
        require(sha(dest)==sha(root/f),'Solution changed')
    atomic(SOL/'complete.json',check)
    print("verified warm solve",float(missed),flush=True)


if __name__=="__main__":accept()
