"""Stage runner. Each output directory is one isolated, resumable reconstruction."""
import argparse, contextlib, fcntl, json, os, sys, time, subprocess
from pathlib import Path

from .io import atomic, sha, require

def children(commands):
    jobs={}
    try:
        for name,cmd in commands.items():
            f=Path("logs")/(name+".log")
            with f.open("ab") as log:
                jobs[name]=subprocess.Popen([sys.executable,"-u","-m",*cmd],stdout=log,stderr=subprocess.STDOUT)
        while jobs:
            for name,p in list(jobs.items()):
                if p.poll() is None:continue
                if p.returncode:
                    raise RuntimeError(f"{name} exited with {p.returncode}, see logs/{name}.log")
                del jobs[name]
            time.sleep(2)
    finally:
        for p in jobs.values():
            if p.poll() is None:p.terminate()
        for p in jobs.values():
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()


def settings():
    for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","BLOSC_NTHREADS"):
        os.environ[k]="1"
    os.environ.setdefault("OMP_NUM_THREADS","4")
    os.environ.update(WINDING_ALIGNED="fast",WINDING_CROSS="1",PYTHONDONTWRITEBYTECODE="1")
    if not __debug__:raise RuntimeError("The pipeline requires Python assertions enabled.")


def capture(args):
    from .wsm.predict import run
    run(args.wsm,args.backend,args.device,args.limit,args.workers,bool(os.getenv("ROLLING_FIELDS")))


def graph(args, predict=False):
    from .plan import prepare
    rows=prepare()
    if not predict:
        meta=json.loads(Path("capture/complete.json").read_bytes())
        require(meta['tiles']==len(rows),'A limited pilot cannot be unrolled as a whole scan')
    tasks={}
    if predict:
        os.environ['ROLLING_FIELDS']='1'
        tasks['predict']=['vesuvius_unroll.cli','predict','--work','.', '--wsm',str(args.wsm),
                          '--backend',args.backend,'--device',args.device,'--workers',str(args.workers),'--child']
    if not Path('bands/complete.json').exists():
        tasks['build']=['vesuvius_unroll.geometry.build']
    for i in range(args.slab_workers):
        tasks[f"slab-{i}"]=['vesuvius_unroll.geometry.early',str(i),str(args.slab_workers)]
    children(tasks)
    require(json.loads(Path('bands/complete.json').read_bytes())['source']==json.loads(Path('capture/complete.json').read_bytes()),"Wrong prediction run")


def execute(args):
    cmd=args.command
    if cmd=='plan':
        from .plan import prepare
        print(len(prepare()),sha('plan/tiles.npy'))
        return
    if cmd=='predict':
        capture(args)
        return
    if cmd in ('run','build'):
        graph(args,cmd=='run')
        if cmd=='build':return
    if cmd in ('run','solve','unroll'):
        if not Path('bands/complete.json').exists():graph(args)
        if not Path("turns/complete.json").exists():
            children({'solve':['vesuvius_unroll.geometry.solve']})
        if cmd=='solve':return
    if cmd in ('run','unroll','flatten'):
        from .geometry import layout,attach,strain
        if not Path("layout/layout.json").exists():
            layout.run(screen=.000055,intrinsic=False,iterations=300,cycles=8,stiffness=.003,axial=True,conflict_cells=8.)
        if not Path('layout/attachments/receipt.json').exists():attach.run('.')
        if not Path('layout/strain/receipt.json').exists():strain.run()
    if cmd in ('render','run'):
        from .geometry.texture import sample
        from .export import export
        if not Path('layout/ct.json').exists():sample()
        export()
    if cmd=='ink' or (cmd=='run' and args.ink):
        from .ink.runner import run
        run(args.reader,args.batch)
    if cmd=='verify':
        from .verify import verify
        verify()


def main():
    settings()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["plan","predict","build","solve","flatten","unroll","render","ink","run","verify"])
    parser.add_argument("--scroll",default="PHerc0846B",choices=["PHerc0846B"])
    parser.add_argument("--work",type=Path,default=Path("runs/PHerc0846B"))
    parser.add_argument("--ct",type=Path,help="Local directory of raw Zarr L0 chunks. Default: verified public S3 stream")
    parser.add_argument("--wsm",type=Path,default=Path("models/wsm_v3.pt"))
    parser.add_argument("--reader",type=Path,default=Path("models/reader-v5.pt"))
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--backend",choices=["auto","eager","graph","sm89"],default="auto")
    parser.add_argument("--limit",type=int,help="Only for predict. Limit scheduled tiles for a pilot.")
    parser.add_argument("--ink",action="store_true")
    parser.add_argument("--batch",type=int,default=6)
    parser.add_argument("--workers",type=int,default=24)
    parser.add_argument("--slab-workers",type=int,choices=range(4),default=1)
    parser.add_argument("--child",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.limit is not None and args.command!='predict':parser.error("--limit only applies to predict")
    if args.ct:os.environ["VESUVIUS_CT"]=str(args.ct.resolve(strict=True))
    args.wsm,args.reader=args.wsm.resolve(),args.reader.resolve()
    if args.command in ('predict','run') and not args.wsm.is_file():parser.error("WSM weights missing")
    if (args.command=='ink' or args.ink) and not args.reader.is_file():parser.error("Reader weights missing")
    args.work.mkdir(exist_ok=True,parents=True)
    with contextlib.chdir(args.work), open(".lock","a") as lock:
        if not args.child:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        Path("logs").mkdir(exist_ok=True)
        started=time.monotonic()
        execute(args)
        atomic(Path("logs")/(args.command+".json"),dict(seconds=time.monotonic()-started))
        print("completed",args.command,round(time.monotonic()-started,2),flush=True)

if __name__=="__main__":main()
