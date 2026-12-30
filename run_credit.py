"""Reproduce the two loan applications, with bounded sequential jobs and an offline default."""
import argparse,datetime,hashlib,importlib.metadata as meta,json,os,platform,shutil,subprocess,sys,time
from pathlib import Path
BASE=Path(__file__).resolve().parent
LIGHT=(BASE/'credit').is_dir()
CODE=BASE/'credit' if LIGHT else BASE/'06_Python_Code/credit'
RDIR=BASE/'audit' if LIGHT else BASE/'05_R_Code'
PLAN=BASE/'checksums.json' if LIGHT else BASE/'16_Reproducibility/credit_expected.json'
ARCHIVES={'indonesia.zip':'570fb5111ac9b231bf4e027efe1fc3857d2be23aac112bf1c6b2915e4d5b30f3',
          'cooperative.zip':'debc17202a795565d07468e605b193f3041e09f8852783e5a62ffeae94ef4196'}
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(file):
    with Path(file).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(file,data):
    Path(file).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8',newline='\n')
def read(file):
    return json.loads(Path(file).read_text(encoding='utf-8-sig'))
def check(base,files):
    for key,val in files.items():
        file=(base/key).resolve()
        if not file.is_relative_to(base) or not file.is_file() or sha(file)!=val:
            raise ValueError('File missing or changed: '+key)
def locate_r(specified):
    exe=shutil.which(str(specified or 'Rscript'))
    if exe:return str(Path(exe).resolve())
    if not specified and os.name=='nt':
        root=Path(os.environ.get('ProgramFiles','C:/Program Files'))/'R'
        args=sorted(root.glob('R-*/bin/Rscript.exe'))
        if len(args)==1:return str(args[0])
    raise FileNotFoundError('Please supply --rscript with the full path to Rscript.')
def verify_outputs(directory):
    d=Path(directory).resolve()
    plan=read(PLAN)
    check(BASE,plan['sources'])
    r=read(d/'logs/credit_run.json')
    assert r['status']=='passed' and r['driver']==sha(__file__) and r['catalogue']==sha(PLAN)
    assert r['raw_hashes']==ARCHIVES
    check(d,plan['outputs'])
    return plan['outputs']
def run(opts):
    if not __debug__:raise RuntimeError('Use a standard interpreter with assertions enabled.')
    raw=opts.raw.resolve()
    out=opts.out.resolve()
    if out.exists():raise FileExistsError('Choose a fresh --out directory.')
    if out==raw or raw.is_relative_to(out):raise ValueError('Keep raw inputs separate from the output tree.')
    plan=read(PLAN)
    check(BASE,plan['sources'])
    rscript=locate_r(opts.rscript)
    if not opts.download:check(raw,ARCHIVES)
    libs={k:meta.version(k) for k in ['numpy','scipy','pandas','scikit-learn','matplotlib']}
    out.mkdir(parents=True,exist_ok=False)
    logs=out/'logs';logs.mkdir()
    env={name:'1' for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
        'NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}
    env.update(PYTHONHASHSEED='0',PYTHONOPTIMIZE='0',MPLBACKEND='Agg',
               MPLCONFIGDIR=str(logs/'mpl'),PYTHONDONTWRITEBYTECODE='1')
    data=dict(start=stamp(),argv=sys.argv,driver=sha(__file__),catalogue=sha(PLAN),python=sys.version,
          platform=platform.platform(),dependencies=libs,limits=env,sources=plan['sources'],steps=[],
          seeds=dict(model=20261230,cash_construction=2026123001,cash_assessment=2026123002,
             paired=2026123003,month_diagnostic=2026123004),status='running')
    log=logs/'credit_run.json'
    save(log,data)
    def step(script,*args,limit=112):
        r=script.endswith('.R')
        path=RDIR/script if r else (CODE.parent/script if script=='verify_transfer.py' else CODE/script)
        cmd=([rscript,'--vanilla'] if r else [sys.executable,'-X','utf8','-B'])+[str(path),*map(str,args)]
        name=path.stem
        print('Running',name,flush=True)
        cfg={**os.environ,**env}
        if r:cfg.update(LC_ALL='C',LANG='C')
        row=dict(start=stamp(),argv=cmd,timeout=limit,sha256=sha(path),exit=None)
        data['steps'].append(row);save(log,data)
        start=time.monotonic()
        so,se=[logs/(name+ext) for ext in ('.out','.err')]
        try:
            with so.open('xb') as cout,se.open('xb') as cerr:
                result=subprocess.run(cmd,cwd=out,env=cfg,stdout=cout,stderr=cerr,timeout=limit)
                row['exit']=result.returncode
            if result.returncode:
                print(se.read_text(encoding='utf8',errors='replace')[-1600:],file=sys.stderr)
                raise RuntimeError('Inspect the logs for '+name)
        except subprocess.TimeoutExpired:
            row['exit']=124
            raise
        finally:
            row.update(end=stamp(),runtime=time.monotonic()-start,stdout=sha(so),stderr=sha(se))
            save(log,data)
    try:
        if opts.download:step('acquire.py',raw,limit=154)
        check(raw,ARCHIVES)
        data['raw_hashes']={k:sha(raw/k) for k in ARCHIVES}
        rmeta=subprocess.run([rscript,'--version'],capture_output=True,timeout=12,env={**os.environ,**env},check=True)
        data['R']=(rmeta.stdout+rmeta.stderr).decode('utf8',errors='replace').strip()
        lock='07_Pilot_Experiments/lock';aux='07_Pilot_Experiments/restricted'
        ln=lock+'/lock.json';an=aux+'/restricted.json'
        d='09_Results';a=d+'/assessment';k=d+'/post';sheet=k+'/all_results.csv'
        val='12_Validation';r=val+'/credit_R_rebuild';j=val+'/credit_grade_checkB'
        step('synthetic.py')
        step('fit.py',raw,lock)
        step('restricted.py',raw,aux)
        # Reject an unexpected fitted rule before opening the assessment labels.
        check(out,{p:plan['outputs'][p] for p in (ln,an)})
        step('audit_design.py',ln,an)
        step('assess.py',raw,ln,an,a,limit=185)
        step('extended.py',a,d+'/extended')
        step('post.py',a,k)
        step('mixture.py',a+'/indonesia.json',d+'/mixture')
        step('witness.py',k,d+'/witness')
        step('months.py',a+'/indonesia.json',d+'/conditional')
        step('perturb.py',sheet,d+'/perturb')
        step('rebuild_credit.R',raw,r,limit=160)
        step('reconcile.py',d,r,ln,an,val+'/credit_match2')
        step('replace_grade.R',r+'/counts_prices.csv',j,sheet)
        step('crosscheck.py',d+'/perturb/edits.json',j+'/feasible.csv',val+'/grade_check')
        step('manual.py',raw,ln,a+'/indonesia.json',val+'/trees')
        if not LIGHT:step('verify_transfer.py',d,val+'/proof_validation')
        step('exhibits.py','.')
        hashes={p:sha(out/p) for p in plan['outputs']}
        save(logs/'computed.json',hashes)
        mismatch=[p for p,v in hashes.items() if v!=plan['outputs'][p]]
        data.update(compared=len(hashes),mismatches=mismatch)
        if mismatch:raise RuntimeError('Output hashes differ. Inspect files: '+str(mismatch))
        data['status']='passed'
        print('Exact outputs:',len(hashes),'  Main table:',out/sheet,flush=True)
    except BaseException as exc:
        data.update(status='failed',error=repr(exc))
        raise
    finally:
        data['end']=stamp();save(log,data)
        save(out/'sha256.json',{q.relative_to(out).as_posix():sha(q) for q in sorted(out.rglob('*')) if q.is_file()})
    verify_outputs(out)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,required=True,help='Location of the two original archives')
    parser.add_argument('--out',type=Path,required=True,help='New destination')
    parser.add_argument('--rscript',type=Path)
    parser.add_argument('--download',action='store_true',help='Retrieve missing archives from Mendeley Data')
    run(parser.parse_args())
