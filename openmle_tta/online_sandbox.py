"""Networkless sandbox for a single generated adapter invocation."""
from __future__ import annotations
import os
import subprocess
import time
from pathlib import Path
import numpy as np
from openmle_tta.evo_adapter import SANDBOX_EVALUATOR, CHRONOS_ENV


def execute(code, *, out, data_dir, counter, deadline, base, history, full_history, tag):
    remaining=max(0.0,deadline-time.monotonic())
    if remaining<5:return None,'global deadline reached',0.0,None,True
    if not (CHRONOS_ENV/'bin/python').exists():
        raise ValueError('OPENMLE_TTA_SANDBOX_ENV must point to a Python environment with NumPy')
    work=Path(out)/'sandbox_runs'/f'{counter:05d}_{tag}';work.mkdir(parents=True,exist_ok=True)
    (work/'candidate.py').write_text(code);(work/'evaluate.py').write_text(SANDBOX_EVALUATOR)
    np.save(Path(data_dir)/'eval_base.npy',base)
    np.save(Path(data_dir)/'eval_history.npy',history)
    np.save(Path(data_dir)/'eval_full_history.npy',full_history)
    command=['bwrap','--die-with-parent','--new-session','--unshare-all','--proc','/proc','--dev','/dev',
        '--tmpfs','/tmp','--ro-bind','/usr','/usr','--ro-bind','/bin','/bin','--ro-bind','/lib','/lib',
        '--ro-bind','/lib64','/lib64','--ro-bind',str(CHRONOS_ENV),'/venv',
        '--ro-bind',str(data_dir),'/data','--bind',str(work),'/work','--chdir','/work',
        '--setenv','PATH','/venv/bin:/usr/bin:/bin','--setenv','HOME','/tmp','--setenv','PYTHONPATH','',
        '--setenv','OPENBLAS_NUM_THREADS','1','--setenv','OMP_NUM_THREADS','1','/venv/bin/python','/work/evaluate.py']
    started=time.monotonic();timeout=min(600.0,max(1.0,remaining-2.0))
    try:
        completed=subprocess.run(command,text=True,capture_output=True,timeout=timeout,start_new_session=True,
                                 env={'LANG':'C.UTF-8'})
        message=(completed.stdout+'\n'+completed.stderr)[-12000:]
        path=work/'prediction.npy'
        result=np.load(path,allow_pickle=False) if completed.returncode==0 and path.is_file() else None
        if result is not None and (result.shape!=np.asarray(base).shape or not np.isfinite(result).all()):
            return None,'invalid output shape or nonfinite prediction',time.monotonic()-started,1,False
        return result,message,time.monotonic()-started,completed.returncode,False
    except subprocess.TimeoutExpired as exc:
        return None,'candidate execution timed out',time.monotonic()-started,None,True
