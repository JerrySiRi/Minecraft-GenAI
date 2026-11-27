"""Run a bounded list of diagnostic cases with one simulator startup."""
import argparse
import json
from pathlib import Path
import re
from .arena import Arena,TASK_TEXT,layout_id
from .client import Client
from .rollout import episode


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['gamescaling','jarvis'],required=True)
    p.add_argument('--cases',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();cases=json.loads(a.cases.read_text())
    names=[]
    for c in cases:
        if not re.fullmatch('[a-z0-9_-]+',c['name']) or c['task'] not in TASK_TEXT: raise ValueError('Invalid case')
        if not 1<=c['steps']<=600 or c.get('frames',1) not in (1,3,16): raise ValueError('Invalid budget/history')
        if c['name'] in names: raise ValueError('Duplicate case name')
        if c.get('interface','native') not in ('native','semantic'): raise ValueError('Invalid policy interface')
        names.append(c['name'])
        if c.get('guidance'):
            d=json.loads(Path(c['guidance']).read_text())
            if d['model']!=a.model or d['task']!=c['task'] or not d['frozen']: raise ValueError('Guidance mismatch')
            if layout_id(c['task'],c['seed']) in {layout_id(c['task'],s) for s in d['exploration_seeds']}:
                raise ValueError('Exploration layout reused')
            c['guidance_document']=d
    if not cases: raise ValueError('No diagnostic cases')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'manifest.json').write_text(json.dumps({'model':a.model,'cases':cases},indent=2))
    from experiments.effect_control.runtime import exclusive_runtime
    with exclusive_runtime():
        arena=Arena(cases[0]['task'],cases[0]['seed'],a.output)
        try:
            client=Client(a.model);results=[]
            for c in cases:
                arena.task=c['task'];arena.reset(c['seed'])
                decision_client=client
                if c.get('interface')=='semantic':
                    if a.model!='gamescaling': raise ValueError('Semantic translator currently emits GameScaling controls')
                    from .semantic import SemanticClient
                    decision_client=SemanticClient(a.model)
                result=episode(arena,decision_client,a.output/c['name']/str(c['seed']),steps=c['steps'],frames=c.get('frames',1),
                    guidance=c.get('guidance_document',{}).get('deployment_text',''),role=c.get('role','user'),
                    feedback=c.get('feedback',False) or c.get('force_feedback',False),force_feedback=c.get('force_feedback',False),
                    temperature=c.get('temperature',0.),sampling_seed=c.get('sampling_seed'))
                results.append({'name':c['name'],**result})
            (a.output/'summary.json').write_text(json.dumps(results,indent=2))
        except Exception as exc:
            (a.output/'failure.json').write_text(json.dumps({'status':'infrastructure_error','success':None,'error':repr(exc)},indent=2))
            raise
        finally:arena.close()

if __name__=='__main__':main()
