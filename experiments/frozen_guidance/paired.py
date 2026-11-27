"""Run matched development comparisons with a frozen guidance artifact."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from .arena import Arena,layout_id
from .client import Client
from .rollout import episode
from .metrics import compare,load


def main():
    p=argparse.ArgumentParser(); p.add_argument('--guidance',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[1101,1102,1103])
    p.add_argument('--steps',type=int,default=120); p.add_argument('--frames',type=int,choices=[1,3,16],default=1)
    p.add_argument('--temperature',type=float,default=0.)
    p.add_argument('--conditions',nargs='+',choices=['baseline','user','system','user_feedback','prefill_baseline','prefill_user'],default=['baseline','user','system'])
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    raw=a.guidance.read_bytes(); doc=json.loads(raw)
    if set(a.seeds)&set(doc['exploration_seeds']): raise ValueError('Exploration/evaluation seed overlap')
    exploration_layouts={layout_id(doc['task'],s) for s in doc['exploration_seeds']}
    if any(layout_id(doc['task'],s) in exploration_layouts for s in a.seeds):
        raise ValueError('Different seeds produced a repeated exploration layout')
    if not doc.get('frozen'): raise ValueError('Deployment requires frozen guidance')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'guidance.json').write_bytes(raw)
    (a.output/'manifest.json').write_text(json.dumps({'guidance_sha256':hashlib.sha256(raw).hexdigest(),
        'seeds':a.seeds,'steps':a.steps,'frames':a.frames,'conditions':a.conditions,
        'temperature':a.temperature,'sampling_seed_policy':'layout_seed * 10000 + decision_index',
        'scope':'paired_development_pilot','guidance_restore_exact':doc['exact_restore']},indent=2))
    for condition in a.conditions: (a.output/condition).mkdir()
    from experiments.effect_control.runtime import exclusive_runtime
    with exclusive_runtime():
        arena=Arena(doc['task'],a.seeds[0],a.output)
        try:
            client=Client(doc['model'])
            for seed in a.seeds:
                order=list(a.conditions); random.Random(seed).shuffle(order)
                for condition in order:
                    arena.reset(seed)
                    episode(arena,client,a.output/condition/str(seed),steps=a.steps,frames=a.frames,
                        guidance='' if condition in ('baseline','prefill_baseline') else doc['deployment_text'],
                        role='system' if condition=='system' else 'user',
                        feedback=condition in ('user_feedback','prefill_baseline','prefill_user'),
                        force_feedback=condition.startswith('prefill_'),temperature=a.temperature)
            reference='baseline' if 'baseline' in a.conditions else 'prefill_baseline'
            if reference in a.conditions:
                for condition in a.conditions:
                    if condition!=reference:
                        result=compare(load(a.output/reference),load(a.output/condition))
                        result['reference_condition']=reference
                        (a.output/f'comparison-{condition}.json').write_text(json.dumps(result,indent=2))
            if {'prefill_baseline','prefill_user'}<=set(a.conditions):
                result=compare(load(a.output/'prefill_baseline'),load(a.output/'prefill_user'))
                result['reference_condition']='prefill_baseline'
                (a.output/'comparison-prefill-guidance-effect.json').write_text(json.dumps(result,indent=2))
        except Exception as exc:
            (a.output/'failure.json').write_text(json.dumps({'error':repr(exc),'status':'infrastructure_error','success':None},indent=2))
            raise
        finally: arena.close()

if __name__=='__main__': main()
