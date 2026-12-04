"""Single-trajectory frozen-guidance deployment in real Minecraft."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from PIL import Image
from .arena import Arena, TASK_TEXT, jsonable,layout_id
from .client import Client
from .native import decode


def episode(arena,client,output,*,steps=600,frames=1,guidance='',role='user',feedback=False,force_feedback=False,
            temperature=0.,sampling_seed=None,controller=None):
    if temperature<0: raise ValueError('Temperature must be nonnegative')
    sampling_seed=arena.seed if sampling_seed is None else sampling_seed
    if force_feedback and client.model!='gamescaling':
        raise ValueError('The thinking prefill probe is specific to the GameScaling template')
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    (output/'frames').mkdir()
    Image.fromarray(arena.obs['image']).save(output/'frames/000000.png')
    (output/'initial_info.json').write_text(json.dumps(jsonable(arena.info)))
    guidance_hash=hashlib.sha256(guidance.encode()).hexdigest()
    print(json.dumps({'kind':'episode_start','output':str(output),'task':arena.task,'seed':arena.seed,
                      'guidance_sha256':guidance_hash,'role':role,'feedback':feedback,'frames':frames}),flush=True)
    invalid=0; feedback_count=0; latencies=[]; tokens=0; start=time.monotonic(); score=arena.score()
    with (output/'decisions.jsonl').open('w') as decisions, (output/'transitions.jsonl').open('w') as transitions:
        while arena.step_index<steps and not score['success'] and not score['stop']:
            if controller is not None:
                guidance=controller.update(arena.step_index,arena.obs['image'],arena.executed)
                # Optional approximate exploration restores the origin before deployment.
                score=arena.score()
                if score['success'] or score['stop']: break
            images=arena.history[-frames:]
            ticks=list(range(arena.step_index-len(images)+1,arena.step_index+1))
            result=client.act(TASK_TEXT[arena.task],images,arena.executed[-2:],guidance,role,feedback,
                              frame_steps=ticks if frames>1 else (),max_new_tokens=256,
                              prefill='<think>\n' if force_feedback else '',temperature=temperature,
                              seed=sampling_seed*10000+len(latencies))
            parsed=decode(client.model,result['text']); invalid+=not parsed.valid
            feedback_count+=bool(parsed.feedback.removeprefix('Observed effect:').strip())
            latencies.append(result['seconds']); tokens+=result['output_tokens']
            begin=arena.step_index; actually=[]
            for action in parsed.ticks:
                if arena.step_index>=steps: break
                arena.step(action); score=arena.score(); actually.append(action)
                Image.fromarray(arena.obs['image']).save(output/f'frames/{arena.step_index:06}.png')
                transitions.write(json.dumps({'tick':arena.step_index,'action':action,'score':score,
                    'telemetry':jsonable(arena.info)})+'\n'); transitions.flush()
                if score['success'] or score['stop']: break
            arena.executed.append({'start_tick':begin,'ticks':actually})
            decisions.write(json.dumps({'start_tick':begin,'frame_ticks':ticks,'decoded':asdict(parsed),
                'executed_ticks':len(actually),
                'guidance_version':controller.version if controller is not None else 0,
                'active_guidance_sha256':hashlib.sha256(guidance.encode()).hexdigest(),**result})+'\n'); decisions.flush()
            print(json.dumps({'task':arena.task,'seed':arena.seed,'tick':arena.step_index,
                'valid':parsed.valid,'text':result['text'],'score':score}),flush=True)
    summary={**score,'model':client.model,'seed':arena.seed,'task':arena.task,'frames':frames,
        'policy_interface':getattr(client,'policy_interface','native'),
        'world_seed':arena.world_seed,'layout':layout_id(arena.task,arena.seed),
        'guidance_sha256':guidance_hash,'guidance_role':role,'feedback':feedback,'steps_budget':steps,
        'force_feedback':force_feedback,'nonempty_feedback_decisions':feedback_count,
        'max_new_tokens':256,
        'temperature':temperature,'sampling_seed':sampling_seed,
        'invalid_outputs':invalid,'decisions':len(latencies),'mean_latency_s':sum(latencies)/max(1,len(latencies)),
        'output_tokens':tokens,'wall_seconds':time.monotonic()-start,
        'ticks_to_success':arena.step_index if score['success'] else None,
        'recovery_rate':None,'recovery_note':'requires audited stalled/progress segments; not inferred from no event',
        'status':'completed','scope':'development_fixture_not_held_out_benchmark'}
    if controller is not None:
        summary.update(guidance_mode=controller.config.mode,guidance_costs=controller.stats(),
                       final_guidance_sha256=controller.digest,
                       guidance_sha256_note='initial text only; active hashes are recorded per decision')
    (output/'result.json').write_text(json.dumps(summary,indent=2))
    return summary


def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=['jarvis','gamescaling'],required=True)
    p.add_argument('--task',choices=list(TASK_TEXT),default='mine_oak')
    p.add_argument('--seeds',type=int,nargs='+',default=[1101]); p.add_argument('--steps',type=int,default=80)
    p.add_argument('--frames',type=int,choices=[1,3,16],default=1)
    p.add_argument('--guidance',type=Path); p.add_argument('--role',choices=['system','user'],default='user')
    p.add_argument('--feedback',action='store_true'); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--force-feedback',action='store_true')
    p.add_argument('--temperature',type=float,default=0.)
    p.add_argument('--sampling-seed',type=int)
    p.add_argument('--url',default='http://127.0.0.1:8765')
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    guide=''
    if a.guidance:
        doc=json.loads(a.guidance.read_text()); guide=doc['deployment_text']
        if doc.get('model')!=a.model or not doc.get('frozen'):
            raise ValueError('Deployment requires frozen guidance for the selected actor')
        overlap=set(a.seeds)&set(doc['exploration_seeds'])
        if overlap: raise ValueError(f'Evaluation/exploration overlap: {overlap}')
        layouts={layout_id(doc['task'],s) for s in doc['exploration_seeds']}
        if any(layout_id(a.task,s) in layouts for s in a.seeds): raise ValueError('Exploration/evaluation layout overlap')
        if doc['task']!=a.task: raise ValueError('Guidance task mismatch')
    from experiments.effect_control.runtime import exclusive_runtime
    with exclusive_runtime():
        arena=Arena(a.task,a.seeds[0],a.output)
        try:
            client=Client(a.model,a.url)
            results=[]
            for seed in a.seeds:
                arena.reset(seed)
                results.append(episode(arena,client,a.output/str(seed),steps=a.steps,frames=a.frames,
                                       guidance=guide,role=a.role,feedback=a.feedback or a.force_feedback,
                                       force_feedback=a.force_feedback,temperature=a.temperature,
                                       sampling_seed=a.sampling_seed))
            summary={'episodes':len(results),'successes':sum(r['success'] for r in results),'results':results}
            (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
        except Exception as exc:
            (a.output/'failure.json').write_text(json.dumps({'status':'infrastructure_error','success':None,'error':repr(exc)},indent=2))
            raise
        finally: arena.close()

if __name__=='__main__': main()
