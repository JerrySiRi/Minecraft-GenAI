"""Serial shared-origin exploration with an explicit restoration validity gate.

Exact mode rejects incomplete backends. The shipped Minecraft command-reset
backend is available only as a labelled feasibility pilot, not paper evidence.
"""
import argparse
import copy
import json
from pathlib import Path
import time
from PIL import Image
from .arena import Arena,TASK_TEXT,jsonable,layout_id
from .client import Client
from .learning import proposals,revise,revise_prose,sampled_proposals,perturbed_proposals
from .native import decode


def require_restore_capability(backend,approximate):
    if not backend.exact_restore and not approximate:
        raise RuntimeError('Exact shared-state branching requires world, player/entity, controller, RNG and history restoration. '
                           'This backend only reconstructs an arena and replays controls. Use --approximate-pilot '
                           'only for separately labelled feasibility data.')


def collect_group(arena,candidates,output,set_id,*,approximate=False,client=None,guidance=''):
    require_restore_capability(arena,approximate)
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    origin=arena.snapshot(); signature=arena.signature()
    Image.fromarray(arena.obs['image']).save(output/'origin.png')
    branches=[]; terminal=[]; start=time.monotonic()
    for i,candidate in enumerate(candidates):
        restored=arena.restore(origin)
        matched=restored['observable_sha256']==signature['observable_sha256']
        rgb_matched=restored['rgb_sha256']==signature['rgb_sha256']
        if arena.exact_restore and not (matched and rgb_matched):
            raise RuntimeError('State restoration audit failed')
        before=output/f'{i}-before.png'; after=output/f'{i}-after.png'
        Image.fromarray(arena.obs['image']).save(before)
        frame_dir=output/f'branch-{i}-frames'; frame_dir.mkdir()
        Image.fromarray(arena.obs['image']).save(frame_dir/f'{arena.step_index:06}.png')
        initial_telemetry=jsonable(arena.info)
        trace_path=output/f'{i}-transitions.jsonl'
        trace=trace_path.open('w')
        start_score=arena.score(); actions=[]; error=None; calls=[]
        try:
            while len(actions)<len(candidate['ticks']):
                if client is not None and actions:
                    response=client.act(TASK_TEXT[arena.task],arena.history[-1:],arena.executed[-2:],guidance,
                                        temperature=0,max_new_tokens=192)
                    calls.append(response)
                    ticks=decode(client.model,response['text']).ticks
                else:
                    ticks=candidate['ticks'][len(actions):len(actions)+4]
                begin=arena.step_index; executed=[]
                for action in ticks:
                    arena.step(action); actions.append(action); executed.append(action); score=arena.score()
                    Image.fromarray(arena.obs['image']).save(frame_dir/f'{arena.step_index:06}.png')
                    trace.write(json.dumps({'tick':arena.step_index,'action':action,'score':score,
                                            'telemetry':jsonable(arena.info)})+'\n')
                    trace.flush()
                    if score['success'] or score['stop'] or len(actions)>=len(candidate['ticks']): break
                arena.executed.append({'start_tick':begin,'ticks':executed})
                if score['success'] or score['stop']: break
        except Exception as exc:
            error=repr(exc)
        finally:
            trace.close()
        score=arena.score()
        Image.fromarray(arena.obs['image']).save(after)
        branch={'id':f'{set_id}/b{i}','candidate':{k:v for k,v in candidate.items() if k!='ticks'},
            'before':str(before.resolve()),'after':str(after.resolve()),'executed_controls':actions,
            'initial_telemetry':initial_telemetry,'terminal_telemetry':jsonable(arena.info),
            'transitions_path':str(trace_path.resolve()),'frames_path':str(frame_dir.resolve()),
            'duration':len(actions),'horizon':len(candidate['ticks']),
            'success':score['success'],'progress_delta':score['progress']-start_score['progress'],
            'stop':score['stop'],'error':error,'selected':False,
            'continuation_calls':calls,'continuation_mode':'closed_loop' if client is not None else 'open_loop',
            'observable_match':matched,'rgb_match':rgb_matched,'restore_signature':restored,
            'outcome_kind':'error' if error else ('success' if score['success'] else (
                'progress' if score['progress']>start_score['progress'] else 'no_verified_progress'))}
        branches.append(branch); terminal.append(arena.snapshot())
        (output/f'{i}.json').write_text(json.dumps(branch,indent=2))
        print(json.dumps({'branch':branch['id'],'kind':branch['outcome_kind'],'duration':branch['duration'],
                          'observable_match':matched,'rgb_match':rgb_matched}),flush=True)
    eligible=[i for i,b in enumerate(branches) if not b['error'] and not b['stop']]
    if not eligible: raise RuntimeError('No branch can continue; inspect preserved records')
    selected=max(eligible,key=lambda i:(branches[i]['success'],branches[i]['progress_delta'],-i))
    branches[selected]['selected']=True
    (output/f'{selected}.json').write_text(json.dumps(branches[selected],indent=2))
    continuation=arena.restore(terminal[selected])
    if arena.exact_restore and any(continuation[k]!=terminal[selected]['signature'][k]
                                  for k in ('observable_sha256','rgb_sha256')):
        raise RuntimeError('Selected continuation failed restoration')
    result={'id':set_id,'exact_restore':arena.exact_restore,'restore_scope':arena.restore_scope,
            'task':arena.task,'layout_seed':origin['seed'],'world_seed':arena.world_seed,
            'branches':branches,'selected_id':branches[selected]['id'],'wall_seconds':time.monotonic()-start,
            'branch_ticks':sum(b['duration'] for b in branches),
            'replay_ticks':sum(len(origin['prefix']) for _ in branches)+len(terminal[selected]['prefix'])}
    (output/'group.json').write_text(json.dumps(result,indent=2))
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('--task',choices=list(TASK_TEXT),default='mine_oak')
    p.add_argument('--model',choices=['gamescaling','jarvis'],default='gamescaling')
    p.add_argument('--seeds',type=int,nargs='+',default=[2101,2102])
    p.add_argument('--width',type=int,default=4); p.add_argument('--horizon',type=int,default=40)
    p.add_argument('--sets-per-round',type=int,default=1); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--approximate-pilot',action='store_true'); p.add_argument('--url',default='http://127.0.0.1:8765')
    p.add_argument('--proposal-mode',choices=['batch','sample','perturb'],default='sample')
    p.add_argument('--learner-mode',choices=['structured','prose'],default='structured')
    p.add_argument('--open-loop',action='store_true')
    a=p.parse_args()
    if a.proposal_mode=='batch' and a.model!='gamescaling': raise ValueError('Batch proposal schema is GameScaling-specific')
    # Fail before creating a game process when an exact backend is unavailable.
    require_restore_capability(Arena,a.approximate_pilot)
    if a.width<2 or a.horizon<4 or a.horizon%4: raise ValueError('width>=2; horizon is a positive multiple of 4')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'manifest.json').write_text(json.dumps({**vars(a),'output':str(a.output)},indent=2))
    from experiments.effect_control.runtime import exclusive_runtime
    with exclusive_runtime():
        arena=Arena(a.task,a.seeds[0],a.output)
        try:
            client=Client(a.model,a.url); guidance=''; all_records=[]
            for r,seed in enumerate(a.seeds):
                arena.reset(seed); groups=[]
                for j in range(a.sets_per_round):
                    if a.proposal_mode in ('sample','perturb'):
                        proposal_fn=sampled_proposals if a.proposal_mode=='sample' else perturbed_proposals
                        candidates,raw=proposal_fn(client,TASK_TEXT[a.task],arena.history[-1:],guidance,
                                                   a.width,a.horizon,seed+j,arena.executed[-2:])
                    else:
                        candidates,raw=proposals(client,TASK_TEXT[a.task],arena.obs['image'],guidance,a.width,a.horizon,seed+j,
                                                a.output/f'proposal-{r}-{j}.json')
                    (a.output/f'proposal-{r}-{j}.json').write_text(json.dumps(raw,indent=2))
                    if len(candidates)!=a.width:
                        raise ValueError(f'Only {len(candidates)} distinct candidates after {raw["call_count"]} calls; reduce width explicitly')
                    group=collect_group(arena,candidates,a.output/f'round-{r}-set-{j}',f'r{r}s{j}',approximate=a.approximate_pilot,
                                        client=None if a.open_loop else client,guidance=guidance)
                    groups.append(group)
                    if arena.score()['success']: break
                all_records+=groups
                # Retain previous branch references when preserving an old entry.
                learner=revise if a.learner_mode=='structured' else revise_prose
                doc,raw=learner(client,TASK_TEXT[a.task],guidance,all_records,a.output/f'learner-{r}.json')
                doc.update(task=a.task,model=a.model,learner_model=a.model,exploration_seeds=a.seeds[:r+1],
                           exploration_layouts=[layout_id(a.task,s) for s in a.seeds[:r+1]],
                           exact_restore=False,scope=arena.restore_scope,width=a.width,horizon=a.horizon,
                           proposal_mode=a.proposal_mode,learner_mode=a.learner_mode,
                           same_checkpoint_learner=True,version=r+1,frozen=True)
                (a.output/f'learner-{r}.json').write_text(json.dumps(raw,indent=2))
                (a.output/f'guidance-{r+1}.json').write_text(json.dumps(doc,indent=2))
                guidance=doc['deployment_text']
                print(json.dumps({'round':r,'guidance':guidance}),flush=True)
            (a.output/'summary.json').write_text(json.dumps({'rounds':len(a.seeds),'groups':len(all_records),
                'branch_ticks':sum(g['branch_ticks'] for g in all_records),
                'replay_ticks':sum(g['replay_ticks'] for g in all_records),
                'scope':arena.restore_scope,'exact_restore':False,'guidance_path':str(a.output/f'guidance-{len(a.seeds)}.json')},indent=2))
        except Exception as exc:
            (a.output/'failure.json').write_text(json.dumps({'status':'infrastructure_error','success':None,'error':repr(exc)},indent=2))
            raise
        finally: arena.close()

if __name__=='__main__': main()
