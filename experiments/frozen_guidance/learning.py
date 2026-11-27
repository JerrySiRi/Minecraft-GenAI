"""Same-checkpoint proposal and learner; evidence stays out of deployment prompts."""
import json
import re
from pathlib import Path
from .client import image_part, text_part
from .native import decode

FIELDS=('applicability','do','avoid','expected_effect','observe_ticks','recovery','limitations','evidence')


def parse_json(text):
    text=text.split('</think>')[-1].replace('<|im_end|>','').strip()
    text=re.sub(r'^```(?:json)?\s*|\s*```$','',text)
    return json.loads(text)


def proposals(client,task,image,guidance,width,horizon,seed,raw_path=None):
    """One proposal call, with no earlier branch feedback in the proposal context."""
    prompt=(f'Task: {task}\nCurrent guidance: {guidance}\n'
        f'Propose exactly {width} distinct short alternative action sequences from the SAME image. '
        f'Each sequence executes for at most {horizon} Minecraft ticks. Each native chunk is 4 ticks. '
        'Use 1 or more chunks; a final chunk repeats until the common horizon. '
        'Use native GameScaling format: <|action_start|>X Y Z ; k1 ; k2 ; k3 ; k4 ; k5 ; k6<|action_end|>. '
        'X/Y are relative mouse movements; positive X turns right, positive Y looks down. '
        'W/A/S/D move, LB attacks, RB uses, Space jumps. Each group lasts 33ms. '
        'Consider persistence, re-aiming, approach and waiting when visually plausible. '
        'Return JSON only: {"candidates":[{"actions":["native chunk"],"reason":"short intent"}]}. '
        'Do not claim effects before execution. Do not emit an actual action outside JSON.')
    result=client.call([{'role':'system','content':[text_part('You propose controlled Minecraft experiments. Return the requested JSON.')]},
                       {'role':'user','content':[text_part(prompt),image_part(image)]}],
                      max_new_tokens=1200,temperature=.7,seed=seed)
    if raw_path: Path(raw_path).write_text(json.dumps(result,indent=2))
    doc=parse_json(result['text']); candidates=doc['candidates']
    if len(candidates)!=width: raise ValueError(f'Expected {width} candidates, got {len(candidates)}')
    seen=set()
    for c in candidates:
        if not isinstance(c['actions'],list) or not c['actions'] or len(c['actions'])*4>horizon:
            raise ValueError('Invalid sequence length')
        ticks=[]
        for text in c['actions']:
            d=decode(client.model,text)
            if not d.valid: raise ValueError(f'Invalid candidate: {d.error}')
            ticks.extend(d.ticks)
        while len(ticks)<horizon: ticks.extend(ticks[-4:])
        c['ticks']=ticks[:horizon]
        key=json.dumps(c['ticks'],sort_keys=True)
        if key in seen: raise ValueError('Duplicate executed action sequences')
        seen.add(key)
    return candidates,result


def sampled_proposals(client,task,images,guidance,width,horizon,seed,executed=()):
    """Feasible fallback: native stochastic calls, deduplicated by executed ticks.

    This costs multiple calls and does not reproduce RoboBranch's width speedup.
    A small returned set is an error rather than silently duplicated branches.
    """
    candidates=[]; calls=[]; seen=set()
    for attempt in range(width*6):
        result=client.act(task,images,executed,guidance,temperature=1.0,
                          seed=seed+attempt,max_new_tokens=192)
        parsed=decode(client.model,result['text']); calls.append(result)
        if not parsed.valid: continue
        key=json.dumps(parsed.ticks,sort_keys=True)
        if key in seen: continue
        seen.add(key)
        candidates.append({'actions':[result['text']], 'reason':'native stochastic proposal; no outcome observed',
                           'ticks':parsed.ticks*(horizon//4),'proposal_call':attempt,
                           'first_chunk_ticks':parsed.ticks})
        if len(candidates)==width: break
    return candidates,{'mode':'separate_native_sampling','requested_width':width,'actual_width':len(candidates),
                       'calls':calls,'call_count':len(calls),'distinct_executed_prefixes':len(seen)}


def perturbed_proposals(client,task,images,guidance,width,horizon,seed,executed=()):
    """Explicit ablation: native proposal plus a fixed, scene-independent aim grid.

    This is NOT K independent actor proposals. It tests whether lack of action
    diversity is preventing useful outcome contrasts. All candidates are executed
    and their physical effects remain the only learning evidence.
    """
    if width not in (2,4,8): raise ValueError('Perturbation widths are 2, 4 or 8')
    result=client.act(task,images,executed,guidance,temperature=0,max_new_tokens=192,seed=seed)
    parsed=decode(client.model,result['text'])
    if not parsed.valid: raise ValueError('Cannot diversify an invalid base action')
    import copy
    # Degrees over the first chunk, in a fixed order. No evaluator state or pixels.
    offsets=[None,(-20,0),(20,0),(-10,0),(10,0),(0,-10),(0,10),'forward']
    candidates=[]; seen=set()
    for offset in offsets:
        ticks=copy.deepcopy(parsed.ticks)
        if offset=='forward':
            for tick in ticks: tick.update(forward=1,back=0)
        elif offset is not None:
            for tick in ticks:
                tick['camera'][0]+=offset[1]/4
                tick['camera'][1]+=offset[0]/4
        key=json.dumps(ticks,sort_keys=True)
        if key in seen: continue
        seen.add(key)
        candidates.append({'actions':[result['text']],'reason':'fixed native-action perturbation ablation',
                           'perturbation_degrees':offset,'first_chunk_ticks':ticks,'ticks':ticks*(horizon//4)})
        if len(candidates)==width: break
    return candidates,{'mode':'native_plus_fixed_perturbations_ablation','calls':[result],
                       'call_count':1,'requested_width':width,'actual_width':len(candidates)}


def validate_guidance(doc,records):
    ids={r['id'] for b in records for r in b['branches']}
    entries=doc.get('entries')
    if not isinstance(entries,list) or not 1<=len(entries)<=6:
        raise ValueError('Learner must return 1..6 entries')
    for entry in entries:
        if not all(k in entry for k in FIELDS): raise ValueError('Incomplete guidance schema')
        if not isinstance(entry['observe_ticks'],int) or not 4<=entry['observe_ticks']<=600:
            raise ValueError('Invalid observation horizon')
        if not isinstance(entry['evidence'],list) or not entry['evidence']:
            raise ValueError('Uncited guidance')
        if not set(entry['evidence'])<=ids: raise ValueError('Fabricated branch citation')
        for key in set(FIELDS)-{'observe_ticks','evidence'}:
            if not isinstance(entry[key],str): raise ValueError('Expected textual rule')
    # Evidence IDs and evaluator values are deliberately absent here.
    deployment='\n'.join('\n'.join(f'{k}: {e[k]}' for k in FIELDS if k!='evidence') for e in entries)
    if len(deployment)>5000: raise ValueError('Guidance is too long')
    return deployment


def evidence_content(records,include_images=True):
    """Compact executed facts; never include a branch's unexecuted rationale."""
    content=[]
    for group in records:
        content.append(text_part('Branch set '+json.dumps({k:v for k,v in group.items() if k!='branches'})))
        for branch in group['branches']:
            compact=[]
            for action in branch['executed_controls']:
                value={k:v for k,v in action.items() if (v != [0.,0.] if k=='camera' else v)}
                if compact and compact[-1]['controls']==value:
                    compact[-1]['ticks']+=1
                else:
                    compact.append({'controls':value,'ticks':1})
            evidence={k:branch[k] for k in ('id','duration','horizon','success','progress_delta','stop','error',
                                            'selected','observable_match','rgb_match','outcome_kind')}
            evidence['executed_segments']=compact
            content.append(text_part(json.dumps(evidence)))
            if include_images:
                content += [text_part('Before'),image_part(branch['before']),text_part('After'),image_part(branch['after'])]
    return content


def revise_prose(client,task,current,records,raw_path=None):
    """Lower-format-demand learner ablation, with round-level evidence attribution.

    The program associates the whole generated note with the supplied branch set;
    this is explicitly weaker than model-produced claim-level evidence citations.
    Raw output is retained, and no hand-written control rule replaces the model.
    """
    content=[text_part(f'Task: {task}\nPrevious guidance: {current}\n'
        'The following are actual Minecraft trials. success=true means the task was completed. '
        'success=false means it was not completed within the stated duration. '
        'All outcomes belong to the supplied branch sets; do not join alternative branches into one trajectory. '
        'The starts were reconstructed approximately, so comparison is tentative, not proof of identical hidden state.')]
    content+=evidence_content(records)
    content.append(text_part('Write a short reusable note for the Minecraft player based on these trials. '
        'Use 2-4 conditional instructions: when to hold attack, when to adjust aim or approach, '
        'what visible change to check, and when the evidence is insufficient. '
        'Compare successful and unsuccessful trials accurately. A short trial without a break is not proof of a stall. '
        'The player sees only the screen and its past controls; it cannot read game counters. '
        'Do not use fixed coordinates, seeds, branch IDs, or a hard-coded left/right direction as universal advice. '
        'Do not invent successful recovery when none was observed. '
        'Output only the concise note in plain English, no JSON, no action tokens.'))
    result=client.call([{'role':'system','content':[text_part('Read the experimental evidence and write accurate, conditional control advice.')]},
                       {'role':'user','content':content}],max_new_tokens=600,temperature=0)
    if raw_path: Path(raw_path).write_text(json.dumps(result,indent=2))
    note=result['text'].split('</think>')[-1].replace('<|im_end|>','').strip()
    if not note or '<|action_' in note or len(note)>5000:
        raise ValueError('Learner did not return a bounded prose note')
    return {'deployment_text':note,'evidence':[b['id'] for g in records for b in g['branches']],
            'evidence_attribution':'round_level_programmatic_not_claim_level',
            'learner_mode':'prose','semantic_review':'required; syntactic validity is insufficient'},result


def revise(client,task,current,records,raw_path=None):
    content=[text_part(
        f'You are the learner for a frozen Minecraft VLA. Task: {task}\nCurrent guidance: {current}\n'
        'Revise guidance using ALL supplied outcomes, grouped by their origin, including unselected failures. '
        'Success, partial progress, no observed event and execution error are distinct. '
        'No event during a short horizon does NOT establish a stall. Intent is not an observed effect. '
        'Never concatenate unselected branches into a trajectory. Keep uncertain conclusions conditional. '
        'These records declare their restoration scope: if exact_restore=false, starting states may differ; '
        'do not claim a controlled causal comparison. Do not encode seeds, fixed pixels or world coordinates as rules. '
        'Actor sees RGB and executed controls ONLY. Describe checks it can make visually; no event-counter access. '
        'Return JSON only: {"entries":[{"applicability":"...","do":"...","avoid":"...",'
        '"expected_effect":"...","observe_ticks":20,"recovery":"...","limitations":"...",'
        '"evidence":["actual branch id"]}]}. At most 4 compact entries. Cite actual branch IDs for every entry.')]
    content+=evidence_content(records)
    result=client.call([{'role':'system','content':[text_part('Learn concise, evidence-grounded control guidance. Return JSON.')]},
                       {'role':'user','content':content}],max_new_tokens=1600,temperature=0)
    if raw_path: Path(raw_path).write_text(json.dumps(result,indent=2))
    doc=parse_json(result['text']); doc['deployment_text']=validate_guidance(doc,records)
    return doc,result
