"""Repeat learner experiments on preserved branch sets without rerunning the game."""
import argparse
import json
from pathlib import Path
from .arena import TASK_TEXT,layout_id
from .client import Client
from .learning import revise,revise_prose


def main():
    p=argparse.ArgumentParser(); p.add_argument('--groups',type=Path,nargs='+',required=True)
    p.add_argument('--task',choices=list(TASK_TEXT),required=True)
    p.add_argument('--seeds',type=int,nargs='+',required=True)
    p.add_argument('--mode',choices=['structured','prose'],default='prose')
    p.add_argument('--learner-model',choices=['gamescaling','jarvis'],default='gamescaling')
    p.add_argument('--actor-model',choices=['gamescaling','jarvis'],default='gamescaling')
    p.add_argument('--previous',type=Path); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False)
    groups=[json.loads(path.read_text()) for path in a.groups]
    for group in groups:
        if 'task' in group and group['task']!=a.task: raise ValueError('Branch task mismatch')
        if 'layout_seed' in group and group['layout_seed'] not in a.seeds: raise ValueError('Missing exploration seed')
    ids=[g['id'] for g in groups]
    if len(set(ids))!=len(ids): raise ValueError('Branch-set IDs must be unique; do not merge ambiguous references')
    current=json.loads(a.previous.read_text())['deployment_text'] if a.previous else ''
    fn=revise if a.mode=='structured' else revise_prose
    doc,raw=fn(Client(a.learner_model),TASK_TEXT[a.task],current,groups,a.output/'learner.json')
    doc.update(task=a.task,model=a.actor_model,learner_model=a.learner_model,
        same_checkpoint_learner=a.actor_model==a.learner_model,exploration_seeds=a.seeds,frozen=True,
        exploration_layouts=[layout_id(a.task,s) for s in a.seeds],
        exact_restore=all(g['exact_restore'] for g in groups),groups=[str(p.resolve()) for p in a.groups],
        scope='guidance_relearning_ablation_on_preserved_development_records')
    (a.output/'guidance.json').write_text(json.dumps(doc,indent=2)); print(doc['deployment_text'])

if __name__=='__main__': main()
