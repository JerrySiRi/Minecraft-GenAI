"""Count every proposal, discarded branch and learner call from saved records."""
import argparse
import json
from pathlib import Path


def summarize(root):
    root=Path(root); calls=[]; groups=[]
    for path in root.glob('proposal-*.json'):
        row=json.loads(path.read_text()); calls.extend(row.get('calls',[row]))
    for path in root.glob('round-*-set-*/group.json'):
        group=json.loads(path.read_text()); groups.append(group)
        for branch in group['branches']: calls.extend(branch.get('continuation_calls',[]))
    for path in root.glob('learner-*.json'): calls.append(json.loads(path.read_text()))
    return {'model_calls':len(calls),'input_tokens':sum(c.get('input_tokens',0) for c in calls),
        'output_tokens':sum(c.get('output_tokens',0) for c in calls),
        'model_generation_seconds':sum(c.get('seconds',0) for c in calls),
        'executed_branch_ticks':sum(g['branch_ticks'] for g in groups),
        'prefix_replay_ticks':sum(g['replay_ticks'] for g in groups),
        'branch_group_wall_seconds':sum(g['wall_seconds'] for g in groups),
        'branches':sum(len(g['branches']) for g in groups),
        'successful_branches':sum(b['success'] for g in groups for b in g['branches']),
        'note':'Group wall time includes arena reconstruction. Initialization, setup tick counts and external learner retries are separate; no parallel speedup is claimed.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    data=summarize(a.root);(a.root/'costs.json').write_text(json.dumps(data,indent=2)); print(json.dumps(data,indent=2))

if __name__=='__main__': main()
