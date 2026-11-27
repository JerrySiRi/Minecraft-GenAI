"""Paired development comparisons. Failures remain failures; no invented recovery."""
import argparse
import json
from pathlib import Path
import random
import statistics


def load(root):
    rows={}
    for path in Path(root).glob('*/result.json'):
        row=json.loads(path.read_text())
        if row['status']!='completed' or type(row['success']) is not bool:
            raise ValueError(f'Incomplete/infrastructure result: {path}')
        key=(row['task'],row['seed'])
        if key in rows: raise ValueError(f'Duplicate task/seed {key}')
        rows[key]=row
    if not rows: raise ValueError('No completed episodes')
    return rows


def compare(baseline,treatment):
    if baseline.keys()!=treatment.keys(): raise ValueError('Paired results must contain identical tasks and seeds')
    tasks=sorted({task for task,seed in baseline})
    report={}
    rng=random.Random(1729)
    for task in tasks:
        keys=sorted(k for k in baseline if k[0]==task)
        for k in keys:
            if baseline[k]['steps_budget']!=treatment[k]['steps_budget']:
                raise ValueError('Mismatched tick budgets')
            for field in ('model','frames','max_new_tokens','temperature','sampling_seed','policy_interface'):
                if baseline[k].get(field)!=treatment[k].get(field):
                    raise ValueError(f'Mismatched paired condition: {field}')
        a=[int(baseline[k]['success']) for k in keys]; b=[int(treatment[k]['success']) for k in keys]
        differences=[y-x for x,y in zip(a,b)]; n=len(keys)
        samples=sorted(sum(rng.choice(differences) for _ in range(n))/n for _ in range(4000))
        successful_ticks=lambda rows:[rows[k]['ticks_to_success'] for k in keys if rows[k]['success']]
        at,bt=successful_ticks(baseline),successful_ticks(treatment)
        report[task]={'n_pairs':n,'baseline_success':sum(a)/n,'treatment_success':sum(b)/n,
            'paired_difference':statistics.mean(differences),
            'paired_bootstrap_95_interval':[samples[100],samples[3899]] if n>=10 and len(set(differences))>1 else None,
            'uncertainty_note':'Bootstrap interval suppressed for fewer than 10 pairs or constant observed differences; zero discordances do not prove zero population effect.',
            'wins':differences.count(1),'losses':differences.count(-1),
            'mean_success_ticks_baseline':statistics.mean(at) if at else None,
            'mean_success_ticks_treatment':statistics.mean(bt) if bt else None,
            'baseline_invalid_outputs':sum(baseline[k]['invalid_outputs'] for k in keys),
            'treatment_invalid_outputs':sum(treatment[k]['invalid_outputs'] for k in keys)}
    return {'scope':'development_comparison_not_confirmatory','tasks':report,
        'macro_success_difference':statistics.mean(r['paired_difference'] for r in report.values()),
        'recovery_rate':None,'note':'Small pilots cannot establish generalization. Recovery requires an independent stall/progress audit.'}


def main():
    p=argparse.ArgumentParser(); p.add_argument('baseline',type=Path); p.add_argument('treatment',type=Path)
    p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    report=compare(load(a.baseline),load(a.treatment))
    a.output.write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
