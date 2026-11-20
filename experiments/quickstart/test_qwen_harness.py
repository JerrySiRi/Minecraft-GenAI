"""Matched development runs: recipe, repaired baseline and visual grounding harness."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

from experiments.effect_control.env_factory import make_env
from experiments.effect_control.evaluation.runner import run_episode
from experiments.effect_control.policies.qwen_policy import QwenPolicy
from experiments.effect_control.policies.visual_harness import VisualHarnessPolicy
from experiments.effect_control.runtime import exclusive_runtime
from experiments.effect_control.tasks.definitions import TASKS
from experiments.effect_control.validation.recipes import RecipePolicy
from experiments.quickstart.render_qwen_episode import encode


class LoggedPolicy:
    def __init__(self, policy, mode):
        self.policy, self.mode = policy, mode
        self.metadata = dict(policy.metadata)
        self.metadata['experiment_mode'] = mode

    def predict(self, value):
        text = self.policy.predict(value)
        self.last_metrics = dict(getattr(self.policy, 'last_metrics', {}))
        print(f'{self.mode} step={value.frame_steps[-1]} {text}', flush=True)
        return text


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', choices=['recipe','baseline','harness'], default=['recipe','baseline','harness'])
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--task', choices=TASKS, default='collect_dirt')
    parser.add_argument('--model', type=Path, default=Path(os.environ.get('MODEL_ROOT', '/models')) / 'Qwen2.5-VL-3B-Instruct')
    args = parser.parse_args()
    if not 1 <= args.steps <= 600 or len(set(args.modes)) != len(args.modes):
        parser.error('Use a 1..600 step budget and unique modes')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    task = TASKS[args.task]
    save(args.output/'experiment.json', {'task':asdict(task),'seed':args.seed,'max_steps':args.steps,
                                       'modes':args.modes,'model':str(args.model),'purpose':'development comparison, not held-out benchmark',
                                       'shared_guard':'death, unexpected relocation, arena exit',
                                       'harness_uses_privileged_policy_inputs':False,'training_performed':False})
    source_root = Path(__file__).resolve().parents[1]
    for name in ['evaluation/episode_guard.py','evaluation/runner.py','executor.py','policies/visual_harness.py','policies/grounded_format.py']:
        destination=args.output/'source'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source_root/'effect_control'/name,destination)
    shutil.copy2(__file__,args.output/'experiment_script.py')
    base, deployment, summaries = None, None, []
    with exclusive_runtime():
        for mode in args.modes:
            folder=args.output/mode
            folder.mkdir()
            torch.manual_seed(args.seed)
            if mode == 'recipe':
                policy=RecipePolicy(args.task)
            else:
                if base is None:
                    start=time.perf_counter()
                    base=QwenPolicy(str(args.model),dtype=torch.bfloat16,local_files_only=True)
                    torch.cuda.synchronize()
                    deployment={'model':base.metadata,'parameters':sum(p.numel() for p in base.model.parameters()),
                                'load_seconds':time.perf_counter()-start,'device':torch.cuda.get_device_name()}
                policy=base if mode=='baseline' else VisualHarnessPolicy(base, constrain=True)
                save(folder/'deployment.json',deployment)
            logged=LoggedPolicy(policy,mode)
            env=None
            print(f'START {mode}',flush=True)
            try:
                env=make_env(task,args.seed)
                torch.cuda.reset_peak_memory_stats()
                result=run_episode(env,logged,task,condition='G16' if mode=='harness' else 'T16',
                                   seed=args.seed,max_steps=args.steps,output=folder/'episode')
                result['peak_cuda_bytes']=torch.cuda.max_memory_allocated()
                save(folder/'result.json',result)
            finally:
                if env is not None:
                    env.close()
            rows=[json.loads(x) for x in (folder/'episode/decisions.jsonl').read_text().splitlines()]
            transition_path=folder/'episode/transitions.jsonl'
            transitions=[json.loads(x) for x in transition_path.read_text().splitlines()] if transition_path.exists() else []
            metrics={k:result[k] for k in ['status','success','steps','decisions','stop_reason','invalid_outputs','metrics','peak_cuda_bytes']}
            metrics.update(mode=mode,attack_steps=sum(bool(t['action'].get('attack')) for t in transitions),
                           forward_steps=sum(bool(t['action'].get('forward')) for t in transitions),
                           camera_steps=sum(any(abs(x)>0 for x in t['action'].get('camera',[0,0])) for t in transitions),
                           unique_actions=len({r['raw_text'] for r in rows}),
                           harness_phases=dict(Counter(r.get('model_metrics',{}).get('harness_phase','not_applicable') for r in rows)),
                           invalid_grounding=sum(r.get('model_metrics',{}).get('grounding_valid') is False for r in rows),
                           mean_decision_seconds=sum(result['latencies_seconds'])/len(result['latencies_seconds']) if rows else None)
            summaries.append(metrics)
            save(args.output/'summary.json',{'status':'running','results':summaries})
            print('RESULT '+json.dumps(metrics),flush=True)
            if result['status']=='completed':
                if mode=='recipe':
                    from PIL import Image
                    paths=sorted((folder/'episode/frames').glob('*.png'))
                    def frames():
                        for path in paths:
                            with Image.open(path) as image:
                                yield image.convert('RGB')
                    count=encode(folder/'rollout.mp4',frames(),(448,252),20)['frames']
                    assert count==result['steps']+1
                    subprocess.run([sys.executable,'-m','experiments.effect_control.validation.audit',str(folder/'episode')],check=True)
                else:
                    subprocess.run([sys.executable,'-m','experiments.quickstart.render_qwen_episode','--run',str(folder)],check=True)
            if result['status']!='completed':
                raise RuntimeError(f'{mode} infrastructure/evaluation failure: {result}')
    save(args.output/'summary.json',{'status':'completed','results':summaries})
    print('EXPERIMENT COMPLETE',flush=True)


if __name__=='__main__':
    main()
