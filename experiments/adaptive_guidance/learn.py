"""Build a reusable rubric pool from previously executed branch groups."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

from experiments.frozen_guidance.arena import TASK_TEXT
from experiments.frozen_guidance.client import Client, image_part, text_part
from experiments.frozen_guidance.process_reward import compact_controls
from .controller import Config, Controller


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--groups', type=Path, nargs='+', required=True)
    p.add_argument('--task', choices=TASK_TEXT, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--url', default='http://127.0.0.1:8765')
    p.add_argument('--rule-tokens', type=int, default=80)
    p.add_argument('--source-guidance', type=Path,
                   help='Provenance artifact for legacy groups missing task/layout_seed metadata')
    a = p.parse_args()
    groups = [json.loads(path.read_text()) for path in a.groups]
    ids = [b['id'] for g in groups for b in g['branches']]
    legacy = any('task' not in g or 'layout_seed' not in g for g in groups)
    source = json.loads(a.source_guidance.read_text()) if a.source_guidance else None
    if legacy:
        if (not source or source.get('task') != a.task or source.get('model') != 'gamescaling'
                or not set(ids) <= set(source.get('evidence', []))
                or not {str(path.resolve()) for path in a.groups} <= {str(Path(path).resolve()) for path in source.get('groups', [])}
                or not source.get('exploration_seeds')):
            p.error('Legacy groups require a matching --source-guidance with task, seeds, group paths and evidence IDs')
    if not ids or len(set(ids)) != len(ids) or any(g.get('task', a.task) != a.task for g in groups):
        p.error('Require nonempty groups with unique branch IDs and the requested task')
    content = [text_part('Exploration trials below are alternatives from approximately reconstructed origins. '
        'Compare ALL outcomes visually. They are not sequential observations of one trajectory. '
        'Learn reusable conditional rules across the scenes, not instructions tied to one target position. '
        'No evaluator labels are supplied; visible effects can remain uncertain.')]
    for group in groups:
        for branch in group['branches']:
            content += [text_part(json.dumps({'group': group['id'], 'branch': branch['id'],
                'ticks': branch['duration'], 'controls': compact_controls(branch['executed_controls']),
                'error': branch.get('error')})), text_part('Before'), image_part(branch['before']),
                text_part('After'), image_part(branch['after'])]
    controller = Controller(Client('gamescaling', a.url), TASK_TEXT[a.task], a.output,
        Config(mode='fixed', rule_tokens=a.rule_tokens), initial_evidence=content)
    controller.update(0, np.array(Image.open(groups[0]['branches'][0]['before']).convert('RGB')), [])
    doc = json.loads((a.output / 'guidance-v001.json').read_text())
    seeds = source['exploration_seeds'] if legacy else [g['layout_seed'] for g in groups]
    doc.update(exploration_seeds=sorted(set(seeds)), evidence=ids,
               provenance_artifact=str(a.source_guidance.resolve()) if a.source_guidance else None,
               evidence_attribution='group_level_programmatic_not_claim_level',
               sources=[str(path.resolve()) for path in a.groups],
               exact_restore=all(g['exact_restore'] for g in groups),
               semantic_quality='unverified_model_generated_rules')
    (a.output / 'guidance.json').write_text(json.dumps(doc, indent=2))
    print(doc['deployment_text'])


if __name__ == '__main__': main()
