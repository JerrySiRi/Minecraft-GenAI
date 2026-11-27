"""Frozen visual process judge and evidence-conditioned guidance revision.

The judge receives RGB and executed controls, never event counters, world
coordinates, candidate rationales or selection labels. Its ordinal rewards are
predictions, not verified progress. Unknown and invalid answers remain null.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from .arena import TASK_TEXT, layout_id
from .client import Client, image_part, text_part


AXES = {
    'alignment': (
        'Compare the target position relative to the crosshair at the image center. '
        'Did aiming alignment improve, stay unchanged, or worsen? If the target disappeared '
        'or cannot be identified, choose UNKNOWN rather than assuming misalignment.',
        {'IMPROVED': 1, 'UNCHANGED': 0, 'WORSENED': -1, 'UNKNOWN': None}),
    'distance': (
        'Did the player get closer to the task target, remain at the same distance, or get farther? '
        'A camera rotation alone does not establish a distance change. '
        'Do not invent metric distances. If visual evidence is insufficient choose UNKNOWN.',
        {'CLOSER': 1, 'UNCHANGED': 0, 'FARTHER': -1, 'UNKNOWN': None}),
    'effect': (
        'What task effect is visibly supported by the transition? COMPLETED means the target log '
        'was visibly broken or the sheep visibly killed. PARTIAL means visible breaking progression '
        'or a visible hit without completion. NONE means no visible task effect. '
        'Executing attack alone is not evidence of a hit; choose UNKNOWN when ambiguous.',
        {'COMPLETED': 2, 'PARTIAL': 1, 'NONE': 0, 'UNKNOWN': None}),
}


def plain(text):
    return text.split('</think>')[-1].replace('<|im_end|>', '').strip()


def parse_judgment(text, axis):
    note = plain(text)
    match = re.match(r'^([A-Z]+)\b', note)
    label = match[1] if match else None
    valid = label in AXES[axis][1]
    return {'valid': valid, 'label': label if valid else None,
            'reward': AXES[axis][1][label] if valid else None,
            'evidence': note, 'verified': False}


def compact_controls(actions):
    segments = []
    for action in actions:
        controls = {k: v for k, v in action.items()
                    if (any(v) if k == 'camera' else bool(v))}
        if segments and segments[-1]['controls'] == controls:
            segments[-1]['ticks'] += 1
        else:
            segments.append({'controls': controls, 'ticks': 1})
    return segments


def judge_branch(client, task, branch, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    segments = compact_controls(branch['executed_controls'])
    common = [text_part('Task: ' + TASK_TEXT[task]),
              text_part('BEFORE action'), image_part(branch['before']),
              text_part('AFTER action'), image_part(branch['after']),
              text_part('Actually executed controls: ' + json.dumps(segments) +
                        '. Judge visible changes, not the intended action. These are endpoints; '
                        'intermediate events may be unobservable. Ignore HUD tutorial instructions.')]
    axes = {}
    for axis, (question, labels) in AXES.items():
        query = question + ' Begin with exactly one of: ' + ', '.join(labels) + \
            '. Then explain the before/after visual evidence in at most two sentences. No JSON or game action tokens.'
        raw = client.call([
            {'role': 'system', 'content': [text_part('Compare Minecraft screenshots accurately. '
                'Uncertain visual claims must remain uncertain. Answer the specific question.')]},
            {'role': 'user', 'content': common + [text_part(query)]}],
            max_new_tokens=180, temperature=0)
        (output / f'{axis}-raw.json').write_text(json.dumps(raw, indent=2))
        axes[axis] = parse_judgment(raw['text'], axis)
        print(json.dumps({'branch': branch['id'], 'axis': axis, **axes[axis]}), flush=True)
    result = {'branch_id': branch['id'], 'axes': axes,
              'reward_vector': {k: v['reward'] for k, v in axes.items()},
              'scope': 'model_predicted_ordinal_process_rewards_not_ground_truth',
              'judge_inputs': 'before_after_RGB_and_executed_controls_only',
              'executed_segments': segments,
              'images': {key: {'path': branch[key], 'sha256': hashlib.sha256(
                  Path(branch[key]).read_bytes()).hexdigest()} for key in ('before', 'after')}}
    (output / 'judgment.json').write_text(json.dumps(result, indent=2))
    return result


def learn(client, task, groups, judgments, output):
    content = [text_part('Task: ' + TASK_TEXT[task] + '\n'
        'Learn transferable control guidance from the following groups of actual trials. '
        'The process assessments were predicted by this same frozen model from images and controls. '
        'They may be wrong: inspect the images, and do not treat a reward as ground truth. '
        'Event success below is a separate evaluator check. Starts were only approximately reconstructed. '
        'Compare all outcomes, including unsuccessful ones; never concatenate branches into one trajectory.')]
    index = {x['branch_id']: x for x in judgments}
    for group in groups:
        content.append(text_part('Shared-origin group ' + group['id']))
        for b in group['branches']:
            j = index[b['id']]
            content.extend([text_part(json.dumps({'branch_id': b['id'],
                'model_assessments': j['axes'], 'executed_controls': j['executed_segments'],
                'verified_success': b['success'], 'duration': b['duration']})),
                text_part('Before'), image_part(b['before']),
                text_part('After'), image_part(b['after'])])
    content.append(text_part(
        'Write 3 concise conditional rules in plain English for the actor. '
        'Distinguish a target that is initially off the crosshair from a target already aligned. '
        'Explain how the visual relation determines whether to correct aim or sustain an effective action, '
        'and what new evidence should change the decision. '
        'If adjustment evidence supports it, make direction conditional on the visible target position, '
        'never a universal left/right instruction. Do not invent a recovery that the trials did not show. '
        'Use only RGB-observable conditions. No fixed coordinates, branch IDs, counters, JSON, or action tokens. '
        'Do not treat absent breaking particles in a short interval as sufficient reason to stop an aligned attack. '
        'Output only the reusable rules, at most 180 words.'))
    raw = client.call([{'role': 'system', 'content': [text_part(
        'You are the learner. Produce concise control guidance grounded in trial differences.')]},
        {'role': 'user', 'content': content}], max_new_tokens=450, temperature=0)
    (output / 'learner-raw.json').write_text(json.dumps(raw, indent=2))
    note = plain(raw['text'])
    if not note or '<|action_' in note or '<|reserved_special_token_' in note or len(note) > 5000:
        raise ValueError('Learner did not generate usable natural-language guidance')
    return note


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--groups', type=Path, nargs='+', required=True)
    p.add_argument('--task', choices=TASK_TEXT, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--judge-only', action='store_true')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    groups = [json.loads(path.read_text()) for path in a.groups]
    ids = [b['id'] for g in groups for b in g['branches']]
    if len(set(ids)) != len(ids): raise ValueError('Ambiguous branch identifiers')
    for group in groups:
        if group.get('task', a.task) != a.task: raise ValueError('Task mismatch')
        if group.get('layout_seed', a.seeds[0]) not in a.seeds: raise ValueError('Exploration seed omitted')
    (a.output / 'manifest.json').write_text(json.dumps({
        'groups': [str(x.resolve()) for x in a.groups], 'task': a.task, 'seeds': a.seeds,
        'judge_model': 'gamescaling', 'frozen_weights': True,
        'reward_semantics': 'ordinal prediction; no scalar aggregation or ground-truth substitution'}, indent=2))
    client = Client('gamescaling'); judgments = []
    for group in groups:
        for i, branch in enumerate(group['branches']):
            judgments.append(judge_branch(client, a.task, branch, a.output / group['id'] / f'b{i}'))
    (a.output / 'judgments.json').write_text(json.dumps(judgments, indent=2))
    if not a.judge_only:
        note = learn(client, a.task, groups, judgments, a.output)
        doc = {'deployment_text': note, 'task': a.task, 'model': 'gamescaling',
               'learner_model': 'gamescaling', 'same_checkpoint_learner': True,
               'exploration_seeds': a.seeds,
               'exploration_layouts': [layout_id(a.task, s) for s in a.seeds],
               'frozen': True, 'exact_restore': all(g['exact_restore'] for g in groups),
               'evidence': ids, 'evidence_attribution': 'round_level_programmatic_not_claim_level',
               'scope': 'model_process_judgment_guidance_ablation',
               'judgments': str((a.output / 'judgments.json').resolve())}
        (a.output / 'guidance.json').write_text(json.dumps(doc, indent=2))
        print(json.dumps({'guidance': note}), flush=True)


if __name__ == '__main__': main()
