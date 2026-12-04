"""Small offline rubric-quality probe on preserved real observations."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from PIL import Image
from experiments.frozen_guidance.client import Client
from .controller import Config
from .stable import StableController, bounded_rule


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    decisions = [json.loads(line) for line in (a.episode/'decisions.jsonl').read_text().splitlines()]
    cfg = Config(mode='periodic', refresh_ticks=1, rubrics_per_refresh=5, rule_tokens=80, max_refreshes=2)
    c = StableController(Client('gamescaling'), 'Mine iron ore from the environment.', a.output, cfg)
    rows = []
    for tick in (0, 96, 192):
        image = np.array(Image.open(a.episode/f'guidance/observation-{tick:06}.png').convert('RGB'))
        executed = [{'start_tick': d['from_step'], 'ticks': d['actions']} for d in decisions if d['from_step'] < tick]
        c.update(tick, image, executed)
        rows.append({'tick': tick, 'pool': c.pool.copy()})
    old = []
    for path in sorted((a.episode/'guidance').glob('guidance-v*.json')):
        d = json.loads(path.read_text())
        for axis in d.get('accepted', []):
            rule = d['rubrics'][axis]['text']
            accepted, reason = bounded_rule(rule)
            old.append({'tick': d['tick'], 'axis': axis, 'accepted_by_v2_contract': accepted is not None, 'reason': reason})
    events = [json.loads(line) for line in (a.output/'events.jsonl').read_text().splitlines()]
    quality = [e for e in events if e['kind']=='rule_quality']
    report = {'scope': 'development_trajectory_format_probe_not_semantic_accuracy_or_held_out_evaluation',
              'source': str(a.episode.resolve()), 'config': asdict(cfg), 'observations': [0,96,192],
              'v2_candidates': len(quality), 'v2_accepted': sum(e['accepted'] for e in quality),
              'historical_v1_candidates': len(old),
              'historical_v1_accepted_by_v2_contract': sum(e['accepted_by_v2_contract'] for e in old),
              'costs': c.stats(), 'quality': quality, 'historical_quality': old, 'snapshots': rows}
    (a.output/'probe-summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k not in ('quality','historical_quality','snapshots')},indent=2))


if __name__ == '__main__': main()
