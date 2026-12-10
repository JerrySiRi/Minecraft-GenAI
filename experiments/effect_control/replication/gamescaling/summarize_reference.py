"""Print the published three-model table from the frozen reference outcomes."""
import json
from pathlib import Path

from ..mcu_subset_protocol import TASKS

HERE = Path(__file__).resolve().parent


def main():
    old = json.loads((HERE.parent / 'mcu_reference/outcomes.json').read_text())
    game = json.loads((HERE / 'reference/results.json').read_text())
    if isinstance(old, dict):
        old = old.get('outcomes', old.get('paired', old.get('results')))
    rows = old + game
    models = ('steve', 'jarvis', 'gamescaling-2b-s1')
    labels = dict(zip(TASKS, ('Collect Wood', 'Collect Dirt', 'Hunt Pigs', 'Mine Iron Ore', 'Combat Spiders')))
    print('| Task | STEVE-1 | JarvisVLA | GameScaling-2B-S1 |')
    print('| --- | ---: | ---: | ---: |')
    for task in (*TASKS, 'overall'):
        n = 250 if task == 'overall' else 50
        counts = [sum(r['success'] is True for r in rows if r['model'] == model and
                      (task == 'overall' or r.get('task_id', r.get('task')) == task)) for model in models]
        print('| ' + labels.get(task, 'Overall') + ' | ' + ' | '.join(f'{100*k/n:.1f}% ({k}/{n})' for k in counts) + ' |')


if __name__ == '__main__':
    main()
