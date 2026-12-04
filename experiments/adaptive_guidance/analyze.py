"""Summarize MCU adaptive runs, including additional guidance GPU costs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from datetime import datetime, timezone, timedelta
import csv


def quantile(values, q):
    if not values: return None
    values = sorted(values)
    return values[round((len(values)-1)*q)]


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def summarize(root, gpu_samples=()):
    root = Path(root)
    summary = json.loads((root / 'summary.json').read_text())
    if summary['status'] != 'completed':
        return {'run': root.name, 'status': 'infrastructure_error', 'success': None}
    episode = root / f"attempt-{summary['selected_attempt']:02d}" / 'episode'
    result = json.loads((episode / 'result.json').read_text())
    method = json.loads((episode / 'method.json').read_text())
    calls = read_lines(episode / 'model-calls.jsonl')
    guidance = []
    for path in (episode / 'guidance').glob('[0-9]*.json'):
        doc = json.loads(path.read_text())
        if 'output_tokens' in doc and 'prompt' in doc: guidance.append(doc)
    events = read_lines(episode / 'guidance/events.jsonl')
    publications = read_lines(episode / 'guidance/publication.jsonl')
    decisions = read_lines(episode / 'decisions.jsonl')
    queue = [c.get('queue_seconds', 0.) for c in calls]
    costs = lambda rows: {'calls': len(rows), 'input_tokens': sum(c.get('input_tokens', 0) for c in rows),
                         'output_tokens': sum(c.get('output_tokens', 0) for c in rows),
                         'generation_seconds': sum(c.get('seconds', 0.) for c in rows)}
    active_start = (episode / 'initial_telemetry.json').stat().st_mtime
    end = datetime.fromisoformat(result['finished_at']).timestamp()
    active_gpu = [sample for sample in gpu_samples if active_start <= sample['time'] <= end]
    gpu = {'samples_after_preflight': len(active_gpu),
           'mean_utilization_percent': statistics.mean(s['util'] for s in active_gpu) if active_gpu else None,
           'peak_memory_mib': max((s['memory'] for s in active_gpu), default=None)}
    return {'run': root.name, 'status': 'completed', 'success': result['success'],
            'scene': result['scene_id'], 'steps': result['steps'],
            'first_success_step': result['score']['first_success_step'],
            'collected_count': result['score']['max_count'], 'invalid_actions': result['invalid_generations'],
            'episode_seconds_including_setup': result['elapsed_seconds'],
            'supervised_seconds_including_cleanup': summary['attempts'][summary['selected_attempt']]['elapsed_seconds'],
            'mean_policy_wait_seconds': result['mean_inference_seconds'],
            'policy_wait_p95_seconds': quantile([d['policy_seconds'] for d in decisions if 'policy_seconds' in d], .95),
            'gpu': gpu,
            'actor_queue_mean_seconds': statistics.mean(queue) if queue else None,
            'actor_queue_p95_seconds': quantile(queue, .95),
            'actor': costs(calls), 'guidance': costs(guidance), 'method': method,
            'refresh_reasons': dict(Counter(e['reason'] for e in events if e['kind']=='revision')),
            'monitor_labels': dict(Counter(e['assessment'] for e in events if e['kind']=='monitor')),
            'publication_counts': dict(Counter(e['kind'] for e in publications)),
            'actor_guidance_versions': dict(Counter(d['guidance_version'] for d in decisions)),
            'scope': 'single_archived_scene_no_statistical_improvement_claim'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs', nargs='+', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu-samples', type=Path, help='nvidia-smi CSV with local host timestamps')
    p.add_argument('--gpu-utc-offset-hours', type=float,
                   default=datetime.now().astimezone().utcoffset().total_seconds()/3600,
                   help='UTC offset of the machine that recorded the GPU CSV')
    a = p.parse_args()
    samples = []
    if a.gpu_samples:
        with a.gpu_samples.open() as f:
            for row in csv.DictReader(f):
                row = {k.strip(): v.strip() for k, v in row.items()}
                samples.append({'time': datetime.strptime(row['timestamp'], '%Y/%m/%d %H:%M:%S.%f').replace(
                                    tzinfo=timezone(timedelta(hours=a.gpu_utc_offset_hours))).timestamp(),
                                'util': float(row['utilization.gpu [%]'].split()[0]),
                                'memory': float(row['memory.used [MiB]'].split()[0])})
    rows = [summarize(root, samples) for root in a.runs]
    a.output.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__': main()
