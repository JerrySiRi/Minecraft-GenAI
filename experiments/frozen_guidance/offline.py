"""Run frozen native policies on VPT examples; report diagnostics, not task SR."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from .client import Client
from .native import decode


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['jarvis','gamescaling'],required=True)
    p.add_argument('--samples',type=Path,default=Path('/10623_GenAI/data/vpt-smoke/samples.jsonl'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,choices=[1,3],default=1)
    p.add_argument('--url',default='http://127.0.0.1:8765')
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=False); client=Client(a.model,a.url)
    results=[]
    for i,line in enumerate(a.samples.read_text().splitlines()):
        row=json.loads(line)
        result=client.act(row['task_text'],row['image_paths'][-a.frames:],
                          max_new_tokens=160,temperature=0)
        parsed=decode(a.model,result['text'])
        result.update(index=i,split=row['split'],source=row['source'],target_frame=row['target_frame'],
                      decoded=asdict(parsed),scope='offline_interface_smoke_not_task_success')
        (a.output/f'{i}.json').write_text(json.dumps(result,indent=2))
        print(json.dumps({k:result[k] for k in ['index','text','seconds','decoded']}),flush=True)
        results.append(result)
    summary={'model':a.model,'samples':len(results),'valid':sum(r['decoded']['valid'] for r in results),
             'mean_seconds':sum(r['seconds'] for r in results)/len(results),
             'peak_gpu_bytes':max(r['gpu_peak_bytes'] for r in results),'task_success_rate':None}
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)); print(summary)

if __name__=='__main__': main()
