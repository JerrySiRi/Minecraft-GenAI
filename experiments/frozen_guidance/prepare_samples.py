"""Extract the three bundled remote-branch examples without using target labels."""
import json
from pathlib import Path
import subprocess
import argparse
import hashlib
import time


def original_frames(rows,output,deadline=300):
    import requests
    mapping={}
    for source in sorted({r['source'] for r in rows}):
        source_rows=[r for r in rows if r['source']==source]
        url=source_rows[0]['video_url']; ident=hashlib.sha256(url.encode()).hexdigest()[:16]
        video=output/f'{ident}.mp4'
        if not video.exists():
            temporary=video.with_suffix('.part')
            started=time.monotonic()
            with requests.get(url,stream=True,timeout=(30,30)) as response:
                response.raise_for_status()
                with temporary.open('wb') as stream:
                    for chunk in response.iter_content(128*1024):
                        if time.monotonic()-started>deadline: raise TimeoutError('Original video download deadline exceeded; partial file retained')
                        stream.write(chunk)
                expected=response.headers.get('Content-Length')
                if expected and temporary.stat().st_size!=int(expected): raise ValueError('Incomplete source video')
            temporary.rename(video)
        frames=sorted({f for r in source_rows for f in r['images']})
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=width,height,r_frame_rate','-of','json',str(video)]))['streams'][0]
        num,den=map(int,probe['r_frame_rate'].split('/'))
        if num/den!=20: raise ValueError('Source video is not 20 fps')
        select='+'.join(f'eq(n\\,{index})' for index in frames)
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-threads','2','-i',str(video),
            '-vf','select='+select,'-vsync','0','-frames:v',str(len(frames)),str(output/f'{ident}-%06d.png')],check=True)
        for i,frame in enumerate(frames,1):
            path=output/f'{ident}-{i:06d}.png'
            if not path.exists(): raise ValueError(f'Missing source frame {frame}')
            mapping[(source,frame)]=str(path.resolve())
        h=hashlib.sha256()
        with video.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
        (output/f'{ident}-provenance.json').write_text(json.dumps({'source':source,'url':url,
            'bytes':video.stat().st_size,'sha256':h.hexdigest(),'video_stream':probe,'frames':frames},indent=2))
        print(json.dumps({'downloaded':source,'frames':frames,'resolution':[probe['width'],probe['height']]}),flush=True)
    return mapping


def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=Path('/10623_GenAI/data/vpt-smoke'))
    p.add_argument('--original',action='store_true',help='Download original videos and extract exact full-resolution frames')
    p.add_argument('--download-deadline',type=int,default=300,help='Maximum seconds per original source download')
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).resolve().parents[1]/'effect_control/curation/examples'
    rows=[]
    for split in ['train','val']:
        for line in (source/f'{split}.jsonl').read_text().splitlines():
            row=json.loads(line); row['split']=split
            rows.append(row)
    original=original_frames(rows,a.output,a.download_deadline) if a.original else {}
    for row in rows:
            name,start=('oak-before.webm',4421) if row['task']=='collect_oak_logs' else ('dirt-before.webm',5760)
            paths=[]
            for index in row['images']:
                if a.original:
                    paths.append(original[(row['source'],index)])
                    continue
                path=a.output/f'{row["task"]}-{index}.png'
                subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(source/'media'/name),
                    '-vf',f'select=eq(n\\,{index-start})','-vsync','0','-frames:v','1',str(path)],check=True)
                if not path.exists(): raise RuntimeError(f'missing frame {index}')
                paths.append(str(path))
            row.update(image_paths=paths, media_origin_frame=0 if a.original else start,
                media_quality='original_640x360' if a.original else 'bundled_downsampled_webm_smoke_only',
                source_branch='codex/vpt-curation-samples@9f54164')
    (a.output/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(json.dumps({'samples':len(rows),'output':str(a.output)}))

if __name__=='__main__': main()
