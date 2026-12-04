"""One GPU, one frozen checkpoint, local JSON HTTP inference service.

The simulator uses its existing Python 3.10 environment. This service uses a
separate modern Transformers environment to avoid breaking MineStudio pins.
"""
import argparse
import json
import os
from pathlib import Path
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import queue
import threading


class InferenceQueue:
    """One model owner; queued actor calls precede background rubric calls.

    Generation already in flight is not preempted. Small background token caps
    bound that blocking segment; no concurrent CUDA replicas or batching claim.
    """
    def __init__(self, backend):
        self.backend = backend
        self.pending = queue.PriorityQueue()
        self.sequence = itertools.count()
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, request):
        priority = request.get('priority', 0)
        if type(priority) is not int or not 0 <= priority <= 20:
            raise ValueError('priority must be an integer from 0 to 20')
        completed, result = threading.Event(), {}
        self.pending.put((priority, next(self.sequence), time.monotonic(), request, completed, result))
        completed.wait()
        if 'error' in result:
            raise result['error']
        return result['value']

    def _run(self):
        while True:
            priority, _, submitted, request, completed, result = self.pending.get()
            started = time.monotonic()
            try:
                value = self.backend.generate(request)
                value.update(priority=priority, queue_seconds=started-submitted,
                             service_seconds=time.monotonic()-started)
                result['value'] = value
            except Exception as exc:
                result['error'] = exc
            finally:
                completed.set()
                self.pending.task_done()


def choice_constraint(tokenizer, choices, prompt_length):
    """Constrain only explicitly requested categorical diagnostic interfaces."""
    if not isinstance(choices,list) or not 1<=len(choices)<=32 or any(
            not isinstance(c,str) or not c or len(c)>100 for c in choices):
        raise ValueError('Expected 1..32 short, nonempty categorical choices')
    sequences=[tokenizer.encode(c,add_special_tokens=False) for c in choices]
    if any(not ids for ids in sequences): raise ValueError('Empty encoded choice')
    eos=tokenizer.eos_token_id
    if not isinstance(eos,int): raise ValueError('Categorical decoding requires an EOS token')
    def allowed(batch_id,input_ids):
        prefix=input_ids[prompt_length:].tolist()
        tokens=set()
        for ids in sequences:
            if ids[:len(prefix)]==prefix:
                tokens.add(eos if len(prefix)==len(ids) else ids[len(prefix)])
        if not tokens: raise ValueError('Generated prefix is outside the choice trie')
        return sorted(tokens)
    return allowed,max(map(len,sequences))+1


class Backend:
    def __init__(self, model_path, max_pixels=262144):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        self.torch = torch
        torch.set_num_threads(4)
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map='cuda:0',
            attn_implementation='sdpa', local_files_only=True).eval()
        self.model.requires_grad_(False)
        self.path = str(Path(model_path).resolve())
        self.max_pixels = max_pixels
        manifest=Path(model_path)/'download-manifest.json'
        self.revision=json.loads(manifest.read_text()).get('revision') if manifest.exists() else None

    def generate(self, request):
        from PIL import Image
        import base64
        import io
        torch = self.torch
        messages, images = [], []
        for message in request['messages']:
            content = []
            for part in message['content']:
                if part['type'] == 'image':
                    im = (Image.open(io.BytesIO(base64.b64decode(part['base64'])))
                          if 'base64' in part else Image.open(part['path'])).convert('RGB')
                    # Fixed cap per image; preserve aspect ratio and full framing.
                    scale = min(1, (self.max_pixels/(im.width*im.height))**.5)
                    if scale < 1:
                        im = im.resize((int(im.width*scale),int(im.height*scale)))
                    images.append(im)
                    content.append({'type':'image'})
                else:
                    content.append({'type':'text', 'text':part['text']})
            messages.append({'role':message['role'], 'content':content})
        prompt = self.processor.apply_chat_template(messages, tokenize=False,
            add_generation_prompt=True, enable_thinking=request.get('thinking', False))
        if request.get('prefill'):
            prompt += request['prefill']
        kwargs = dict(text=[prompt], return_tensors='pt', padding=True)
        if images:
            kwargs['images'] = images
        inputs = self.processor(**kwargs).to('cuda:0')
        if request.get('seed') is not None:
            torch.manual_seed(request['seed'])
        temperature = request.get('temperature', 0.0)
        generation = dict(max_new_tokens=request.get('max_new_tokens', 160),
                          do_sample=temperature > 0, use_cache=True)
        if temperature > 0:
            generation.update(temperature=temperature, top_p=request.get('top_p', .95))
            if 'top_k' in request:
                generation['top_k'] = request['top_k']
        if request.get('stop_strings'):
            generation['stop_strings'] = request['stop_strings']
            generation['tokenizer'] = self.processor.tokenizer
            stops = [self.processor.tokenizer.eos_token_id]
            for stop in request['stop_strings']:
                ids = self.processor.tokenizer.encode(stop, add_special_tokens=False)
                if len(ids) == 1:
                    stops.extend(ids)
            generation['eos_token_id'] = stops
        if request.get('choices') is not None:
            constraint,limit=choice_constraint(self.processor.tokenizer,request['choices'],inputs.input_ids.shape[1])
            generation['prefix_allowed_tokens_fn']=constraint
            generation['max_new_tokens']=min(generation['max_new_tokens'],limit)
        torch.cuda.synchronize()
        start = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(**inputs, **generation)
        torch.cuda.synchronize()
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        text = self.processor.tokenizer.decode(ids, skip_special_tokens=False)
        return {'text': text, 'token_ids':ids, 'input_tokens':inputs.input_ids.shape[1],
                'output_tokens':len(ids), 'seconds':time.monotonic()-start,
                'gpu_peak_bytes':torch.cuda.max_memory_allocated(), 'model':self.path,
                'revision':self.revision,'gpu':torch.cuda.get_device_name(0),
                'max_pixels':self.max_pixels,'dtype':'bfloat16','frozen_weights':True,
                'temperature':temperature,'top_p':generation.get('top_p'),
                'top_k':generation.get('top_k'),'stop_strings':request.get('stop_strings'),
                'choices':request.get('choices'),'generation_limit':generation['max_new_tokens'],
                'prompt':prompt, 'prefill':request.get('prefill','')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', required=True)
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--max-pixels', type=int, default=262144)
    args = p.parse_args()
    backend = Backend(args.model_path, args.max_pixels)
    scheduler = InferenceQueue(backend)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = json.dumps({'model':backend.path, 'ready':True}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(data)
        def do_POST(self):
            try:
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                result = scheduler.submit(request)
                code = 200
            except Exception as exc:
                import traceback
                traceback.print_exc()
                result, code = {'error':repr(exc)}, 500
            data = json.dumps(result).encode()
            self.send_response(code); self.send_header('Content-Type','application/json')
            self.end_headers(); self.wfile.write(data)
    print(json.dumps({'ready':True,'model':backend.path,'port':args.port}), flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
