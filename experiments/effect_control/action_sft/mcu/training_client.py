"""Policy prompts contain RGB and executed controls only; no evaluator state."""
import base64
import io
import json
import urllib.request
from pathlib import Path


def image_part(image):
    if isinstance(image, (str, Path)):
        return {'type':'image','path':str(Path(image).resolve())}
    from PIL import Image
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    buf = io.BytesIO(); image.save(buf, format='PNG')
    return {'type':'image','base64':base64.b64encode(buf.getvalue()).decode()}


def text_part(text):
    return {'type':'text','text':text}


class Client:
    def __init__(self, model, url='http://127.0.0.1:8765', upstream='/10623_GenAI/runtime/upstream'):
        self.model, self.url = model, url
        # Keep the upstream training-format prompt verbatim.
        if model == 'gamescaling':
            import sys
            sys.path.insert(0, str(Path(upstream)/'GameScaling'))
            from gamescaling.prompt import build_system_prompt
            self.system = build_system_prompt('Minecraft',
                rules='Complete the task in the Minecraft first-person view.',
                key_bindings={'W':'Move forward','A':'Strafe left','S':'Move backward','D':'Strafe right',
                    'LB':'Attack or mine','RB':'Use or place','Space':'Jump','Shift':'Sneak','Ctrl':'Sprint',
                    'one':'Select hotbar slot 1','two':'Select hotbar slot 2'})
        else:
            self.system = ''

    def call(self, messages, **kwargs):
        data = json.dumps({'messages':messages, **kwargs}).encode()
        req = urllib.request.Request(self.url, data, {'Content-Type':'application/json'})
        with urllib.request.urlopen(req, timeout=300) as response:
            result=json.load(response)
        expected='GameScaling-2B-S1' if self.model=='gamescaling' else 'JARVIS-VLA'
        if Path(result['model']).name!=expected:
            raise RuntimeError(f'Connected checkpoint {result["model"]} does not match {self.model}')
        return result

    def act(self, task, images, executed=(), guidance='', role='user', feedback=False,
            frame_steps=(), **kwargs):
        system = self.system
        guide = ('\nTask guidance (apply only when supported by the current view):\n'+guidance) if guidance else ''
        if role == 'system':
            system += guide
        elif role != 'user':
            raise ValueError('guidance role must be system or user')
        messages = [{'role':'system','content':[text_part(system)]}] if system else []
        text = task + (guide if role == 'user' else '')
        if executed:
            text += '\nPreviously executed controls (oldest first): '+json.dumps(list(executed))
        if feedback:
            text += '\nBefore the native action, briefly describe the observed effect of the previous controls in <think>...</think>. If evidence is insufficient say uncertain.'
        content = [text_part(text + ('\nobservation: ' if self.model=='jarvis' else '\ncurrent game screen'))]
        for i, im in enumerate(images):
            if frame_steps:
                content.append(text_part(f'Observation tick {frame_steps[i]}:'))
            content.append(image_part(im))
        messages.append({'role':'user','content':content})
        result=self.call(messages, thinking=feedback, **kwargs)
        if result.get('prefill'):
            result['generated_text']=result['text']
            result['text']=result['prefill']+result['text']
        return result
