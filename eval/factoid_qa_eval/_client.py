"""Answer-blind model requests to a local or explicitly configured serving endpoint."""
import json
import os
from pathlib import Path
import urllib.request
from _data import digest,read,save


class Client:
    def __init__(self,url,model,revision,cache,max_tokens=1536):
        if not url or not model or not revision:raise ValueError('Endpoint, model and model revision are required')
        self.url=url.rstrip('/');self.model=model;self.revision=revision;self.cache=Path(cache);self.max_tokens=max_tokens

    def infer(self,system,instruction,payload):
        forbidden={'answer','answers','alias','aliases','target','reference_answer','required_alias_groups'}
        def check(value):
            if isinstance(value,dict):
                if set(value)&forbidden:raise ValueError('Reference labels may not enter model requests')
                for v in value.values():check(v)
            elif isinstance(value,list):
                for v in value:check(v)
        check(payload)
        request=dict(model=self.model,messages=[dict(role='system',content=system),
                     dict(role='user',content=instruction+'\n'+json.dumps(payload,ensure_ascii=False))],
                     temperature=0,seed=42,max_tokens=self.max_tokens,chat_template_kwargs={'enable_thinking':False})
        key=digest(dict(request=request,revision=self.revision));file=self.cache/(key+'.json')
        if file.exists():
            old=read(file)
            if old['request']!=request or old['revision']!=self.revision:raise ValueError('Request cache mismatch')
            return old['result']
        headers={'Content-Type':'application/json'}
        if os.environ.get('FCP_MODEL_API_KEY'):headers['Authorization']='Bearer '+os.environ['FCP_MODEL_API_KEY']
        req=urllib.request.Request(self.url+'/chat/completions',data=json.dumps(request).encode(),headers=headers)
        with urllib.request.urlopen(req,timeout=600) as response:raw=json.load(response)
        choice=raw['choices'][0]
        if choice['finish_reason']!='stop':raise ValueError('Model output did not finish normally')
        text=choice['message']['content'].split('</think>')[-1];start=text.find('{')
        if start<0:raise ValueError('Missing model JSON')
        result=json.JSONDecoder().raw_decode(text[start:])[0]
        save(file,dict(request=request,revision=self.revision,result=result,usage=raw.get('usage'),model_reported=raw.get('model')))
        return result
