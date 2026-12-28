"""Evidence-first, local study assistant. No external services or telemetry."""
import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from http.server import BaseHTTPRequestHandler, HTTPServer
import json, re, argparse
from lab import ROOT, chat, get_model, run, LABELS

cards=json.loads((ROOT/'resources/notes.json').read_text())
def lookup(q,section=''):
    def match(row):
        terms=row[2].lower().split()
        return sum(min(len(t),4) for t in terms if t in q.lower()) + .35*(row[0]==section)
    ranked=sorted(((match(c),c) for c in cards),key=lambda x:-x[0])
    return [c for score,c in ranked if score>=1][:2]
class Assistant:
    def __init__(self):
        self.router=get_model('lora') if (ROOT/'adapters/adapters.safetensors').exists() else None
        self.reader=get_model('qwen')
    def ask(self,q):
        label=run(*self.router,chat(q))['output'] if self.router else ''
        if label not in LABELS: label=''
        matches=lookup(q,label)
        reply='目前没有命中笔记。请试试 LoRA、上下文、检索或测试集。'
        mode='miss'
        if matches:
            messages=[dict(role='system',content='从资料逐字摘录最能回答问题的一个完整句子。不要改写。'),dict(role='user',content='资料：'+matches[0][3]+'\n问题：'+q)]
            reply=run(*self.reader,messages,140)['output']
            sentences=[s.strip()+'。' for s in matches[0][3].split('。') if s.strip()]
            if reply in sentences:
                mode='excerpt'
            else:
                mode='card'
                reply=matches[0][3]
        return {'mode':mode,'route':label,'answer':reply,'evidence':matches}
class UI(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send(self,data,mime,code=200):
        self.send_response(code)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path!='/':return self.send_error(404)
        self.send((ROOT/'projects/reader.html').read_bytes(),'text/html')
    def do_POST(self):
        host=f'127.0.0.1:{self.server.server_port}'
        if self.headers.get('Host')!=host or self.headers.get('Origin','http://'+host)!='http://'+host:return self.send_error(403)
        if self.path!='/ask' or self.headers.get_content_type()!='application/json': return self.send_error(400)
        try:
            length=int(self.headers['Content-Length'])
            if not 0<length<=4096: raise ValueError
            q=json.loads(self.rfile.read(length))['q'].strip()
            if not 0<len(q)<=200: raise ValueError
        except (TypeError,ValueError,KeyError,AttributeError,AssertionError):return self.send_error(400)
        self.send(json.dumps(app.ask(q),ensure_ascii=False).encode(),'application/json')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--ask')
    p.add_argument('--port',type=int,default=8721)
    args=p.parse_args()
    app=Assistant()
    if args.ask: print(json.dumps(app.ask(args.ask),ensure_ascii=False,indent=2))
    else:
        with HTTPServer(('127.0.0.1',args.port),UI) as server:
            print(f'http://127.0.0.1:{args.port}/',flush=True)
            server.serve_forever()
