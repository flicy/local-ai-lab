"""Local AI Lab — synthetic routing task and deterministic MLX inference."""
from pathlib import Path
import json, time, statistics
ROOT=Path(__file__).resolve().parent
LABELS=['部署','检索','微调','评测']
RULE='给技术笔记选择最相关的栏目。部署包括模型加载、端侧推理、内存和量化；检索包括切片、向量和知识库查找；微调包括训练样本、梯度与适配器；评测包括测试集、质量和对照实验。只能回答一个词：部署、检索、微调或评测。'
def chat(q):
    return [{'role':'system','content':RULE},{'role':'user','content':q}]
def run(model,tokenizer,messages,cap=10):
    import mlx.core as mx
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler
    p=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    toks=tokenizer.encode(p,add_special_tokens=False)
    t=time.perf_counter()
    text=''
    for x in stream_generate(model,tokenizer,prompt=toks,max_tokens=cap,sampler=make_sampler(temp=0)):
        text+=x.text
    return dict(output=text.strip(),ms=round((time.perf_counter()-t)*1000,2),tokens=x.generation_tokens,tps=round(x.generation_tps,2),peak_gb=round(mx.get_peak_memory()/1e9,3))
def get_model(which):
    from mlx_lm import load
    tuned=which=='lora'
    return load(str(ROOT/'models'/('qwen' if tuned else which)),adapter_path=str(ROOT/'adapters') if tuned else None)
def benchmark(which):
    import mlx.core as mx
    start=time.perf_counter()
    model,tok=get_model(which)
    mx.synchronize()
    load_s=round(time.perf_counter()-start,3)
    run(model,tok,chat('调试本地模型'))
    probe=run(model,tok,[{'role':'user','content':'请用中文简要解释为什么大语言模型的训练集与测试集必须分开，并举一个例子。'}],64)
    rows=[]
    for line in (ROOT/'datasets/test.jsonl').read_text().splitlines():
        msgs=json.loads(line)['messages']
        label=msgs.pop()['content']
        r=run(model,tok,msgs)
        rows.append(dict(query=msgs[-1]['content'],label=label,correct=r['output']==label,**r))
    stats=dict(model=which,load_s=load_s,n=len(rows),hits=sum(x['correct'] for x in rows),median_ms=round(statistics.median(x['ms'] for x in rows),2),peak_gb=rows[-1]['peak_gb'],probe=probe)
    print(stats,flush=True)
    (ROOT/f'results/{which}.json').write_text(json.dumps({**stats,'cases':rows},ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    import sys
    assert sys.argv[1] in ('qwen','minicpm','lora')
    benchmark(sys.argv[1])
