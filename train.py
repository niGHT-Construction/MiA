"""Optional CPU-friendly Transformer smoke training. Requires PyTorch."""
from pathlib import Path
import argparse
import hashlib
import json
import math
from dataclasses import asdict
from .config import ModelConfig
from .tokenizer import PAD, ByteBPE

def read_windows(path):
    with Path(path).open(encoding="utf-8") as f:
        rows=[json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError("empty split")
    return rows

def train(data, output, steps=100, batch_size=4, seed=42, lr=0.001, device="cpu"):
    import torch
    import torch.nn.functional as F
    from .model import MiACore
    if steps<1 or batch_size<1 or not math.isfinite(lr) or lr<=0:
        raise ValueError("invalid training settings")
    data,output=Path(data),Path(output)
    if output.exists():
        raise FileExistsError("output already exists")
    manifest=json.loads((data/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format")!="mia-dataset-v1":
        raise ValueError("unsupported dataset format")
    raw=(data/"tokenizer.json").read_text(encoding="utf-8")
    tokenizer=ByteBPE.loads(raw)
    if tokenizer.vocab_size!=manifest["vocab_size"] or hashlib.sha256(raw.encode()).hexdigest()!=manifest["tokenizer_sha256"]:
        raise ValueError("tokenizer does not match manifest")
    cfg=ModelConfig(vocab_size=tokenizer.vocab_size,context_length=manifest["context_length"])
    torch.manual_seed(seed)
    generator=torch.Generator().manual_seed(seed)
    model=MiACore(cfg).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr)
    tr=read_windows(data/"train.jsonl")
    val=read_windows(data/"validation.jsonl")
    def batch(rows):
        x=torch.tensor([r["input_ids"] for r in rows],dtype=torch.long,device=device)
        y=torch.tensor([r["target_ids"] for r in rows],dtype=torch.long,device=device)
        return x,y
    def loss_sum(rows):
        x,y=batch(rows)
        logits=model(x,torch.zeros_like(x))
        loss=F.cross_entropy(logits.reshape(-1,cfg.vocab_size),y.reshape(-1),ignore_index=PAD,reduction="sum")
        return loss,int((y!=PAD).sum().item())
    def validation():
        model.eval()
        total,n=0.0,0
        with torch.no_grad():
            for i in range(0,len(val),batch_size):
                loss,count=loss_sum(val[i:i+batch_size]);total+=loss.item();n+=count
        model.train()
        return total/n
    initial=validation()
    if not math.isfinite(initial):raise RuntimeError("nonfinite initial validation loss")
    output.mkdir(parents=True)
    history=[]
    for step in range(1,steps+1):
        indices=torch.randint(len(tr),(batch_size,),generator=generator).tolist()
        optimizer.zero_grad()
        total,count=loss_sum([tr[i] for i in indices])
        loss=total/count
        if not torch.isfinite(loss):raise RuntimeError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        if step==1 or step%10==0 or step==steps:
            v=validation()
            if not math.isfinite(v):raise RuntimeError("nonfinite validation loss")
            entry={"step":step,"train_loss":loss.item(),"validation_loss":v}
            history.append(entry);print(json.dumps(entry),flush=True)
    torch.save({"model_state_dict":model.state_dict(),"config":asdict(cfg)},output/"model.pt")
    (output/"tokenizer.json").write_text(raw,encoding="utf-8")
    report={"format":"mia-smoke-training-v1","torch_version":torch.__version__,"device":device,
            "seed":seed,"steps":steps,"batch_size":batch_size,"learning_rate":lr,
            "parameters":sum(p.numel() for p in model.parameters()),
            "config":asdict(cfg),"initial_validation_loss":initial,"history":history,
            "dataset_manifest":manifest,
            "warning":"Tiny smoke experiment only; not an instruction-tuned or multimodal model. Test split intentionally untouched."}
    (output/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True);p.add_argument("--out",required=True)
    p.add_argument("--steps",type=int,default=100);p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--lr",type=float,default=.001);p.add_argument("--device",default="cpu")
    a=p.parse_args()
    try:train(a.data,a.out,a.steps,a.batch_size,a.seed,a.lr,a.device)
    except ModuleNotFoundError as e:
        if e.name=="torch":p.exit(2,"PyTorch is required; install from https://pytorch.org/get-started/locally/\n")
        raise

if __name__=="__main__":main()
