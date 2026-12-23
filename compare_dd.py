"""Backbone-only MapDiff ablation. Train once, evaluate paired frozen priors."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch.utils.data import DataLoader
from model.egnn_pytorch.egnn_net import EGNN_NET
from model.prior_diff import Prior_Diff


def angles(a,b,c,d):
    axis = F.normalize(c-b)
    first = F.normalize(torch.linalg.cross(b-a,axis))
    second = F.normalize(torch.linalg.cross(axis,d-c))
    return torch.stack([(torch.linalg.cross(first,second)*axis).sum(-1),
                        (first*second).sum(-1)], -1)


class Chains:
    def __init__(self, root, split):
        path = root/split
        self.names = [json.loads(l)['name'] for l in (path/'chains.jsonl').read_text().splitlines()]
        for k in ('coords','valid','tokens','offsets'):
            setattr(self,k,np.load(path/(k+'.npy'),mmap_mode='r'))

    def __len__(self):
        return len(self.names)

    def __getitem__(self,i):
        a,b = self.offsets[i:i+2]
        ok = self.valid[a:b]
        ix = torch.from_numpy(np.flatnonzero(ok))
        x = torch.from_numpy(self.coords[a:b][ok])
        y = torch.from_numpy(self.tokens[a:b][ok]).long()
        n,ca,c,o = x.unbind(1)
        length = len(y)
        assert length>1
        # Keep gaps in sequence distances and suppress torsions across breaks.
        bond = (ix.diff()==1) & ((c[:-1]-n[1:]).norm(dim=-1)<2.)
        extra = torch.zeros(length,11)
        extra[1:,2:4] = angles(c[:-1],n[1:],ca[1:],c[1:])*bond[:,None]
        extra[:-1,4:6] = angles(n[:-1],ca[:-1],c[:-1],n[1:])*bond[:,None]
        dist = torch.cdist(ca,ca).fill_diagonal_(torch.inf)
        r,j = dist.topk(min(10,length-1),largest=False)
        diff = ca[:,None]-ca[j]
        weights = (-r[:,None].square()/torch.tensor([1.,2.,5.,10.,30.])[None,:,None]).softmax(-1)
        extra[:,6:] = (weights@diff).norm(dim=-1)/(weights@r[...,None]).squeeze(-1).clamp_min(1e-6)
        src = torch.arange(length)[:,None].expand_as(j).flatten()
        dst = j.flatten()
        r = r.flatten()[:,None]
        u = F.normalize(n-ca)
        z = F.normalize(torch.linalg.cross(u,c-ca))
        basis = torch.stack((z,u,torch.linalg.cross(z,u)),1)
        vectors = torch.cat([diff.reshape(-1,1,3),basis[src]],1)
        local = (vectors@basis[dst].mT).flatten(1)
        edge = torch.cat([F.one_hot((ix[src]-ix[dst]).abs().clamp_max(64),65),
                          (-(r/4).square()/1.5**torch.arange(15)).exp(),r<=8,local],1)
        return Data(x=F.one_hot(y,20).float(),pos=ca,extra_x=extra,
                    edge_index=torch.stack((src,dst)),edge_attr=edge,ss=torch.zeros(length,8),
                    xyz=x,seqpos=ix,name=self.names[i])


def make_model():
    net=EGNN_NET(31,128,93,dropout=.1,n_layers=6,embedding=True,
                 embedding_dim=128,norm_feat=True,embed_ss=-3)
    return Prior_Diff(net,marginal_dist_path='data/source/train_marginal_x.pt')


def train(args):
    torch.manual_seed(args.seed)
    ds=Chains(args.data,'train')
    epoch_steps=(len(ds)+args.batch-1)//args.batch
    model=make_model().to(args.device).train()
    opt=torch.optim.Adam(model.parameters(),lr=.0005,betas=(.95,.999))
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.0005,epochs=args.epochs,steps_per_epoch=epoch_steps)
    step=0
    elapsed=0.
    args.out.mkdir(parents=True,exist_ok=args.resume)
    config=args.out/'config.json'
    history=args.out/'train.csv'
    checkpoint=args.out/'m0.pt'
    if args.resume:
        saved=json.loads(config.read_text())
        for key in ('batch','epochs','seed'):
            if saved[key]!=getattr(args,key):
                raise ValueError(f"Changed {key} on resume")
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['scheduler'])
        step,elapsed=state['step'],state['elapsed']
        torch.set_rng_state(state['rng'])
        if args.device.startswith('cuda') and state['cuda_rng'] is not None:
            torch.cuda.set_rng_state(state['cuda_rng'],args.device)
        lines=history.read_bytes().splitlines(keepends=True)
        if len(lines)<step+1:
            raise RuntimeError('Incomplete history')
        if len(lines)>step+1:
            tmp=history.with_suffix('.tmp')
            tmp.write_bytes(b''.join(lines[:step+1]))
            tmp.replace(history)
        del state
    else:
        config.write_text(json.dumps(vars(args),default=str,indent=2))
    start=time.monotonic()-elapsed
    with history.open('a' if args.resume else 'w', newline='') as f:
        log=csv.writer(f)
        if not args.resume:
            log.writerow(['step','epoch','loss','lr','seconds'])
        for epoch in range(step//epoch_steps,args.epochs):
            # Separate RNG so skipping consumed batches does not alter diffusion noise.
            gen=torch.Generator().manual_seed(args.seed+epoch)
            order=torch.randperm(len(ds),generator=gen).tolist()
            loader=DataLoader(ds,batch_size=args.batch,num_workers=args.workers,
                              generator=gen,sampler=order[(step%epoch_steps)*args.batch:],
                              collate_fn=Batch.from_data_list)
            for batch in loader:
                opt.zero_grad(set_to_none=True)
                loss=model(batch.to(args.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                schedule.step()
                step+=1
                log.writerow([step,epoch+1,loss.item(),schedule.get_last_lr()[0],time.monotonic()-start])
                if step==1 or step%10==0:
                    print(step,loss.item(),time.monotonic()-start,flush=True)
                    f.flush()
                if step==10 or step%250==0 or step%epoch_steps==0 or step==args.steps:
                    f.flush()
                    tmp=args.out/'pending.pt'
                    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),
                                    scheduler=schedule.state_dict(),step=step,epoch=epoch+1,
                                    elapsed=time.monotonic()-start,rng=torch.get_rng_state(),
                                    cuda_rng=torch.cuda.get_rng_state(args.device)
                                    if args.device.startswith('cuda') else None),tmp)
                    tmp.replace(checkpoint)
                if step==args.steps:
                    return


def load_potts(device):
    from potts_mpnn_utils import PottsMPNN
    d=torch.load('.local/potts/pottsmpnn_cath42.pt',map_location='cpu',weights_only=True)
    net=PottsMPNN(21,128,128,128,400,k_neighbors=d['num_edges'],augment_eps=0.)
    net.load_state_dict(d['model_state_dict'])
    return net.requires_grad_(False).to(device).eval()


def guidance(potts,g,beta):
    from etab_utils import functionalize_etab,AA_to_int
    x=g.xyz[None]
    idx=g.seqpos[None]
    ones=torch.ones_like(idx,dtype=torch.float32)
    _,e,j=potts(x,idx*0,ones,ones,idx,idx*0+1,ones)
    ids=torch.arange(len(g.x),device=x.device)
    assert torch.equal(j[0,:,0],ids)
    order=torch.tensor([AA_to_int[a] for a in 'ARNDCQEGHILKMFPSTWYV'],device=x.device)
    tab=functionalize_etab(e,j)[0][:,:,order,:][:,:,:,order]
    h=tab[:,0].diagonal(dim1=-2,dim2=-1)
    row=ids[:,None].expand_as(j[0])[:,1:].flatten()
    col=j[0,:,1:].flatten()
    w=tab[:,1:].flatten(0,1)
    def refine(logits,last):
        p=logits.softmax(-1)
        cost=h.index_add(0,row,torch.bmm(w,p[col,:,None]).squeeze(-1))
        cost.index_add_(0,col,torch.bmm(w.mT,p[row,:,None]).squeeze(-1))
        return logits-beta*cost
    return refine


@torch.no_grad()
def evaluate(args):
    ck=torch.load(args.out/'m0.pt',map_location='cpu',weights_only=True)
    model=make_model()
    model.load_state_dict(ck['model'])
    model.to(args.device).eval()
    potts=load_potts(args.device)
    ds=Chains(args.data,'validation')
    indices=torch.randperm(len(ds),generator=torch.Generator().manual_seed(args.seed))
    scores=[]
    with (args.out/f"validation_{ck['step']}_{args.limit}_{args.draws}.csv").open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['chain','length','seed','m0','m1','delta'])
        for i in indices[:args.limit or len(ds)].tolist():
            g=Batch.from_data_list([ds[i]]).to(args.device)
            y=g.x.argmax(1)
            fn=guidance(potts,g,.5)
            for k in range(args.draws):
                seed=args.seed+10000*i+k
                rec=[]
                for mode in (None,fn):
                    torch.manual_seed(seed)
                    model.refine=mode
                    logits,x=model.mc_ddim_sample(g,step=100)
                    assert torch.isfinite(logits).all()
                    rec.append((x.argmax(1)==y).float().mean().item())
                writer.writerow([ds.names[i],len(y),seed,*rec,rec[1]-rec[0]])
                scores.append(rec)
            f.flush()
            model.refine=None
            print(ds.names[i],np.mean(scores,axis=0),flush=True)


def options():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/cath42/processed'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--steps',type=int,default=0)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--eval',action='store_true')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--draws',type=int,default=3)
    return p.parse_args()


if __name__=='__main__':
    args=options()
    torch.set_num_threads(4)
    if args.eval:
        evaluate(args)
    else:
        train(args)
