"""Classificatore di stato (ok / rotta_tagliata / vuota) sui crop. CNN piccola addestrata da zero.
Ogni crop e' normalizzato dividendo per il colore dello sfondo della propria foto (bilanciamento sul fondo verde)."""
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
LABELS=['ok','rotta_tagliata','vuota']; IN=64

def normalize(crop_bgr, bg_bgr):
    x=crop_bgr.astype(np.float32)/np.maximum(np.asarray(bg_bgr,np.float32),1.0)[None,None,:]*0.5
    return np.clip(x,0,2.0)

class Net(nn.Module):
    def __init__(s,n=3):
        super().__init__()
        def blk(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True),nn.Conv2d(o,o,3,padding=1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True),nn.MaxPool2d(2))
        s.f=nn.Sequential(blk(3,16),blk(16,32),blk(32,64),blk(64,128))
        s.h=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,n))
    def forward(s,x): return s.h(F.adaptive_avg_pool2d(s.f(x),1).flatten(1))

def augment(x, rng):
    S=x.shape[0]; ang=rng.uniform(0,360); sc=rng.uniform(0.88,1.12)
    M=cv2.getRotationMatrix2D((S/2,S/2),ang,sc); M[:,2]+=rng.uniform(-5,5,2)
    x=cv2.warpAffine(x,M,(S,S),borderMode=cv2.BORDER_REFLECT)
    if rng.random()<.5: x=x[:,::-1]
    x=x*rng.uniform(0.85,1.15,3)[None,None,:]*rng.uniform(0.8,1.2)        # white balance / esposizione residue
    x=np.clip(x,0,2)**rng.uniform(0.85,1.15)
    if rng.random()<.2: x=cv2.GaussianBlur(x,(3,3),0)
    return np.ascontiguousarray(x)

def to_tensor(batch):
    b=np.stack([cv2.resize(x,(IN,IN),interpolation=cv2.INTER_AREA) for x in batch])
    return torch.from_numpy(b).permute(0,3,1,2).float()

def train(Xn, y, epochs=22, seed=0, log=None):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    net=Net(); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-3)
    n=len(y); steps=epochs*((n+63)//64); sched=torch.optim.lr_scheduler.OneCycleLR(opt,3e-3,total_steps=steps)
    cnt=np.bincount(y,minlength=3).astype(np.float32); w=torch.tensor((cnt.sum()/np.maximum(cnt,1))/3)
    for ep in range(epochs):
        net.train(); perm=rng.permutation(n); tot=0
        for i in range(0,n,64):
            idx=perm[i:i+64]; xb=to_tensor([augment(Xn[j],rng) for j in idx]); yb=torch.from_numpy(y[idx]).long()
            loss=F.cross_entropy(net(xb),yb,weight=w,label_smoothing=0.05); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot+=loss.item()*len(idx)
        if log: log(f'  ep{ep} loss {tot/n:.3f}')
    return net

@torch.no_grad()
def predict(net, Xn, tta=True):
    net.eval(); out=[]
    for i in range(0,len(Xn),128):
        b=Xn[i:i+128]; views=[b]
        if tta: views+= [[np.ascontiguousarray(np.rot90(x,k)) for x in b] for k in (1,2,3)]+[[np.ascontiguousarray(x[:,::-1]) for x in b]]
        p=sum(F.softmax(net(to_tensor(v)),1) for v in views)/len(views); out.append(p.numpy())
    return np.concatenate(out)
