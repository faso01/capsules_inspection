"""Detector 'CenterNet-lite' addestrato da zero: heatmap dei centri + dimensioni box, una sola classe (capsula).
Input: foto ridotta a 168x224 (larghezza x altezza), normalizzata sul colore dello sfondo."""
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
W_IN,H_IN,STRIDE=168,224,4

def estimate_bg(img_small):
    """Colore di sfondo senza conoscere le box: mediana dei pixel 'verde scuro saturo' (moda del fondo)."""
    hsv=cv2.cvtColor(img_small,cv2.COLOR_BGR2HSV)
    m=(hsv[...,0]>55)&(hsv[...,0]<95)&(hsv[...,1]>110)
    if m.sum()<500: m[:]=True
    px=img_small[m].astype(np.float32); v=px.sum(1)
    lo,hi=np.percentile(v,[10,60]); sel=(v>=lo)&(v<=hi)                      # esclude riflessi e ombre forti
    return np.median(px[sel],axis=0)

def normalize(img_small, bg): return np.clip(img_small.astype(np.float32)/np.maximum(bg,1)[None,None,:]*0.5,0,2)

def cbr(i,o,s=1): return nn.Sequential(nn.Conv2d(i,o,3,s,1,bias=False),nn.BatchNorm2d(o),nn.ReLU(True))
class DetNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.e1=nn.Sequential(cbr(3,16,2),cbr(16,16))          # /2
        s.e2=nn.Sequential(cbr(16,32,2),cbr(32,32))         # /4
        s.e3=nn.Sequential(cbr(32,64,2),cbr(64,64))         # /8
        s.e4=nn.Sequential(cbr(64,96,2),cbr(96,96),cbr(96,96))   # /16  (campo recettivo ampio: capsula ~32px)
        s.e5=nn.Sequential(cbr(96,128,2),cbr(128,128))      # /32
        s.u4=cbr(128+96,96); s.u3=cbr(96+64,64); s.u2=cbr(64+32,32)
        s.hm=nn.Sequential(cbr(32,32),nn.Conv2d(32,1,1)); s.wh=nn.Sequential(cbr(32,32),nn.Conv2d(32,2,1))
        s.hm[-1].bias.data.fill_(-2.19)
    def forward(s,x):
        e1=s.e1(x); e2=s.e2(e1); e3=s.e3(e2); e4=s.e4(e3); e5=s.e5(e4)
        up=lambda a,b: F.interpolate(a,size=b.shape[2:],mode='bilinear',align_corners=False)
        d4=s.u4(torch.cat([up(e5,e4),e4],1)); d3=s.u3(torch.cat([up(d4,e3),e3],1)); d2=s.u2(torch.cat([up(d3,e2),e2],1))
        return s.hm(d2), s.wh(d2)

def make_target(boxes, Ho, Wo):
    """boxes: array Nx4 normalizzate (cx,cy,w,h)."""
    hm=np.zeros((Ho,Wo),np.float32); wh=np.zeros((2,Ho,Wo),np.float32); reg=np.zeros((Ho,Wo),np.float32)
    yy,xx=np.mgrid[:Ho,:Wo]
    for cx,cy,w,h in boxes:
        # il picco (valore esattamente 1) va su una cella intera: e' la cella 'positiva' della focal loss
        ix,iy=int(np.clip(cx*Wo,0,Wo-1)),int(np.clip(cy*Ho,0,Ho-1)); sig=max(1.0,0.12*min(w*Wo,h*Ho))
        hm=np.maximum(hm,np.exp(-((xx-ix)**2+(yy-iy)**2)/(2*sig**2)))
        wh[:,iy,ix]=(w,h); reg[iy,ix]=1
    return hm,wh,reg

def augment(img, boxes, rng):
    H,W=img.shape[:2]; b=boxes.copy()
    if rng.random()<.5: img=img[:,::-1]; b[:,0]=1-b[:,0]
    if rng.random()<.5: img=img[::-1]; b[:,1]=1-b[:,1]
    sc=rng.uniform(0.8,1.25); tx,ty=rng.uniform(-0.08,0.08,2)
    M=np.float32([[sc,0,(1-sc)*W/2+tx*W],[0,sc,(1-sc)*H/2+ty*H]])
    img=cv2.warpAffine(np.ascontiguousarray(img),M,(W,H),borderMode=cv2.BORDER_REFLECT)
    if len(b):
        b[:,0]=b[:,0]*sc+(1-sc)/2+tx; b[:,1]=b[:,1]*sc+(1-sc)/2+ty; b[:,2:]*=sc
        keep=(b[:,0]>0.01)&(b[:,0]<0.99)&(b[:,1]>0.01)&(b[:,1]<0.99); b=b[keep]
    img=img*rng.uniform(0.85,1.15,3)[None,None,:]*rng.uniform(0.8,1.2)
    img=np.clip(img,0,2)**rng.uniform(0.85,1.15)
    return np.ascontiguousarray(img,dtype=np.float32), b

def focal(pred, gt):
    p=torch.sigmoid(pred).clamp(1e-4,1-1e-4); pos=gt.eq(1).float(); neg=1-pos
    pl=-torch.log(p)*(1-p)**2*pos; nl=-torch.log(1-p)*p**2*(1-gt)**4*neg
    return (pl.sum()+nl.sum())/pos.sum().clamp(min=1)

def train(imgs, boxes, epochs=70, seed=0, log=None, bs=8):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    net=DetNet(); opt=torch.optim.AdamW(net.parameters(),2e-3,weight_decay=1e-4)
    n=len(imgs); steps=epochs*((n+bs-1)//bs); sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps,pct_start=0.15)
    Ho,Wo=H_IN//STRIDE,W_IN//STRIDE
    for ep in range(epochs):
        net.train(); perm=rng.permutation(n); tot=0
        for i in range(0,n,bs):
            xs,hs,whs,rs=[],[],[],[]
            for j in perm[i:i+bs]:
                im,b=augment(imgs[j],boxes[j],rng); hm,wh,rg=make_target(b,Ho,Wo)
                xs.append(im); hs.append(hm); whs.append(wh); rs.append(rg)
            x=torch.from_numpy(np.stack(xs)).permute(0,3,1,2); ph,pw=net(x)
            gt=torch.from_numpy(np.stack(hs))[:,None]; gwh=torch.from_numpy(np.stack(whs)); m=torch.from_numpy(np.stack(rs))[:,None]
            loss=focal(ph,gt)+5*(torch.abs(pw-gwh)*m).sum()/m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot+=loss.item()
        if log and (ep%10==9 or ep==epochs-1): log(f'  ep{ep} loss {tot/((n+bs-1)//bs):.3f}')
    return net

@torch.no_grad()
def heatmaps(net, imgs, tta=True):
    net.eval(); out=[]
    for im in imgs:
        x=torch.from_numpy(im).permute(2,0,1)[None]
        h,wh=net(x); h=torch.sigmoid(h)
        if tta:
            h2,wh2=net(torch.flip(x,[3])); h=(h+torch.flip(torch.sigmoid(h2),[3]))/2; wh=(wh+torch.flip(wh2,[3]))/2
        out.append((h[0,0].numpy(),wh[0].numpy()))
    return out

def decode(hm, wh, thr=0.35, max_det=40):
    """Picchi locali della heatmap -> box normalizzate (cx,cy,w,h,score)."""
    t=torch.from_numpy(hm)[None,None]; mx=F.max_pool2d(t,3,1,1); peaks=((t==mx)&(t>thr))[0,0].numpy()
    ys,xs=np.nonzero(peaks); Ho,Wo=hm.shape; dets=[]
    for y,x in zip(ys,xs):
        # raffinamento sub-pixel con baricentro locale
        y0,y1,x0,x1=max(0,y-1),min(Ho,y+2),max(0,x-1),min(Wo,x+2); p=hm[y0:y1,x0:x1]; gy,gx=np.mgrid[y0:y1,x0:x1]
        cy,cx=(gy*p).sum()/p.sum(),(gx*p).sum()/p.sum()
        dets.append(((cx+0.5)/Wo,(cy+0.5)/Ho,float(wh[0,y,x]),float(wh[1,y,x]),float(hm[y,x])))
    dets.sort(key=lambda d:-d[4]); return dets[:max_det]
