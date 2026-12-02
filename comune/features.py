"""Feature artigianali per il classificatore di stato, normalizzate rispetto allo sfondo della foto."""
import cv2, numpy as np
from skimage.feature import local_binary_pattern

def bg_lab(img_bgr, boxes_px):
    """Mediana Lab dei pixel fuori dalle box (stima dello sfondo della singola foto)."""
    lab=cv2.cvtColor(img_bgr,cv2.COLOR_BGR2LAB)
    m=np.ones(lab.shape[:2],bool)
    for x0,y0,x1,y1 in boxes_px: m[max(0,y0):y1,max(0,x0):x1]=False
    if m.sum()<100: m[:]=True
    return np.median(lab[m],axis=0).astype(np.float32)

_S=128; yy,xx=np.mgrid[:_S,:_S]; _r=np.hypot(xx-_S/2+.5,yy-_S/2+.5)/(_S/2)
INNER=_r<0.55; MID=(_r>=0.55)&(_r<0.80); DISC=_r<0.80

def crop_features(crop_bgr, bg):
    lab=cv2.cvtColor(crop_bgr,cv2.COLOR_BGR2LAB).astype(np.float32)
    d=lab-bg[None,None,:]                      # differenza dallo sfondo
    dist=np.linalg.norm(d,axis=2)
    hsv=cv2.cvtColor(crop_bgr,cv2.COLOR_BGR2HSV).astype(np.float32)
    g=cv2.cvtColor(crop_bgr,cv2.COLOR_BGR2GRAY)
    gx=cv2.Sobel(g,cv2.CV_32F,1,0); gy=cv2.Sobel(g,cv2.CV_32F,0,1); gm=np.hypot(gx,gy)
    lap=cv2.Laplacian(g,cv2.CV_32F)
    f=[]
    for reg in (INNER,MID,DISC):
        for ch in range(3):
            v=d[...,ch][reg]; f+= [v.mean(), v.std(), *np.percentile(v,[10,50,90])]
        f+= [dist[reg].mean(), (dist[reg]<12).mean(), (dist[reg]<25).mean()]   # quanta "trasparenza"
        f+= [(d[...,0][reg]>40).mean(), (d[...,0][reg]>80).mean()]             # riflessi/zone chiare
        f+= [hsv[...,1][reg].mean()/255, gm[reg].mean()/255, gm[reg].std()/255, np.abs(lap[reg]).mean()/255]
    lbp=local_binary_pattern(g,8,1,'uniform')[DISC]
    f+= list(np.bincount(lbp.astype(int),minlength=10)/lbp.size)
    lbp2=local_binary_pattern(g,16,3,'uniform')[DISC]
    f+= list(np.bincount(lbp2.astype(int),minlength=18)/lbp2.size)
    # profilo radiale della luminanza relativa (cupola piena vs film afflosciato)
    for a,b in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,1.0)]:
        reg=(_r>=a)&(_r<b); f+= [d[...,0][reg].mean(), dist[reg].mean()]
    return np.array(f,np.float32)
