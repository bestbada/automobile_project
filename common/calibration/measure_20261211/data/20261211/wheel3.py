import cv2, numpy as np, sys
cv2.setNumThreads(2)
v=sys.argv[1]
# 영상별 (시작 프레임, 휠 중심 x,y, 은색 링 반지름, 범퍼 초록의 방향 deg): 긴 변 640px 기준
F0,x,y,r,ba={'40':(0,219,311,98,117),'60':(1790,214,386,110,67),'80':(1472,340,178,112,-21.5),'100':(880,310,162,112,-19),'100_new':(1180,199,339,110,70)}[v]
c=cv2.VideoCapture(f'{v}.mov'); c.set(1,F0); sc=640/max(c.get(3),c.get(4)); n=int(c.get(7))
ba=np.radians(ba); rows=[]; vx=vy=0; lost=0; dbg=[]
for i in range(F0,n):
    ok,g=c.read()
    if not ok: break
    g=cv2.resize(g,None,fx=sc,fy=sc,interpolation=cv2.INTER_AREA); H_,W_=g.shape[:2]
    gray=cv2.GaussianBlur(cv2.cvtColor(g,cv2.COLOR_BGR2GRAY),(5,5),1)
    # 예상 위치 주변만 잘라 원 검출. 크기는 한 번에 6% 안에서만 변하게 제한
    px,py=x+vx,y+vy; pad=int(r*1.35); x0,y0=max(0,int(px-pad)),max(0,int(py-pad)); roi=gray[y0:min(H_,int(py+pad)),x0:min(W_,int(px+pad))]
    found=False
    if roi.shape[0]>60 and roi.shape[1]>60:
        cs=cv2.HoughCircles(roi,cv2.HOUGH_GRADIENT,1.2,4,param1=100,param2=22,minRadius=int(r*.94),maxRadius=int(r*1.06)+1)
        if cs is not None:
            k=[(j+np.hypot(a+x0-px,b+y0-py)*.6+abs(q-r)*.6,a+x0,b+y0,q) for j,(a,b,q) in enumerate(cs[0][:15]) if np.hypot(a+x0-px,b+y0-py)<25]
            if k:
                _,a,b,q=min(k); vx,vy=.5*vx+.5*(a-x),.5*vy+.5*(b-y); x,y,r=a,b,.85*r+.15*q; found=True; lost=0
    if not found:
        x,y=px,py; vx*=.7; vy*=.7; lost+=1
        if lost>40: break
    m=cv2.inRange(cv2.cvtColor(g,cv2.COLOR_BGR2HSV),(35,90,80),(60,255,255)); yy,xx=np.nonzero(m); rr=np.hypot(xx-x,yy-y)
    k=(rr<r*.97)&(rr>.35*r); th,co,cn=np.nan,0,int(k.sum())
    if cn>80: s=np.exp(1j*np.arctan2(yy[k]-y,xx[k]-x)).mean(); th,co=np.angle(s),abs(s)
    # 범퍼 초록(차체 기준 방향)
    o=(rr>1.25*r)&(rr<2.3*r); aa=np.arctan2(yy-y,xx-x); dd=np.angle(np.exp(1j*(aa-ba))); o&=np.abs(dd)<np.radians(22); bb=np.nan
    if o.sum()>250: bb=ba+np.median(dd[o]); ba=ba+.5*np.median(dd[o])
    rows.append((i,x,y,r,th,co,cn,bb,found))
    if (i-F0)%max(1,(n-F0)//12)==0:
        d=g.copy(); cv2.circle(d,(int(x),int(y)),int(r),(0,0,255),2)
        if cn>80: cv2.line(d,(int(x),int(y)),(int(x+r*np.cos(th)),int(y+r*np.sin(th))),(255,0,0),3)
        if np.isfinite(bb): cv2.line(d,(int(x),int(y)),(int(x+1.7*r*np.cos(bb)),int(y+1.7*r*np.sin(bb))),(0,255,255),2)
        cv2.putText(d,str(i),(5,30),0,.9,(0,0,255),2); dbg.append(cv2.resize(d,None,fx=.6,fy=.6))
R=np.array(rows,float); np.save(f'wheel_{v}.npy',R)
w=4; dbg=dbg[:12]; dbg+= [np.zeros_like(dbg[0])]*(12-len(dbg)); cv2.imwrite(f'dbg{v}.jpg',np.vstack([np.hstack(dbg[j:j+w]) for j in (0,4,8)]))
print(v,'frames',len(R),'to',int(R[-1,0]),'found %.2f'%R[:,8].mean(),'ang ok %.2f'%((R[:,5]>.9).mean()),'body ok %.2f'%np.isfinite(R[:,7]).mean(),'r',R[:,3].min().round(),R[:,3].max().round())
