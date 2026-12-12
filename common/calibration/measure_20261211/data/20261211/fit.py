# 1차 지연 모델 맞춤(카메라 거리)
import os, sys; ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT)
import analyze_run as A, numpy as np
from scipy.optimize import curve_fit
def dist(t,v,tau,dl):
    x=np.clip(t-dl,0,None); return v*(x-tau*(1-np.exp(-x/tau)))
m=A.out[:,0]<A.off
q,c=curve_fit(dist,A.out[m,0],A.out[m,1],p0=[1,.4,.05],bounds=([.1,.02,0],[6,2,.3]))
a=A.out; w=(a[:,0]>A.off-.8)&(a[:,0]<A.off)
print('vss %.3f tau %.3f delay %.3f'%tuple(q),'sd',np.sqrt(np.diag(c)).round(3),'rms cm %.2f'%(100*np.std(a[m,1]-dist(a[m,0],*q))),'last .8s %.3f'%np.polyfit(a[w,0],a[w,1],1)[0],'stop dist %.3f'%(np.median(a[a[:,0]>A.off+2,1])-np.interp(A.off,a[:,0],a[:,1])))
