# 바퀴 회전(슬로모션 240fps)과 차 이동(카메라+IMU)을 맞춰 미끄러짐 계산
import sys,json,subprocess,numpy as np
CIRC=.597
code='''
import os, sys; ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'); sys.path.insert(0, ROOT)
import analyze_run as A,json
print(json.dumps(dict(t=A.out[:,0].tolist(),x=A.out[:,1].tolist(),off=float(A.off),ti=A.ti.tolist(),vi=A.vi.tolist())))
'''
for v,run,f_last in ((40,'40_4',805),(60,'60_2',2395),(80,'80_2',2400),(100,'100_2',1560)):
    R=np.load(f'wheel_{v}.npy'); ok=(R[:,5]>.9)&(R[:,0]<=f_last); f=R[ok,0]; a=np.unwrap(R[ok,4]); kb=np.isfinite(R[:,7]); a=a-np.interp(f,R[kb,0],np.unwrap(R[kb,7]))
    # 튀는 값 제거: 이동 중앙값
    d=-(a-np.median(a[:15]))/(2*np.pi)*CIRC
    # 시작: 3도 이상 계속 돌기 시작한 시점(직선으로 되돌려 0점 추정)
    base=np.median(d[f<f[0]+(150 if v!=100 else 60)]); d-=base
    st=f[np.argmax(d>.02)]; k=(d>.01)&(d<.06)&(f<st+40); p=np.polyfit(f[k],d[k],1); f0=-p[1]/p[0]; f0=max(f0,st-25)
    t=(f-f0)/240
    J=json.loads(subprocess.run(['python3','-c',code,os.path.join(ROOT, 'data/20261211/run_'+run)],capture_output=True,text=True).stdout.strip().splitlines()[-1])
    tc,xc=np.array(J['t']),np.array(J['x']); ti,vi=np.array(J['ti']),np.array(J['vi'])
    print(f'== {v}% start frame {f0:.0f} video t end {t[-1]:.2f}  motor off {J["off"]:.2f}')
    print('   구간      바퀴속도 차속도(cam/imu) 슬립률 | 끝시각 바퀴이동 차이동 미끄러진거리')
    for lo,hi in ((0.05,.25),(.25,.5),(.5,.75),(.75,1),(1,1.25),(1.25,1.5),(1.5,2),(2,2.4),(2.6,2.8),(2.8,3.0)):
        w=(t>=lo)&(t<=hi)
        if w.sum()<15 or (t[w].max()-t[w].min())<.6*(hi-lo): continue
        vw=np.polyfit(t[w],d[w],1)[0]; c=(tc>=lo)&(tc<=hi); vc=np.polyfit(tc[c],xc[c],1)[0]; g=(ti>=lo)&(ti<=hi); vI=vi[g].mean()
        dw=np.interp(hi,t,d); dc=np.interp(hi,tc,xc); m=(vc+vI)/2 if hi<=2 else vc
        print(f'   {lo:.2f}-{hi:.2f}   {vw:6.2f}  {vc:5.2f}/{vI:5.2f}   {(vw-m)/max(vw,m,.05):+5.0%}  |  {hi:.2f}  {dw:5.2f}  {dc:5.2f}  {dw-dc:+.2f}')
    q=d[t>2.7]; print('   최종 바퀴이동',q[-5:].round(3) if len(q)>5 else '영상에서 확인 불가','차',round(float(np.median(xc[-20:])),3))
