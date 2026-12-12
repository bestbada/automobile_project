# 주행 중 조향값과 차가 돌아간 각도(+왼쪽)
import sys,numpy as np,csv
d=sys.argv[1]; c=np.loadtxt(d+'/cmd.csv',delimiter=',',skiprows=1); t0=c[0,0]; off=c[c[:,1]!=0,0].max()-t0
a=[l.strip().split(',') for l in open(d+'/arduino.csv')]; a=np.array([(float(x[0])-t0,int(x[7])) for x in a if len(x)==8 and x[1]=='S'])
m=(a[:,0]>0)&(a[:,0]<off); print('adc start %d min %d max %d'%(np.interp(0,a[:,0],a[:,1]),a[m,1].min(),a[m,1].max()))
I=np.array([[float(x) for x in r] for r in list(csv.reader(open(d+'/imu.csv')))[1:] if len(r)==7]); t=I[:,0]-t0
q=(t>off+2)&(t<off+6); b=I[q,6].mean()   # 멈춘 뒤를 자이로 0점으로(출발 전은 조향으로 흔들림)
for e in (.5,1,1.5,2,off,off+1): 
    m=(t>0)&(t<e); print('%.1fs %.1f도'%(e,np.trapz(I[m,6]-b,t[m])),end='  ')
print()
