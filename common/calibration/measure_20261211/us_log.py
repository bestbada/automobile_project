"""초음파 6개 기록: python3 us_log.py 초 파일.csv   (읽기만 한다)"""
import serial, sys, time
P = '/dev/serial/by-id/usb-Arduino__www.arduino.cc__0042_24238313136351507071-if00'
rows = []
with serial.Serial(P, 115200, timeout=0.5) as s:
    time.sleep(2); s.reset_input_buffer(); s.readline(); t0 = time.time()
    print('기록 시작', flush=True)
    while time.time() - t0 < float(sys.argv[1]):
        p = s.readline().decode('ascii', 'ignore').strip().split(',')
        if p[0] == 'U' and len(p) == 8:
            try: rows.append([round(time.time() - t0, 3)] + [int(x) for x in p[1:]])
            except ValueError: pass
open(sys.argv[2], 'w').write('t,ms,us0,us1,us2,us3,us4,us5\n' + ''.join(','.join(map(str, r)) + '\n' for r in rows))
print('줄', len(rows), '초당 %.1f' % (len(rows) / float(sys.argv[1])))
