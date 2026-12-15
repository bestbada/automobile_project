"""출발·정지 키(규정 3.1.4, 2026-12-13): 출발 신호 뒤 노트북의 아무 키로 출발, 경기 끝나면 아무 키로 정지. 출발 신호 전에는 모터가 돌면 안 된다.
처음은 '정지'. 키를 누를 때마다 출발 ↔ 정지. 키 입력은 노드를 띄운 터미널(차 위 무선 키보드)에서 읽는다.
쓰는 곳: mission1/decision_node.py (KEY_GATE=1)"""
import os
import select
import sys
import termios
import tty


class KeyGate:
    def __init__(self, fd=None):
        self.fd = sys.stdin.fileno() if fd is None else fd
        self.go = False
        self.old = None
        if os.isatty(self.fd):                          # 터미널이면 Enter 없이 한 글자씩 받게(끝날 때 되돌림)
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)

    def poll(self):
        """쌓인 키를 모두 읽고, 하나라도 있었으면 출발/정지를 한 번 바꾼다. 지금 출발 상태인지 돌려준다.
        [고침 2026-12-15 코드 검토] 바이트마다 바꾸면 여러 바이트 키(Alt+문자 2바이트, Home·Delete 'ESC [1~' 4바이트)가 짝수 번 바뀌어 정지가 안 먹음.
        판단 주기(0.1초) 안에 두 번 누르는 일은 없다고 보고 한 번 읽기에 한 번만 바꾼다"""
        got = False
        while select.select([self.fd], [], [], 0)[0]:
            if not os.read(self.fd, 64):                # 입력이 닫힘(파이프 끝): 더 읽지 않음
                break
            got = True
        if got:
            self.go = not self.go
        return self.go

    def close(self):
        if self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
