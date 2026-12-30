import glob
import os
import types
import marshal
import importlib.util

PKG = "simulation_pkg"

# 이 파일 위로 올라가며 src/<패키지>/<패키지>를 찾는다(src에서 바로 쓰든 install에서 쓰든, 저장소를 어디에 두든 같음)
def src_dir():
    d = os.path.dirname(os.path.abspath(__file__))
    while d != os.path.dirname(d):
        d = os.path.dirname(d)
        for p in glob.glob(os.path.join(glob.escape(d), "src", PKG, PKG)) + glob.glob(os.path.join(glob.escape(d), "src/*/src", PKG, PKG)):
            return p                # 둘째는 워크스페이스/src/저장소 로 받아 바깥에서 빌드했을 때
    raise FileNotFoundError(f"src/{PKG}/{PKG} 폴더를 못 찾음: {__file__}")

def get_pyc(file_name):
    file_path = os.path.join(src_dir(), "lib/pyc", file_name)
    pyc = open(file_path, 'rb').read()
    code = marshal.loads(pyc[16:])
    module = types.ModuleType('module_name')
    exec(code, module.__dict__)
    return module

def get_py(file_name):
    file_path = os.path.join(src_dir(), "lib", file_name)

    spec = importlib.util.spec_from_file_location("module_name", file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

basic = get_py("012_deploy_lib.py")
