"""Standalone offline torch process. No ARGOS server, keys or account adapters are imported."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from time import monotonic, sleep


def write(path,value):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf8")
    for retry in range(8):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if retry==7:
                raise
            sleep(.02)


def gpu_info(query):
    exe = str(Path(os.environ.get("SystemRoot","C:/Windows"))/"System32/nvidia-smi.exe") if os.name=="nt" else "nvidia-smi"
    try:
        out = subprocess.check_output([exe,"--id=0","--query-gpu="+query,"--format=csv,noheader,nounits"],
                                      creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),
                                      stderr=subprocess.DEVNULL,timeout=2)
        return out.decode().strip().split(", ")
    except (OSError,UnicodeError,subprocess.SubprocessError):
        return []


def probe(models):
    import psutil
    import rl_kronos
    ver = version("torch")
    version("safetensors")
    version("numpy")
    info = gpu_info("name,memory.total")
    cuda = len(info)==2 and info[1].isdigit() and "+cu" in ver
    return dict(ready=True,reason="",gpu=info[0] if info else "",cuda=cuda,torch=ver,
                ram_gb=round(psutil.virtual_memory().total/2**30,1),cores=os.cpu_count() or 1,
                vram_gb=round(int(info[1])/1024,1) if cuda else 0,
                small=rl_kronos.available(models,"small"),base=rl_kronos.available(models,"base"))


class Stop(Exception):
    pass


class Monitor:
    def __init__(self,workspace,cfg,parent):
        import psutil
        self.started = monotonic()
        self.process = psutil.Process()
        self.parent = psutil.Process(parent)
        self.workspace,self.cfg = workspace,cfg
        self.torch = None
        self.usage = dict(cpu_pct=0,gpu_pct=None,ram_gb=0,vram_gb=0,peak_ram_gb=0,peak_vram_gb=0,elapsed_s=0)
        self.message = (0,"학습 환경 확인")
        self.limit = ""
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._watch,daemon=True)
        if hasattr(self.process,"cpu_affinity"):
            allowed = self.process.cpu_affinity()
            if allowed:
                self.process.cpu_affinity(allowed[:cfg["threads"]])
        if os.name=="nt":
            self.process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        self.process.cpu_percent(None)
        self.thread.start()

    def _watch(self):
        check_gpu = 0
        try:
            while not self.done.is_set():
                if not self.parent.is_running():
                    os._exit(21)
                now = monotonic()
                if self.torch is not None and now>=check_gpu:
                    info = gpu_info("utilization.gpu")
                    self.usage["gpu_pct"] = int(info[0]) if info and info[0].isdigit() else None
                    check_gpu = now+2
                self.sample()
                pct,msg = self.message
                write(self.workspace/"pulse.json",dict(progress=pct,message=msg,usage=self.usage))
                self.done.wait(.5)
        except Exception:
            self.limit = "monitor"

    def sample(self):
        used = self.process.memory_info().rss/2**30
        peak = max(used,self.usage["peak_ram_gb"])
        self.usage.update(cpu_pct=round(self.process.cpu_percent(None)/(os.cpu_count() or 1),2),
                          ram_gb=round(used,4),peak_ram_gb=round(peak,4),
                          elapsed_s=round(monotonic()-self.started,2))
        if peak>self.cfg["ram_gb"]:
            self.limit = "ram"
        if self.torch is not None:
            cuda = self.torch.cuda
            reserved = cuda.max_memory_reserved()/2**30
            self.usage.update(vram_gb=round(cuda.memory_reserved()/2**30,4),peak_vram_gb=round(reserved,4))
            if reserved>self.cfg["vram_gb"]:
                self.limit = "vram"

    def check(self,pct,msg):
        self.message = (max(0,min(99,int(pct))),str(msg)[:100])
        if self.limit:
            raise Stop(self.limit)
        if (self.workspace/"stop").exists():
            raise Stop("paused")


def execute(workspace,models,directory,parent):
    payload = json.loads((workspace/"input.json").read_bytes())
    cfg = payload["config"]
    monitor = Monitor(workspace,cfg,parent)
    try:
        monitor.check(1,"PyTorch 불러오는 중")
        import torch
        import rl_train
        import rl_kronos
        torch.set_num_threads(cfg["threads"])
        torch.set_num_interop_threads(1)
        if cfg["device"]=="cuda":
            if not torch.cuda.is_available():
                raise Stop("cuda")
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.,cfg["vram_gb"]*2**30/total),0)
            monitor.torch = torch
        monitor.check(3,"시계열 자료와 계산 장치 확인")
        try:
            values = meta = None
            if cfg["kronos"]!="off":
                values,meta = rl_kronos.predict(payload,directory,
                    lambda p,m:monitor.check(4+p*.36,m),model_root=models,device=cfg["device"])
            start = 40 if meta else 4
            report = rl_train.run(payload,directory,lambda p,m:monitor.check(start+p*(99-start)/100,m),
                                  forecasts=values)
            monitor.check(99,"정책과 검증 원장 확인")
        except torch.cuda.OutOfMemoryError:
            raise Stop("vram") from None
        except ValueError as exc:
            if str(exc)==rl_kronos.BAD_ASSETS:
                raise Stop("weights") from None
            raise Stop("invalid") from None
        report.update(kronos=meta,torch=str(torch.__version__),python=sys.version.split()[0],
                      device_name=torch.cuda.get_device_name() if monitor.torch else "CPU")
    finally:
        monitor.done.set()
        monitor.thread.join(4)
    monitor.sample()
    monitor.check(99,"검증 완료")
    report.update({k:monitor.usage[k] for k in ("peak_ram_gb","peak_vram_gb","elapsed_s")})
    write(workspace/"result.json",dict(report=report,usage=monitor.usage))


def main():
    # Python -I excludes the working directory. Load only this bundle of worker modules.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    if os.name=="nt":
        import ctypes
        ctypes.windll.kernel32.SetDllDirectoryW(None)
    if sys.argv[1]=="probe":
        print(json.dumps(probe(Path(sys.argv[2]))))
        return
    workspace,models,directory = map(Path,sys.argv[1:4])
    try:
        execute(workspace,models,directory,int(sys.argv[4]))
    except Stop as exc:
        write(workspace/"result.json",dict(error=exc.args[0]))
    except (ImportError,OSError):
        write(workspace/"result.json",dict(error="environment"))
    except MemoryError:
        write(workspace/"result.json",dict(error="ram"))
    except Exception:
        write(workspace/"result.json",dict(error="training"))


if __name__=="__main__":
    main()
