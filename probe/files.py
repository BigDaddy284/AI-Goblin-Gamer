"""What a file that is being replaced says on Windows to a program that asks for it."""
import collections, os, sys, tempfile, threading, time
from pathlib import Path
d = Path(tempfile.mkdtemp()); f = d / "learning.pt"; f.write_bytes(b"x" * 20_000_000)
said = collections.Counter(); stop = threading.Event()
def note(who, exc): said[f"{who}: {type(exc).__name__} errno {exc.errno} win {getattr(exc, 'winerror', None)}"] += 1
def write():
    t = d / "learning.pt.tmp"
    while not stop.is_set():
        t.write_bytes(b"y" * 20_000_000)
        while not stop.is_set():
            try: os.replace(t, f); said["write: ok"] += 1; break
            except OSError as e: note("write", e); time.sleep(0.005)
def stat():
    while not stop.is_set():
        try: os.stat(f); said["stat: ok"] += 1
        except OSError as e: note("stat", e)
def read():
    while not stop.is_set():
        try:
            with open(f, "rb") as h: h.read()
            said["read: ok"] += 1
        except OSError as e: note("read", e)
        time.sleep(0.02)
ts = [threading.Thread(target=t) for t in (write, stat, stat, read)]
[t.start() for t in ts]; time.sleep(40); stop.set(); [t.join() for t in ts]
print(sys.version)
for k, n in sorted(said.items()): print(f"{n:8} {k}")
