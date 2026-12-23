import subprocess, sys, time
T = "tests/unit/ui/test_learn_session.py"; end = time.time() + 420; n = 0
while time.time() < end:
    n += 1
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "saywhy", "-q", "-s", "-p", "no:cacheprovider", T, "-k", "lists_the_last_five or no_best_run_yet or watched_again or best"], capture_output=True, text=True)
    keep = [l for l in r.stdout.splitlines() if "WHY" in l or "passed" in l or "failed" in l]
    print(n, *keep, sep="\n  ", flush=True)
    if r.returncode: print(r.stderr[-6000:], flush=True)
