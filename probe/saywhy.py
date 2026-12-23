import faulthandler, sys, time, pytest
def pytest_collection_modifyitems(items):
    for i in items:
        w = getattr(i.module, "wait_for", None)
        if w is not None: w.__defaults__ = (45.0,)
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    out = yield
    s = item.funcargs.get("session")
    if call.when == "call" and call.excinfo is not None and s is not None:
        v = s.view()
        print("\nWHY", item.name, "|", repr(v.status), "| note", repr(s._note), "| playing", v.playing, "runs", len(v.runs), "can_play", v.can_play, "farm", s._farm and s._farm.status(), flush=True)
        faulthandler.dump_traceback(file=sys.__stderr__, all_threads=True)
