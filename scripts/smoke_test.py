"""Quick install check (about a minute, no raw data needed).

    python scripts/smoke_test.py            # check
    python scripts/smoke_test.py --update   # rewrite tests/expected_tables.sha256 after you change a generator

1. the pinned packages import, and their versions are compared with requirements.txt (a mismatch is a warning);
2. the shared library imports without torch, and the process pool works (serially on Windows);
3. the stored results the paper tables are built from are present;
4. the table generators are rerun from those results and each generated table is compared by SHA-256 with
   tests/expected_tables.sha256. A mismatch means the install, or the stored results, differ from the paper's.
"""
import hashlib, importlib, importlib.metadata as md, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
EXPECTED = ROOT / "tests/expected_tables.sha256"
OUT = ROOT / "out/tables"
problems = []


def step(msg):
    print(f"\n[{msg}]", flush=True)


def fail(msg):
    problems.append(msg)
    print("  FAIL:", msg)


step("1. packages")
for line in (ROOT / "requirements.txt").read_text().splitlines():
    line = line.split("#")[0].strip()
    if "==" not in line:
        continue
    name, want = line.split("==")
    try:
        importlib.import_module(name)
        have = md.version(name)
    except Exception as e:
        fail(f"cannot import {name}: {e}")
        continue
    flag = "" if have == want else f"   (WARNING: requirements.txt pins {want})"
    print(f"  {name:22s}{have}{flag}")

step("2. library and process pool")
try:
    from smilekan import data, fit, evalstats, finance, extract          # noqa: F401
    from smilekan.parallel import fork_context
    with fork_context().Pool(2) as pool:
        assert pool.map(abs, [-1, -2, 3]) == [1, 2, 3]
    print("  imports ok, no torch needed;", "serial pool" if type(fork_context()).__name__ == "_SerialContext" else "fork pool")
except Exception as e:
    fail(f"library check: {type(e).__name__}: {e}")

step("3. stored results")
need = ["results/blend_full/summary.json", "results/blend_full/ablation.json", "results/blend_full/us_stocks.json",
        "results/practical/full.json", "results/combine/NIFTY_test.npz", "results/combine/SPY_spy.npz",
        "results/distill/summary_test_NIFTY_BANKNIFTY_FINNIFTY_MIDCPNIFTY.json"]
for f in need:
    if not (ROOT / f).exists():
        fail(f"missing {f}")
print("  all present" if not any("missing" in p for p in problems) else "")

step("4. regenerate the tables and compare checksums")
for tool in ("make_tables", "make_table2_fig1", "make_ablation"):
    r = subprocess.run([sys.executable, str(ROOT / f"tools/{tool}.py")], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        fail(f"tools/{tool}.py exited with {r.returncode}: {r.stderr.strip().splitlines()[-1:] }")
got = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in sorted(OUT.glob("*.tex"))}
if "--update" in sys.argv:
    EXPECTED.parent.mkdir(exist_ok=True)
    EXPECTED.write_text("".join(f"{h}  {n}\n" for n, h in got.items()))
    print(f"  wrote {EXPECTED.relative_to(ROOT)} ({len(got)} tables)")
else:
    want = dict(reversed(l.split("  ", 1)) for l in EXPECTED.read_text().splitlines())
    for name, h in want.items():
        if name not in got:
            fail(f"table not generated: {name}")
        elif got[name] != h:
            fail(f"table differs from the expected output: {name}")
        else:
            print(f"  ok  {name}")

print("\nSMOKE TEST " + ("FAILED" if problems else "PASSED"))
sys.exit(1 if problems else 0)
