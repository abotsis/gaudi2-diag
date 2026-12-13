#!/usr/bin/env python3
"""Build gaudi2_tpc_diag.py from template/: the script with the kernel source, object and reference embedded.

    python3 tools/bundle.py            # embed template/tpc_diag_kernel.o as it is
    python3 tools/bundle.py --compile  # first rebuild the object with tpc-clang (-x c -march=gaudi2 -O2)
    python3 tools/bundle.py --check    # exit 1 if gaudi2_tpc_diag.py is not what the template builds
"""
import argparse
import base64
import os
import subprocess
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "template")
OUT = os.path.join(ROOT, "gaudi2_tpc_diag.py")


def build():
    src = open(os.path.join(T, "tpc_diag_kernel.c")).read()
    if '"""' in src:
        raise SystemExit('the kernel source must not contain """')
    obj = open(os.path.join(T, "tpc_diag_kernel.o"), "rb").read()
    b64 = base64.b64encode(zlib.compress(obj, 9)).decode()
    b64 = "\n".join(b64[i : i + 100] for i in range(0, len(b64), 100))
    ref = open(os.path.join(T, "reference.json")).read().strip()
    text = open(os.path.join(T, "gaudi2_tpc_diag.py.in")).read()
    for key, val in (("@KERNEL_SOURCE@", src.rstrip() + "\n"), ("@KERNEL_ELF_B64@", b64), ("@REFERENCE@", ref)):
        if text.count(key) != 1:
            raise SystemExit(f"template: {key} must appear once")
        text = text.replace(key, val)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.compile:
        subprocess.run(["tpc-clang", "-x", "c", "-march=gaudi2", "-O2", "-c", os.path.join(T, "tpc_diag_kernel.c"), "-o", os.path.join(T, "tpc_diag_kernel.o")], check=True)
        print("rebuilt template/tpc_diag_kernel.o: the reference applies to the old object; measure a new one")
    text = build()
    if a.check:
        same = os.path.exists(OUT) and open(OUT).read() == text
        print("gaudi2_tpc_diag.py is " + ("up to date" if same else "OUT OF DATE: run tools/bundle.py"))
        sys.exit(0 if same else 1)
    with open(OUT, "w") as f:
        f.write(text)
    os.chmod(OUT, 0o755)
    print(f"{OUT}: {len(text)} bytes")


if __name__ == "__main__":
    main()
