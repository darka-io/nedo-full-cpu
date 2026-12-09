"""Make Warp's CPU atomics real atomics, so CPU kernels can run on several threads.

python tools/patch_warp_cpu_atomics.py            # patch the installed warp (idempotent)
python tools/patch_warp_cpu_atomics.py --check    # exit 1 if not patched

Warp 1.18's CPU fallbacks for atomic_add/min/max/cas/exch/and/or/xor are plain read-modify-writes
(`buf[0] += value`): correct only because Warp runs CPU kernels on one thread. nedo.cpu_parallel
splits launches across threads and refuses to do so unless this patch is present.
After patching, clear the Warp kernel cache (headers are not part of its hash).
"""

import re
import sys
from pathlib import Path

import warp

MARKER = "nedo-cpu patch: real CPU atomics"
SUPPORTED = {"1.18.0"}

HELPER = f"""
#if !defined(__CUDA_ARCH__)
// {MARKER}
template <typename T, typename Op> inline T wp_cpu_rmw(T* p, Op op)
{{
    T old;
    __atomic_load(p, &old, __ATOMIC_RELAXED);
    T desired = op(old);
    while (__builtin_memcmp(&desired, &old, sizeof(T)) != 0  // unchanged (typical for min/max): no write
           && !__atomic_compare_exchange(p, &old, &desired, false, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED))
        desired = op(old);
    return old;
}}
#endif

"""

ANCHOR = "template <typename T> inline CUDA_CALLABLE T atomic_add(T* buf, T value)\n"

RULES = [
    # atomic_add (generic, int64, float16, bfloat16, float64)
    (r"(\w+) old = (\w+)\[0\];\n    \2\[0\] \+= value;\n    return old;",
     r"return wp_cpu_rmw(\2, [&](\1 o) { return \1(o + value); });"),
    # bfloat16 min/max via buf[0]
    (r"(\w+) old = (\w+)\[0\];\n    \2\[0\] = (min|max)\(old, val\);\n    return old;",
     r"return wp_cpu_rmw(\2, [&](\1 o) { return \1(\3(o, val)); });"),
    # min/max via *address
    (r"(\w+) old = \*(\w+);\n    \*\2 = (min|max)\(old, val\);\n    return old;",
     r"return wp_cpu_rmw(\2, [&](\1 o) { return \1(\3(o, val)); });"),
    # and/or/xor
    (r"(\w+) old = (\w+)\[0\];\n    \2\[0\] (&|\||\^)= value;\n    return old;",
     r"return wp_cpu_rmw(\2, [&](\1 o) { return \1(o \3 value); });"),
    # cas
    (r"(\w+) old = \*(\w+);\n    if \(old == compare\) \{\n        \*\2 = val;\n    \}\n    return old;",
     r"\1 expected = compare;\n    __atomic_compare_exchange(\2, &expected, &val, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);\n    return expected;"),
    # exch
    (r"(\w+) old = \*(\w+);\n    \*\2 = val;\n    return old;",
     r"\1 old;\n    __atomic_exchange(\2, &val, &old, __ATOMIC_SEQ_CST);\n    return old;"),
]


def header() -> Path:
    return Path(warp.__file__).parent / "native" / "builtin.h"


def patched(text: str) -> bool:
    return MARKER in text


def patch(text: str) -> tuple[str, int]:
    if ANCHOR not in text:
        raise SystemExit("anchor not found: unsupported warp builtin.h")
    start = text.index(ANCHOR)
    end = text.index("\n}", text.index("atomic_xor(T* buf", start)) + 2  # through atomic_xor
    section, total = text[start:end], 0
    for pattern, repl in RULES:
        section, n = re.subn(pattern, repl, section)
        total += n
    return text[:start] + HELPER + section + text[end:], total


def main(argv: list[str]) -> int:
    path = header()
    text = path.read_text()
    if "--check" in argv:
        print("patched" if patched(text) else "NOT patched", path)
        return 0 if patched(text) else 1
    orig = path.with_suffix(".h.orig")
    if patched(text):
        if "--repatch" not in argv:
            print("already patched (use --repatch to re-apply from builtin.h.orig)", path)
            return 0
        text = orig.read_text()
    if warp.__version__ not in SUPPORTED:
        raise SystemExit(f"warp {warp.__version__} not in {SUPPORTED}; review the rules before patching")
    new, n = patch(text)
    # 5 add + 8 min/max + 3 bitwise + 4 cas + 3 exch in warp 1.18.0
    if n != 23:
        raise SystemExit(f"{n} atomic fallbacks rewritten; expected 23. Not writing.")
    if not orig.exists():
        orig.write_text(text)
    path.write_text(new)
    print(f"patched {n} CPU atomic fallbacks in {path}; now clear the Warp kernel cache")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
