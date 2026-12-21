#!/usr/bin/env python3
"""Compile & strictly audit CUDA 11.5 .version 7.5 dual PTX (sm_61 + sm_75)
from nbody/src/nbody_phase2_cuda.cu into nbody/src/nbody_grav_cuda_ptx.h.

Usage (inside a MilkyWay@home N-Body source checkout with CUDA 11.5 nvcc/ptxas):
  python3 nbody/src/build_cuda_ptx.py --variant v197
  python3 nbody/src/build_cuda_ptx.py --variant v196
  python3 nbody/src/build_cuda_ptx.py --variant v197 --check
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CU = HERE / "nbody_phase2_cuda.cu"
DEFAULT_HDR = HERE / "nbody_grav_cuda_ptx.h"

FORBIDDEN_RE = re.compile(r"\b(fma\.(rn\.)?f64|mad\.f64|rcp\.approx\.f64|rsqrt\.approx\.f64)\b")
ENTRY_RE = re.compile(r"^\.visible\s+\.entry\s+(\w+)", re.MULTILINE)
VER_RE = re.compile(r"^\.version\s+([0-9.]+)", re.MULTILINE)
TGT_RE = re.compile(r"^\.target\s+(\w+)", re.MULTILINE)
SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+(stores|loads)")

EXPECTED_ENTRIES = {
    "nbGravity_flat",
    "nbLeapfrogPosVel",
    "nbLeapfrogVel",
    "nbExtAndLmcAdd",
    "nbTreeBBoxInit",
    "nbTreeLevelCount",
    "nbTreeLevelCreateCells",
    "nbTreeLevelCompact",
    "nbTreeTailFinish",
    "nbTreeBottomUpCofMQuad",
    "nbTreeBottomUpCofMQuadRange",
    "nbTreeTopDownFlatten",
    "nbTreeTopDownFlattenRange",
}


def detect_variant(nbody_src_dir: Path) -> str:
    """Auto-detect v197 vs v196 from nbody/CMakeLists.txt if --variant=auto."""
    cmake_file = nbody_src_dir.parent / "CMakeLists.txt"
    if cmake_file.is_file():
        txt = cmake_file.read_text(encoding="utf-8", errors="replace")
        if "milkyway_nbody_orbit_fitting" in txt or "NBODY_VERSION_MINOR 97" in txt:
            return "v197"
        if "NBODY_VERSION_MINOR 96" in txt:
            return "v196"
    # Fallback: inspect nbody_grav_ocl.h for v197 eps2Matrix vs v196 eps2_0
    ocl_h = nbody_src_dir / "nbody_grav_ocl.h"
    if ocl_h.is_file():
        txt = ocl_h.read_text(encoding="utf-8", errors="replace")
        if "eps2Matrix" in txt:
            return "v197"
        return "v196"
    raise SystemExit("Unable to auto-detect variant; pass --variant v197 or --variant v196.")


def format_c_array(name: str, data: bytes) -> str:
    arr = data + b"\x00"
    lines = [f"static const char {name}[{len(arr)}] = {{"]
    for i in range(0, len(arr), 16):
        chunk = arr[i : i + 16]
        lines.append("    " + ",".join(str(b) for b in chunk) + ("," if i + 16 < len(arr) else ""))
    lines.append("};")
    return "\n".join(lines)


def compile_and_audit(cu_path: Path, out_dir: Path, ver: str, arch: str) -> bytes:
    ptx_path = out_dir / f"{ver}_sm{arch}.ptx"
    cmd = [
        "nvcc",
        "-ptx",
        f"-arch=compute_{arch}",
        "--fmad=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "-O3",
        "-DNB_CUDA_WG_SIZE=64",
        "-DNB_CUDA_ILIST_CAP=16",
    ]
    if ver == "v196":
        cmd.append("-DNB_CUDA_V196")
    cmd += [str(cu_path), "-o", str(ptx_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"ERROR compiling {ver} sm_{arch}:\n{r.stdout}\n{r.stderr}", file=sys.stderr)
        sys.exit(1)

    ptx_bytes = ptx_path.read_bytes()
    ptx_text = ptx_bytes.decode("utf-8", errors="replace")

    ver_m = VER_RE.search(ptx_text)
    tgt_m = TGT_RE.search(ptx_text)
    entries = set(ENTRY_RE.findall(ptx_text))
    forbidden = FORBIDDEN_RE.findall(ptx_text)

    print(
        f"=== {ver} sm_{arch}: {len(ptx_bytes)}B | .version {ver_m.group(1) if ver_m else '?'} "
        f"| .target {tgt_m.group(1) if tgt_m else '?'} | entries={len(entries)} | forbidden_fp64={len(forbidden)} ==="
    )
    if forbidden:
        print(f"FAIL: forbidden FP64 instructions found: {forbidden[:10]}", file=sys.stderr)
        sys.exit(1)
    if entries != EXPECTED_ENTRIES:
        print(f"FAIL: entries mismatch! missing={EXPECTED_ENTRIES - entries} extra={entries - EXPECTED_ENTRIES}", file=sys.stderr)
        sys.exit(1)
    if not ver_m or ver_m.group(1) != "7.5":
        print(f"FAIL: expected .version 7.5, got {ver_m.group(1) if ver_m else None}", file=sys.stderr)
        sys.exit(1)

    p = subprocess.run(
        ["ptxas", f"-arch=sm_{arch}", "-v", str(ptx_path), "-o", "/dev/null"],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        print(f"FAIL ptxas sm_{arch}:\n{p.stderr}", file=sys.stderr)
        sys.exit(1)

    nonzero_spills = []
    for line in p.stderr.splitlines():
        if "Compiling entry function" in line or "Used " in line or "spill" in line:
            print("  " + line.strip())
        for m in SPILL_RE.finditer(line):
            if int(m.group(1)) != 0:
                nonzero_spills.append(line.strip())

    if nonzero_spills:
        print(f"FAIL: nonzero register spills in {ver} sm_{arch}: {nonzero_spills}", file=sys.stderr)
        sys.exit(1)

    return ptx_bytes


def render_header(ver: str, ptx61: bytes, ptx75: bytes) -> str:
    return "\n".join(
        [
            f"/* Auto-generated from nbody/src/nbody_phase2_cuda.cu ({ver}) via CUDA 11.5 nvcc:",
            " *   nvcc -ptx -arch=compute_61|compute_75 --fmad=false --prec-div=true --prec-sqrt=true -O3 \\",
            f" *        -DNB_CUDA_WG_SIZE=64 -DNB_CUDA_ILIST_CAP=16{' -DNB_CUDA_V196' if ver == 'v196' else ''}",
            " * Audited: .version 7.5 (R495/R496+ through Blackwell), 13 combined kernels (gravity + Phase 2),",
            " *          0 fma.rn.f64, 0 mad.f64, 0 rcp.approx.f64, 0 rsqrt.approx.f64, 0 B spills.",
            " */",
            "#ifndef NBODY_GRAV_CUDA_PTX_H",
            "#define NBODY_GRAV_CUDA_PTX_H",
            "",
            "#define NB_CUDA_EMBEDDED_WG_SIZE   64u",
            "#define NB_CUDA_EMBEDDED_ILIST_CAP 16",
            "#define NB_CUDA_HAS_PHASE2_PTX     1",
            "",
            format_c_array("g_nbCudaPtxSm61", ptx61),
            "",
            format_c_array("g_nbCudaPtxSm75", ptx75),
            "",
            "#endif /* NBODY_GRAV_CUDA_PTX_H */",
            "",
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and audit MilkyWay@home N-Body CUDA 11.5 embedded PTX header.")
    ap.add_argument("--variant", choices=("auto", "v197", "v196"), default="auto")
    ap.add_argument("--source", type=Path, default=DEFAULT_CU)
    ap.add_argument("--output", "-o", type=Path, default=DEFAULT_HDR)
    ap.add_argument("--check", action="store_true", help="Verify existing output header matches regenerated output verbatim.")
    args = ap.parse_args()

    ver = detect_variant(args.source.resolve().parent) if args.variant == "auto" else args.variant
    if not args.source.is_file():
        raise SystemExit(f"ERROR: CUDA kernel source not found: {args.source}")

    with tempfile.TemporaryDirectory(prefix="mw_p2_ptx_") as td:
        out_dir = Path(td)
        ptx61 = compile_and_audit(args.source, out_dir, ver, "61")
        ptx75 = compile_and_audit(args.source, out_dir, ver, "75")

    hdr = render_header(ver, ptx61, ptx75)
    if args.check:
        if not args.output.is_file():
            raise SystemExit(f"FAIL: {args.output} does not exist.")
        existing = args.output.read_text(encoding="ascii")
        if existing != hdr:
            raise SystemExit(f"FAIL: {args.output} does NOT match regenerated header for {ver}!")
        print(f"PASS: {args.output} matches regenerated {ver} PTX header verbatim ({len(hdr)} bytes).")
        return

    args.output.write_text(hdr, encoding="ascii")
    print(f"Wrote {args.output} ({len(hdr)} bytes) for {ver}.")


if __name__ == "__main__":
    main()
