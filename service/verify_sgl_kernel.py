"""Statically verify the pinned SGLang native kernel without requiring a GPU."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path


EXPECTED_VERSION = "0.4.1"
TARGET_ARCH = "sm_89"
ALLOWED_MISSING_LIBRARIES = {"libcuda.so.1"}


def _package_dir(package: str) -> Path:
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f"cannot locate installed package {package!r}")
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def _native_libraries(kernel_dir: Path) -> list[Path]:
    libraries: list[Path] = []
    for variant in ("sm90", "sm100"):
        matches = sorted((kernel_dir / variant).glob("common_ops*.so"))
        if len(matches) != 1:
            raise RuntimeError(
                f"expected one {variant}/common_ops*.so, found {len(matches)}"
            )
        libraries.append(matches[0])
    return libraries


def _library_search_dirs() -> list[Path]:
    torch_dir = _package_dir("torch")
    site_packages = torch_dir.parent
    candidates = [
        torch_dir / "lib",
        *site_packages.glob("nvidia/*/lib"),
        Path("/usr/local/cuda/lib64"),
        Path("/usr/local/cuda/targets/x86_64-linux/lib"),
    ]
    return [path for path in candidates if path.is_dir()]


def _missing_libraries(ldd_output: str) -> set[str]:
    return set(
        re.findall(r"^\s*(\S+)\s+=>\s+not found\s*$", ldd_output, re.MULTILINE)
    )


def _verify_dynamic_links(libraries: list[Path]) -> None:
    ldd = shutil.which("ldd")
    if ldd is None:
        raise RuntimeError("ldd is required for native dependency verification")

    env = os.environ.copy()
    search_path = os.pathsep.join(str(path) for path in _library_search_dirs())
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        part for part in (search_path, existing) if part
    )
    env["LC_ALL"] = "C"

    for library in libraries:
        result = subprocess.run(
            [ldd, str(library)],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        output = result.stdout + result.stderr
        missing = _missing_libraries(output)
        unexpected = missing - ALLOWED_MISSING_LIBRARIES
        if unexpected:
            names = ", ".join(sorted(unexpected))
            raise RuntimeError(f"{library} has unresolved libraries: {names}")


def _has_target_arch(cuobjdump_output: str) -> bool:
    return TARGET_ARCH in cuobjdump_output


def _verify_target_arch(library: Path, require_cuobjdump: bool) -> None:
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        if require_cuobjdump:
            raise RuntimeError("cuobjdump is required for CUDA architecture verification")
        return

    result = subprocess.run(
        [cuobjdump, "--list-elf", str(library)],
        check=False,
        capture_output=True,
        text=True,
    )
    output = result.stdout + result.stderr
    if result.returncode != 0:
        raise RuntimeError(f"cuobjdump failed for {library}: {output.strip()}")
    if not _has_target_arch(output):
        raise RuntimeError(f"{library} does not contain {TARGET_ARCH} CUDA cubins")


def verify(*, require_cuobjdump: bool = False) -> None:
    version = importlib.metadata.version("sglang-kernel")
    if version != EXPECTED_VERSION:
        raise RuntimeError(
            f"unexpected sglang-kernel version {version!r}; "
            f"expected {EXPECTED_VERSION!r}"
        )

    kernel_dir = _package_dir("sgl_kernel")
    libraries = _native_libraries(kernel_dir)
    _verify_dynamic_links(libraries)

    # Compute capability 8.9 is routed to the precise-math sm100 variant by
    # sglang-kernel 0.4.1. The directory name is not its CUDA architecture set.
    sm100_library = next(path for path in libraries if path.parent.name == "sm100")
    _verify_target_arch(sm100_library, require_cuobjdump)

    print(
        f"sglang-kernel contract OK: version={version}, target={TARGET_ARCH}, "
        "native dependencies resolved (host libcuda allowed during build)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--require-cuobjdump",
        action="store_true",
        help="fail if cuobjdump is unavailable instead of skipping cubin inspection",
    )
    args = parser.parse_args()
    verify(require_cuobjdump=args.require_cuobjdump)


if __name__ == "__main__":
    main()
