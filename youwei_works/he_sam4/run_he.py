"""Build and run the SAM4 executor with its pinned Lattigo RNS patch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
MODULE = "github.com/tuneinsight/lattigo/v6"
VERSION = "v6.2.0"
PATCH = HERE / f"lattigo-{VERSION}-rns.patch"


def prepare_lattigo(build, source):
    name = f"lattigo-{VERSION}-{hashlib.sha256(PATCH.read_bytes()).hexdigest()[:12]}"
    patched = build / name
    if patched.exists():
        return patched
    if source is None:
        download = subprocess.check_output(
            ["go", "mod", "download", "-json", f"{MODULE}@{VERSION}"],
            cwd=HERE, text=True)
        source = Path(json.loads(download)["Dir"])
    with tempfile.TemporaryDirectory(dir=build) as stage:
        tree = Path(stage) / name
        shutil.copytree(source, tree, copy_function=shutil.copyfile,
                        ignore=shutil.ignore_patterns(".git"))
        environment = dict(os.environ, GIT_CEILING_DIRECTORIES=str(Path(stage).resolve()))
        subprocess.run(["git", "apply", str(PATCH)], cwd=tree, env=environment, check=True)
        try:
            tree.rename(patched)
        except OSError:
            if not patched.is_dir():
                raise
    return patched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=HERE.parents[1] / "artifacts" / "he_sam4")
    parser.add_argument("--lattigo-source", type=Path, help="pristine v6.2.0 source tree for offline builds")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("executor_args", nargs=argparse.REMAINDER, help="executor arguments after --")
    args = parser.parse_args()
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    patched = prepare_lattigo(build, args.lattigo_source)
    mod = build / "sam4.mod"
    shutil.copyfile(HERE / "go.mod", mod)
    shutil.copyfile(HERE / "go.sum", mod.with_suffix(".sum"))
    subprocess.run(["go", "mod", "edit", "-modfile", str(mod),
                    f"-replace={MODULE}={patched.as_posix()}"], cwd=HERE, check=True)
    exe = build / ("he_sam4.exe" if os.name == "nt" else "he_sam4")
    subprocess.run(["go", "build", "-trimpath", "-modfile", str(mod), "-o", str(exe), "."],
                   cwd=HERE, check=True)
    if args.build_only:
        print(exe)
        return 0
    forwarded = args.executor_args
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    return subprocess.call([str(exe), *forwarded])


if __name__ == "__main__":
    raise SystemExit(main())
