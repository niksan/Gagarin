# Updating the external Strata backends

NCX and the optional Qwen4 Ampere engine share a [Strata revision](../../tools/backends/strata.lock.json).
Each build has its own sparse checkout, CMake files and executable.

| Build command | Executable | Strata files used at runtime |
| --- | --- | --- |
| `bash tools/nemo/build.sh` | `build/nemo/ncx` | Matching service under `build/nemo/source/terminal` |
| `bash tools/qwen4/build-ampere.sh` | `build/qwen4-ampere/strata` | Engine only. Gagarin provides the service. |

The first run downloads the pinned sources. Repeat runs verify the local checkout offline before CMake.
Keep using existing builds at this revision. The scripts stop on a different commit, staged changes,
untracked files or unexpected edits. Qwen4 accepts only the [reviewed patch](../../tools/qwen4/short-prefill.patch).
A clean Qwen4 checkout at the pinned revision gets the patch once.

Use `--check` to verify installed sources without changing them or running CMake.
Use `--prepare-only` to fetch and verify sources without compiling.
Both scripts accept `--build-root` to keep a trial build separate from the active server.
This option leaves the launcher's paths unchanged. Set `JOBS` to change the default of two build jobs.

## Testing an update

1. In a separate Strata checkout, review the candidate commit, its licenses and its changes to NCX,
   the service and Qwen4. Record the full commit ID as `revision` in the lock file.
   Review the sparse directory lists and CMake options for both targets.
2. On the clean candidate checkout, apply the Qwen4 patch and review the diff. If the patch needs
   adjustment, save only the reviewed change to `engine/src/program/generate.cpp` in the patch file.
   From the Gagarin root, calculate `before`, `after` and `sha256` for the lock file in that order.
   Here `STRATA` points to the candidate checkout with the patch applied.

   ```bash
   git -C "$STRATA" rev-parse HEAD:engine/src/program/generate.cpp
   git -C "$STRATA" hash-object engine/src/program/generate.cpp
   sha256sum tools/qwen4/short-prefill.patch
   ```

3. Run the fixture tests and verify both source trees in an empty directory.

   ```bash
   python3 tools/test_gagarin_build.py
   trial=$(mktemp -d)
   for script in tools/nemo/build.sh tools/qwen4/build-ampere.sh; do
       bash "$script" --build-root "$trial" --prepare-only
       bash "$script" --build-root "$trial" --check
   done
   ```

4. Build both targets in the trial directory by omitting `--prepare-only`.
   Follow the [benchmark protocol](test-suites.md) for engine changes and check both model guides
   for links to the old revision. Before rebuilding in the default paths, stop the affected service
   and move its old build directory aside. Keep local profiles and tokenizers for recovery.
