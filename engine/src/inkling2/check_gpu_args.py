"""Exercise the CLI parser before any model file or GPU is needed."""
import os
import subprocess
import sys


def main(exe):
    env = os.environ.copy()
    env.pop("IK2_GPUS", None)
    for flag, good, bad in [
        ("--gpu", ["0", "2"], ["-1", "x", "0,1", "2x", ""]),
        ("--devices", ["0", "1,0", "2, 1"], ["2,x", "0,0", "-1", "0,", "1,,3", ""]),
        ("--gpus", ["1", "2", "0,1"], ["0", "-1", "x", "2,", "1,1", ",0", ""]),
    ]:
        for value in good + bad + ["999999999999999999999"]:
            p = subprocess.run([exe, flag, value, "--version"], env=env, text=True, capture_output=True)
            if value in good:
                assert p.returncode == 0 and "strata-inkling" in p.stdout, (flag, value, p)
            else:
                assert p.returncode == 2 and flag in p.stderr, (flag, value, p)
    for value in ["1,x", "3,3", "2bad"]:
        p = subprocess.run([exe, "--info", "unused.strata"], env=dict(env, IK2_GPUS=value),
                           text=True, capture_output=True)
        assert p.returncode == 2 and "IK2_GPUS" in p.stderr, (value, p)


if __name__ == "__main__":
    main(sys.argv[1])
