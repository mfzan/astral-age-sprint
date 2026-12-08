"""make.fun entrypoint (stdlib only).

Copies the pre-made stills sheet (keyframes.jpg) to the output path
make.fun grades, and prints that path. The video itself is made by
generate_video.py on the author's machine; this program only hands in
the sheet, per the bounty rules.
"""
import os
import shutil


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    out = os.path.join(out_dir, "entry.png")
    os.makedirs(out_dir, exist_ok=True)
    src = os.path.join(here, "keyframes.jpg")
    if not os.path.isfile(src):
        raise SystemExit("keyframes.jpg missing next to main.py")
    if os.path.getsize(src) > 1_048_576:
        raise SystemExit("keyframes.jpg is over the 1 MiB gate cap")
    shutil.copyfile(src, out)
    os.chmod(out, 0o644)
    print(out)


if __name__ == "__main__":
    main()
