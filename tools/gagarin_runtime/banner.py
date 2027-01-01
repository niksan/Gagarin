"""Terminal rendering, independent of model and engine settings."""
import os
import shutil
import sys


# Same 19 x 19 rocket as the NikSan profile. One cell holds two vertical pixels.
ROCKET = (
    "...............oooo",
    "...a.........ooooor",
    "..aaa......wwooooor",
    "...a......wwwwooorr",
    ".........wwwwwwoorr",
    "........wwbbbwwsrr.",
    "v......wwblllbwssm.",
    "...ooooowblllbwssm.",
    "..ooorwwwbtllbssm..",
    ".oorrwwwwwbbbsssm..",
    "orr...wwwwwwsssm...",
    ".....mwsswwsssm....",
    "....ommmsssssro....",
    "...ffoommssmrro....",
    ".ffyyyrommm.rr.....",
    "...yffoo...ro....p.",
    "..fyo.o...ro....ppp",
    ".fo......rh......p.",
    "o..................",
)
COLORS = {
    "o": "ff713c", "r": "e74925", "w": "fff4e8", "s": "cfc0d6", "m": "90819f",
    "b": "35112c", "l": "c6f432", "t": "84bf5f", "f": "ffb23c", "y": "ffed94",
    "a": "ffb457", "p": "e1c4e6", "v": "ba85c5", "h": "ffd392",
}


def launch_banner(model, port):
    url = f"http://127.0.0.1:{port}/v1"
    title = f"Gagarin · {model}"
    out = sys.stdout
    if (out.encoding or "utf-8").lower() not in ("utf-8", "utf8"):
        return f"Gagarin - {model} - {url}"
    if not out.isatty() or os.environ.get("TERM") == "dumb" or shutil.get_terminal_size().columns < 55:
        return f"{title} · {url}"

    color = not os.environ.get("NO_COLOR")
    reset = "\033[0m" if color else ""
    rgb = {k: ";".join(map(str, bytes.fromhex(v))) for k, v in COLORS.items()}

    def cell(top, bottom):
        if not color:
            return (" ", "▀", "▄", "█")[(top not in ".b") + 2 * (bottom not in ".b")]
        if top == bottom == ".":
            return " "
        if top == ".":
            return f"\033[38;2;{rgb[bottom]}m▄{reset}"
        bg = f";48;2;{rgb[bottom]}" if bottom != "." else ""
        return f"\033[38;2;{rgb[top]}{bg}m▀{reset}"

    locale = os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES") or os.environ.get("LANG", "")
    slogan = "Поехали!" if locale.lower().startswith("ru") else "Let's go!"
    accent = f"\033[1;38;2;{rgb['l']}m" if color else ""
    text = {2: title, 4: f"{accent}{slogan}{reset}", 6: f"{accent}●{reset} {url}"}
    pixels = (*ROCKET, "." * len(ROCKET[0]))
    lines = []
    for row, (top, bottom) in enumerate(zip(pixels[::2], pixels[1::2])):
        icon = "".join(cell(a, b) for a, b in zip(top, bottom))
        lines.append(("  " + icon + "    " + text.get(row, "")).rstrip())
    return "\n" + "\n".join(lines) + "\n"
