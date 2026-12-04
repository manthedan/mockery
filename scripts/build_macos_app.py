#!/usr/bin/env python3
"""Build a double-clickable macOS `Mockery.app` (and optional `.dmg`) for Apple Silicon."""

from __future__ import annotations

import argparse
import os
import plistlib
import shutil
import struct
import subprocess
import tempfile
import tomllib
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWIFT_SRC, DIST_DIR = ROOT / "macos" / "MockeryLauncher.swift", ROOT / "dist"
SHELL_FALLBACK_LAUNCHER = """#!/bin/bash
set -euo pipefail
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
DATA_DIR="$HOME/Library/Application Support/Mockery"; LOG_DIR="$HOME/Library/Logs/Mockery"
mkdir -p "$DATA_DIR" "$LOG_DIR"; export MOCKERY_HOME="$DATA_DIR"
if curl -fsS http://127.0.0.1:8765/api/machines >/dev/null 2>&1; then open "http://127.0.0.1:8765"; exit 0; fi
if command -v mockery >/dev/null 2>&1; then
  nohup mockery --host 127.0.0.1 --port 8765 --data-dir "$DATA_DIR" >>"$LOG_DIR/server.log" 2>&1 &
elif command -v uv >/dev/null 2>&1; then
  nohup uv tool run --from git+https://github.com/manthedan/mockery.git mockery --host 127.0.0.1 --port 8765 --data-dir "$DATA_DIR" >>"$LOG_DIR/server.log" 2>&1 &
else
  osascript -e 'display dialog "Mockery is not installed yet. Run the one-line installer in Terminal from github.com/manthedan/mockery." buttons {"OK"} default button 1'
  exit 1
fi
"""


def _quiet_run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, check=check, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _project_version() -> str:
    try:
        return str((tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8")).get("project") or {}).get("version") or "").strip() or "0.2.5"
    except Exception:
        return "0.2.5"


def _write_png_rgba(path: Path, width: int, height: int, rgba: bytes) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    stride = width * 4
    raw = b"".join(b"\x00" + rgba[y * stride : (y + 1) * stride] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _render_ink_and_paper_icon_png(size: int = 512) -> bytes:
    """Render Mockery's Ink & Paper rounded-square icon (#1C1B18 + #FBFAF7 dot + #D97757 ring)."""
    bg, fg, ring = (0x1C, 0x1B, 0x18), (0xFB, 0xFA, 0xF7), (0xD9, 0x77, 0x57)
    half, corner_r = size / 2.0, size * 0.22
    inner_half, dot_r, ring_in, ring_out = half - corner_r, size * 0.165, size * 0.27, size * 0.30
    out, idx = bytearray(size * size * 4), 0
    for y in range(size):
        dy = y + 0.5 - half
        qy = max(abs(dy) - inner_half, 0.0)
        for x in range(size):
            dx = x + 0.5 - half
            qx = max(abs(dx) - inner_half, 0.0)
            if (alpha := max(0.0, min(1.0, 0.5 - ((qx * qx + qy * qy) ** 0.5 - corner_r)))) > 0.0:
                r = (dx * dx + dy * dy) ** 0.5
                dot = max(0.0, min(1.0, dot_r - r + 0.6))
                rmix = max(0.0, min(1.0, min(r - ring_in + 0.6, ring_out - r + 0.6))) * 0.85
                out[idx : idx + 3] = bytes(int(round((bg[c] * (1.0 - rmix) + ring[c] * rmix) * (1.0 - dot) + fg[c] * dot)) for c in range(3))
                out[idx + 3] = int(round(alpha * 255))
            idx += 4
    return bytes(out)


def build_icns(dest_icns: Path) -> bool:
    if not (shutil.which("sips") and shutil.which("iconutil")):
        return False
    with tempfile.TemporaryDirectory(prefix="mockery_icon_") as td:
        base_png, iconset = Path(td) / "base_512.png", Path(td) / "Mockery.iconset"
        _write_png_rgba(base_png, 512, 512, _render_ink_and_paper_icon_png(512))
        iconset.mkdir()
        for px, fname in [(b * s, f"icon_{b}x{b}{'@2x' if s == 2 else ''}.png") for b in (16, 32, 128, 256) for s in (1, 2)] + [(512, "icon_512x512.png")]:
            _quiet_run(["sips", "-z", str(px), str(px), str(base_png), "--out", str(iconset / fname)])
        _quiet_run(["iconutil", "-c", "icns", str(iconset), "-o", str(dest_icns)])
    return dest_icns.exists()


def _has_real_swiftc() -> bool:
    swiftc = shutil.which("swiftc")
    return bool(swiftc) and (swiftc != "/usr/bin/swiftc" or _quiet_run(["xcode-select", "-p"], check=False).returncode == 0)


def build_app(*, force_shell: bool = False) -> Path:
    app_dir = DIST_DIR / "Mockery.app"
    contents, macos_dir, res_dir = app_dir / "Contents", app_dir / "Contents" / "MacOS", app_dir / "Contents" / "Resources"
    shutil.rmtree(app_dir, ignore_errors=True)
    for d in (macos_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)
    exe_path, used_swift = macos_dir / "Mockery", not force_shell and SWIFT_SRC.exists() and _has_real_swiftc()
    if used_swift:
        print("Compiling native Swift menu bar launcher...")
        subprocess.run(["swiftc", "-O", "-framework", "AppKit", str(SWIFT_SRC), "-o", str(exe_path)], check=True)
    else:
        print("Using zero-dependency shell launcher fallback...")
        exe_path.write_text(SHELL_FALLBACK_LAUNCHER, encoding="utf-8")
        os.chmod(exe_path, 0o755)
    plist: dict[str, object] = {
        "CFBundleDevelopmentRegion": "en", "CFBundleDisplayName": "Mockery", "CFBundleExecutable": "Mockery",
        "CFBundleIdentifier": "com.manthedan.mockery", "CFBundleInfoDictionaryVersion": "6.0", "CFBundleName": "Mockery",
        "CFBundlePackageType": "APPL", "CFBundleShortVersionString": _project_version(), "CFBundleVersion": "7",
        "LSMinimumSystemVersion": "14.0", "LSUIElement": used_swift, "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": "Mockery uses your microphone for local offline mock interview transcription.",
    }
    if build_icns(res_dir / "AppIcon.icns"):
        plist["CFBundleIconFile"] = "AppIcon"
    (contents / "Info.plist").write_bytes(plistlib.dumps(plist))
    if shutil.which("codesign"):
        _quiet_run(["codesign", "--force", "--deep", "--sign", "-", str(app_dir)], check=False)
    print(f"Built {app_dir} ({'native Swift menu bar' if used_swift else 'shell launcher'})")
    return app_dir


def build_dmg(app_dir: Path) -> Path:
    dmg_path = DIST_DIR / "Mockery-macOS-arm64.dmg"
    dmg_path.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="mockery_dmg_") as td:
        stage = Path(td)
        shutil.copytree(app_dir, stage / "Mockery.app", symlinks=True)
        os.symlink("/Applications", stage / "Applications")
        subprocess.run(["hdiutil", "create", "-volname", "Mockery", "-srcfolder", str(stage), "-ov", "-format", "UDZO", str(dmg_path)], check=True)
    print(f"Created {dmg_path}")
    return dmg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Mockery.app for macOS Apple Silicon")
    parser.add_argument("--install", action="store_true", help="Copy built Mockery.app into /Applications")
    parser.add_argument("--dmg", action="store_true", help="Also build dist/Mockery-macOS-arm64.dmg")
    parser.add_argument("--shell-fallback", action="store_true", help="Force shell launcher instead of Swift")
    args = parser.parse_args()
    app_dir = build_app(force_shell=args.shell_fallback)
    if args.dmg:
        build_dmg(app_dir)
    if args.install:
        dest, staging, backup = Path("/Applications/Mockery.app"), Path("/Applications/.Mockery.app.staging"), Path("/Applications/.Mockery.app.backup")
        for p in (staging, backup):
            shutil.rmtree(p, ignore_errors=True)
        shutil.copytree(app_dir, staging, symlinks=True)
        if not (staged_exe := staging / "Contents" / "MacOS" / "Mockery").is_file() or not os.access(staged_exe, os.X_OK):
            shutil.rmtree(staging, ignore_errors=True)
            raise RuntimeError(f"Staged app bundle missing executable launcher: {staged_exe}")
        try:
            if dest.exists():
                dest.rename(backup)
            staging.rename(dest)
        except Exception:
            if not dest.exists() and backup.exists():
                backup.rename(dest)
            shutil.rmtree(staging, ignore_errors=True)
            raise
        shutil.rmtree(backup, ignore_errors=True)
        print(f"Installed to {dest}")


if __name__ == "__main__":
    main()
