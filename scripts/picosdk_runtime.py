import os
import sys
from pathlib import Path


def configure_macos_picosdk_path() -> None:
    """Expose PicoScope 7's bundled PicoSDK libraries to ctypes on macOS."""
    if sys.platform != "darwin":
        return

    candidates = [
        Path("/Library/Frameworks/PicoSDK.framework/Libraries"),
        Path("/Applications/PicoScope 7 T&M.app/Contents/Resources"),
    ]

    library_dir = next(
        (
            candidate
            for candidate in candidates
            if (candidate / "libps2000a.dylib").exists()
        ),
        None,
    )

    if library_dir is None:
        raise SystemExit(
            "PicoScope 2408B용 libps2000a.dylib를 찾지 못했습니다. "
            "PicoScope 7 또는 macOS ARM64 PicoSDK 설치를 확인하세요."
        )

    current = os.environ.get("DYLD_LIBRARY_PATH", "")
    paths = [path for path in current.split(os.pathsep) if path]
    library_dir_text = str(library_dir)
    if library_dir_text not in paths:
        paths.insert(0, library_dir_text)
    os.environ["DYLD_LIBRARY_PATH"] = os.pathsep.join(paths)
