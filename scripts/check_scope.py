import sys
from pathlib import Path

# Run either as `python scripts/check_scope.py` or as `python -m scripts.check_scope`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from picosdk_runtime import configure_macos_picosdk_path  # noqa: E402


configure_macos_picosdk_path()

# PicoScope 2408B uses ps2000a. Avoid picosdk.discover because it imports
# unrelated drivers such as ps2000 and fails if any one of them is unavailable.
from picosdk.ps2000a import ps2000a  # noqa: E402


def main() -> None:
    scopes = ps2000a.list_units()

    if not scopes:
        raise SystemExit(
            "ps2000a 드라이버는 정상 로드됐지만 PicoScope를 찾지 못했습니다. "
            "2408B의 USB 연결을 확인하고 PicoScope 7을 종료한 뒤 다시 실행하세요."
        )

    for index, scope_info in enumerate(scopes, start=1):
        print(f"Scope {index}: {scope_info}")


if __name__ == "__main__":
    main()
