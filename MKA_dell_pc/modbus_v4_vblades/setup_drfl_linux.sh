#!/bin/bash
# setup_drfl_linux.sh - make Doosan's DRFL library usable by drl_remote.py on Ubuntu.
#
# Run it once in the folder that holds robot_control_backend_full.py:
#     bash setup_drfl_linux.sh                 (downloads API-DRFL from GitHub)
#     bash setup_drfl_linux.sh /path/API-DRFL  (uses a copy you already have)
#
# It picks the build for this Ubuntu version and CPU (amd64 / arm64), builds
# drfl/libdrfl.so from Doosan's static libDRFL.a, copies the two Poco libraries
# beside it, and checks that Python can load it.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
SRC="${1:-}"

echo "== Doosan DRFL setup in $HERE"
[ -f robot_control_backend_full.py ] || echo "!! robot_control_backend_full.py is not in this folder - run the script next to it"
[ -f drl_remote.py ] || { echo "!! drl_remote.py missing - put it next to the backend first"; exit 1; }

# 1. tools
need=()
command -v g++ >/dev/null || need+=(g++)
command -v git >/dev/null || [ -n "$SRC" ] || need+=(git)
if [ ${#need[@]} -gt 0 ]; then
    echo "== Installing: ${need[*]} (needs sudo)"
    sudo apt-get update && sudo apt-get install -y "${need[@]}"
fi

# 2. the library source
if [ -z "$SRC" ]; then
    SRC="$HERE/API-DRFL"
    if [ ! -d "$SRC" ]; then
        echo "== Downloading API-DRFL from GitHub"
        git clone --depth 1 https://github.com/doosan-robotics/API-DRFL.git "$SRC"
    fi
fi
[ -d "$SRC/library/Linux" ] || { echo "!! $SRC does not look like API-DRFL (no library/Linux)"; exit 1; }

# 3. pick the build for this Ubuntu + CPU
VER="$(. /etc/os-release && echo "$VERSION_ID")"
case "$(uname -m)" in
    x86_64) ARCH=amd64 ;;
    aarch64|arm64) ARCH=arm64 ;;
    *) echo "!! CPU $(uname -m) is not supported by Doosan's library"; exit 1 ;;
esac
LIB="$SRC/library/Linux/64bits/$ARCH/$VER"
if [ ! -f "$LIB/libDRFL.a" ]; then
    echo "!! No build for Ubuntu $VER ($ARCH). Available:"; ls "$SRC/library/Linux/64bits/$ARCH"; exit 1
fi
echo "== Using $LIB (Ubuntu $VER, $ARCH)"

# 4. build drfl/libdrfl.so; it finds the Poco libraries in its own folder
mkdir -p drfl
cp -a "$LIB"/libPoco* drfl/
g++ -shared -o drfl/libdrfl.so \
    -Wl,--whole-archive "$LIB/libDRFL.a" -Wl,--no-whole-archive \
    -Ldrfl -lPocoNet -lPocoFoundation -lpthread -Wl,--disable-new-dtags -Wl,-rpath,'$ORIGIN'
echo "== Built drfl/libdrfl.so"

# 5. system libraries the Poco build needs (older Poco builds use PCRE 1)
if ldd drfl/libdrfl.so | grep -q "libpcre.so.3 => not found"; then
    echo "== Installing libpcre3 (needs sudo)"
    sudo apt-get install -y libpcre3
fi
missing="$(ldd drfl/libdrfl.so | grep 'not found' | sort -u || true)"
if [ -n "$missing" ]; then
    echo "!! Still missing system libraries:"; echo "$missing"; exit 1
fi

# 6. check with the backend's Python
PY="${PYTHON:-python3}"
"$PY" - <<'EOF'
import drl_remote as d
r = d.DrlRemote()
print('== drl_remote:', 'OK, library', r.lib_path if r.available else 'NOT loaded:', r.load_error or '')
if r.available:
    h = r.lib._CreateRobotControl()
    print('== DRFL library version:', (r.lib._get_library_version(h) or b'?').decode())
    r.lib._DestroyRobotControl(h)
EOF
echo "== Done. Restart the backend: the Robot program badge should read OFFLINE."
