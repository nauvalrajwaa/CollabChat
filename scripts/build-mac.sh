#!/usr/bin/env bash
# Builds a self-contained CollabChat.app (and .dmg) in electron/release.
# The app carries its own Python, so the target Mac needs neither uv nor Python.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_VERSION="3.13"
RELEASE="$ROOT/electron/release"
# A new folder for every build, so nothing stale gets in. macOS clears old ones by itself.
WORK="$(mktemp -d)"
RUNTIME="$WORK/python"

[[ "$(uname -s)" == "Darwin" ]] || { echo "This script needs macOS." >&2; exit 1; }

echo "==> UI"
npm --prefix "$ROOT/frontend" run build

echo "==> Python runtime"
uv python install --quiet "$PYTHON_VERSION"
SOURCE="$("$(uv python find --managed-python "$PYTHON_VERSION")" -c 'import sys; print(sys.base_prefix)')"
# Leaves out what the app never uses: Tk, headers, docs, Python's own tests, pip.
rsync -a \
  --exclude '/include' --exclude '/share' --exclude '/lib/pkgconfig' \
  --exclude '/lib/tcl*' --exclude '/lib/tk*' --exclude '/lib/itcl*' --exclude '/lib/thread*' \
  --exclude '/lib/libtcl*' --exclude '/lib/libtk*' \
  --exclude '/lib/python*/test' --exclude '/lib/python*/idlelib' --exclude '/lib/python*/tkinter' \
  --exclude '/lib/python*/turtledemo' --exclude '/lib/python*/ensurepip' --exclude '/lib/python*/config-*' \
  --exclude '/lib/python*/site-packages/*' --exclude 'EXTERNALLY-MANAGED' --exclude '__pycache__' \
  --include '/bin/' --include '/bin/python3' --include "/bin/python$PYTHON_VERSION" --exclude '/bin/*' \
  "$SOURCE/" "$RUNTIME/"

uv export --quiet --project "$ROOT/backend" --frozen --no-dev --no-emit-project \
  --output-file "$WORK/requirements.txt" >/dev/null
uv pip install --quiet --python "$RUNTIME/bin/python3" --require-hashes -r "$WORK/requirements.txt"
# Compiled now because the installed app must not write into itself. Some packages ship
# template files that are not valid Python; those are never imported.
"$RUNTIME/bin/python3" -m compileall -qq -j 0 --invalidation-mode unchecked-hash \
  "$RUNTIME/lib/python$PYTHON_VERSION" || echo "Some files were not compiled; they run from source."

echo "==> App"
# electron-builder joins this to its own folder, so it has to be a relative path.
COLLABCHAT_PYTHON_RUNTIME="$("$RUNTIME/bin/python3" -c \
  'import os, sys; print(os.path.relpath(os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2])))' \
  "$RUNTIME" "$ROOT/electron")"
export COLLABCHAT_PYTHON_RUNTIME
(cd "$ROOT/electron" && npx electron-builder --mac --arm64 --publish never)
APP="$RELEASE/mac-arm64/CollabChat.app"

# Ad-hoc signature: enough for this Mac. Distribution needs a Developer ID and notarization.
codesign --force --deep --sign - "$APP"

# Smoke test with an empty environment, the way Finder starts apps.
(cd "$APP/Contents/Resources/backend" &&
  env -i HOME="$HOME" PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 \
    ../python/bin/python3 -c 'import collabchat_backend.main, collabchat_backend.mcp_server, colab_cli.cli')
codesign --verify --deep --strict "$APP"

echo "==> Disk image"
mkdir "$WORK/dmg"
ditto "$APP" "$WORK/dmg/CollabChat.app"
ln -s /Applications "$WORK/dmg/Applications"
hdiutil create -quiet -volname CollabChat -srcfolder "$WORK/dmg" -format UDZO -ov "$RELEASE/CollabChat.dmg"

du -sh "$APP" "$RELEASE/CollabChat.dmg"
