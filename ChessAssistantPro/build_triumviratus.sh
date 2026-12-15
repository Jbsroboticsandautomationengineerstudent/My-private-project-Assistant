#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
REVISION=bd309e0673a5a851941f0c19d15b01cbaba4baa5
NET_SHA256=b069fc089421bdf2dfcc5d7ea4de2345d7af4795cd996373c07d5f5cf67e0670
NET_NAME=nn-consilium-plebis.nnue
NET_URL="https://github.com/Tors3/Triumviratus/releases/download/v8.1/$NET_NAME"
SOURCE_DIR=.build-sources/triumviratus
CACHE_DIR=.asset-cache/triumviratus
LIB_DIR=.asset-cache/lib
mkdir -p "$CACHE_DIR" "$LIB_DIR" .build-sources

sha_verify() {
  if command -v shasum >/dev/null 2>&1; then
    printf '%s  %s\n' "$1" "$2" | shasum -a 256 -c - >/dev/null 2>&1
  else
    printf '%s  %s\n' "$1" "$2" | sha256sum -c - >/dev/null 2>&1
  fi
}

if [[ ! -f "$CACHE_DIR/$NET_NAME" ]] || ! sha_verify "$NET_SHA256" "$CACHE_DIR/$NET_NAME"; then
  curl --fail --location --retry 3 --output "$CACHE_DIR/$NET_NAME.tmp" "$NET_URL"
  if command -v shasum >/dev/null 2>&1; then
    printf '%s  %s\n' "$NET_SHA256" "$CACHE_DIR/$NET_NAME.tmp" | shasum -a 256 -c -
  else
    printf '%s  %s\n' "$NET_SHA256" "$CACHE_DIR/$NET_NAME.tmp" | sha256sum -c -
  fi
  mv "$CACHE_DIR/$NET_NAME.tmp" "$CACHE_DIR/$NET_NAME"
fi

if [[ ! -d "$SOURCE_DIR/.git" ]]; then
  git clone --filter=blob:none https://github.com/Tors3/Triumviratus.git "$SOURCE_DIR"
fi
git -C "$SOURCE_DIR" fetch --depth 1 origin "$REVISION"
git -C "$SOURCE_DIR" checkout --detach "$REVISION"

# Upstream resolves its network with /proc/self/exe on POSIX. iOS needs dyld.
python3 - "$SOURCE_DIR/source/main.cpp" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
marker = '#include <unistd.h>'
patch = r'''
#if defined(__APPLE__)
#include <TargetConditionals.h>
#if TARGET_OS_IPHONE
#include <mach-o/dyld.h>
#include <string.h>
static ssize_t cap_executable_path(char *buffer, size_t capacity) {
    uint32_t size = static_cast<uint32_t>(capacity);
    return _NSGetExecutablePath(buffer, &size) == 0 ? static_cast<ssize_t>(strlen(buffer)) : -1;
}
#define readlink(path, buffer, capacity) cap_executable_path(buffer, capacity)
#endif
#endif
'''
if 'cap_executable_path' not in source:
    if marker not in source:
        raise SystemExit('Triumviratus main.cpp changed: executable path patch did not apply')
    path.write_text(source.replace(marker, marker + '\n' + patch, 1))
PY

if [[ -f "$LIB_DIR/cap_triumviratus_merged.o" ]]; then
  echo "Triumviratus in-process library already built, skipping compilation"
  exit 0
fi

# Detect platform and set toolchain paths
OS=$(uname -s)
if [[ "$OS" == "Linux" ]]; then
  : "${THEOS:?THEOS not set}"
  SDK=$(ls -d "$THEOS"/sdks/iPhoneOS*.sdk 2>/dev/null | sort -V | tail -1)
  [[ -n "$SDK" ]] || { echo "ERROR: No iPhoneOS SDK in $THEOS/sdks/" >&2; exit 1; }
  TOOLCHAIN_BIN=""
  for d in "$THEOS/toolchain/linux/iphone/bin" "$THEOS/toolchain/linux/iphone/usr/bin"; do
    if [[ -e "$d/clang++" ]] || ls "$d"/arm64-apple-darwin*-clang++ >/dev/null 2>&1; then
      chmod +x "$d/"* 2>/dev/null || true
      TOOLCHAIN_BIN="$d"
      break
    fi
  done
  [[ -n "$TOOLCHAIN_BIN" ]] || { echo "ERROR: No iOS cross-compiler in THEOS toolchain" >&2; exit 1; }
  if [[ -e "$TOOLCHAIN_BIN/clang++" ]]; then
    CXX="$TOOLCHAIN_BIN/clang++"
    CC="$TOOLCHAIN_BIN/clang"
    AR="$TOOLCHAIN_BIN/ar"
    LD="$TOOLCHAIN_BIN/ld"
    NM="$TOOLCHAIN_BIN/nm"
  else
    PREFIX=$(ls "$TOOLCHAIN_BIN"/arm64-apple-darwin*-clang++ 2>/dev/null | head -1 | sed 's/-clang++$//' | xargs basename)
    CXX="$TOOLCHAIN_BIN/${PREFIX}-clang++"
    CC="$TOOLCHAIN_BIN/${PREFIX}-clang"
    AR="$TOOLCHAIN_BIN/${PREFIX}-ar"
    LD="$TOOLCHAIN_BIN/${PREFIX}-ld"
    NM="$TOOLCHAIN_BIN/${PREFIX}-nm"
  fi
  TARGET_FLAGS="-target arm64-apple-ios15.0 -isysroot $SDK"
  NPROC=$(nproc)
  SED_INPLACE=(sed -i)
else
  SDK=$(xcrun --sdk iphoneos --show-sdk-path)
  CXX=$(xcrun --sdk iphoneos --find clang++)
  CC=$(xcrun --sdk iphoneos --find clang)
  AR=$(xcrun --find ar)
  LD=$(xcrun --sdk iphoneos --find ld)
  NM=$(xcrun --find nm)
  TARGET_FLAGS="-target arm64-apple-ios17.0 -isysroot $SDK"
  NPROC=$(sysctl -n hw.ncpu)
  SED_INPLACE=(sed -i '')
fi

echo "CXX=$CXX  CC=$CC  AR=$AR  LD=$LD  NM=$NM"
echo "SDK=$SDK"

CXXFLAGS="-std=c++17 -O3 -DNDEBUG -DNNUE_EMBEDDING_OFF -DTRIUMV_C2 -DTRIUMV5_THREATS_INCR -DUSE_POPCNT -DUSE_NEON=8 $TARGET_FLAGS -pthread -fno-lto -fvisibility=hidden -fvisibility-inlines-hidden"
CFLAGS="-O3 $TARGET_FLAGS -pthread -fno-lto -fvisibility=hidden"

# Rename main() to avoid symbol collision with the app
"${SED_INPLACE[@]}" 's/^int main(int argc/int cap_triumviratus_main(int argc/' "$SOURCE_DIR/source/main.cpp"

# Copy entry-point wrapper into the source tree
cp cap_triumviratus_entry.cpp "$SOURCE_DIR/source/"

# Compile all source files directly to .o — NO standalone executable link, NO LTO.
SRCDIR="$SOURCE_DIR/source"

CPPS=()
while IFS= read -r -d '' f; do
  CPPS+=("$f")
done < <(find "$SRCDIR" -maxdepth 1 -name '*.cpp' ! -name 'cap_dummy_main.cpp' -print0)

CS=()
while IFS= read -r -d '' f; do
  CS+=("$f")
done < <(find "$SRCDIR" -maxdepth 1 -name '*.c' -print0)
if [[ -d "$SRCDIR/fathom" ]]; then
  while IFS= read -r -d '' f; do
    CS+=("$f")
  done < <(find "$SRCDIR/fathom" -name '*.c' -print0)
fi

echo "Compiling ${#CPPS[@]} C++ and ${#CS[@]} C Triumviratus source files (${NPROC} parallel)..."
for f in "${CPPS[@]}"; do
  base=$(basename "$f" .cpp)
  $CXX $CXXFLAGS -I"$SRCDIR" -I"$SRCDIR/fathom" -c "$f" -o "$SRCDIR/$base.o" &
done
for f in "${CS[@]}"; do
  base=$(basename "$f" .c)
  dir=$(dirname "$f")
  $CC $CFLAGS -I"$SRCDIR" -I"$SRCDIR/fathom" -c "$f" -o "$dir/$base.o" &
done
wait

# Archive all .o files except the dummy main
find "$SRCDIR" -name '*.o' ! -name 'cap_dummy_main.o' -print0 \
  | xargs -0 $AR rcs "$LIB_DIR/libcap_triumviratus_raw.a"

# Merge into a single relocatable .o with all internal symbols localized.
$LD -r -arch arm64 -o "$LIB_DIR/cap_triumviratus_merged.o" \
  -all_load "$LIB_DIR/libcap_triumviratus_raw.a" \
  -exported_symbol _cap_triumviratus_run \
  -exported_symbol _cap_triumviratus_main
rm -f "$LIB_DIR/libcap_triumviratus_raw.a"

# Assert only intended symbols are externally visible
LEAKED=$($NM -gU "$LIB_DIR/cap_triumviratus_merged.o" | grep -v -E '_cap_triumviratus_(run|main)' || true)
if [[ -n "$LEAKED" ]]; then
  echo "ERROR: Leaked symbols in cap_triumviratus_merged.o:" >&2
  echo "$LEAKED" >&2
  exit 1
fi
echo "Symbol check passed — only _cap_triumviratus_run and _cap_triumviratus_main exported"

# Bundle the NNUE network in the .deb layout
LAYOUT_DIR="layout/Library/Application Support/ChessAssistantPro"
mkdir -p "$LAYOUT_DIR"
cp "$CACHE_DIR/$NET_NAME" "$LAYOUT_DIR/$NET_NAME"

echo "Built cap_triumviratus_merged.o ($(du -h "$LIB_DIR/cap_triumviratus_merged.o" | cut -f1))"
file "$LIB_DIR/cap_triumviratus_merged.o"
