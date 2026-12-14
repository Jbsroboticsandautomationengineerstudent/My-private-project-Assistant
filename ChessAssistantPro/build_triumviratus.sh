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

if [[ ! -f "$CACHE_DIR/$NET_NAME" ]] || ! printf '%s  %s\n' "$NET_SHA256" "$CACHE_DIR/$NET_NAME" | shasum -a 256 -c - >/dev/null 2>&1; then
  curl --fail --location --retry 3 --output "$CACHE_DIR/$NET_NAME.tmp" "$NET_URL"
  printf '%s  %s\n' "$NET_SHA256" "$CACHE_DIR/$NET_NAME.tmp" | shasum -a 256 -c -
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

SDK=$(xcrun --sdk iphoneos --show-sdk-path)
CXX=$(xcrun --sdk iphoneos --find clang++)
CC=$(xcrun --sdk iphoneos --find clang)
AR=$(xcrun --find ar)
TARGET_FLAGS="-target arm64-apple-ios17.0 -isysroot $SDK"
CXXFLAGS="-std=c++17 -O3 -DNDEBUG -DNNUE_EMBEDDING_OFF -DTRIUMV_C2 -DTRIUMV5_THREATS_INCR -DUSE_POPCNT -DUSE_NEON=8 $TARGET_FLAGS -pthread -I. -Ifathom -fvisibility=hidden -fvisibility-inlines-hidden"
CFLAGS="-O3 $TARGET_FLAGS -pthread -I. -Ifathom -fvisibility=hidden"

# Rename main() to avoid symbol collision with the app
sed -i '' 's/^int main(int argc/int cap_triumviratus_main(int argc/' "$SOURCE_DIR/source/main.cpp"
# Dummy main for the Makefile link step (validates compilation)
cat > "$SOURCE_DIR/source/cap_dummy_main.cpp" << 'DUMMY'
int main(int, char*[]) { return 0; }
DUMMY

# Copy entry-point wrapper into the source tree
cp cap_triumviratus_entry.cpp "$SOURCE_DIR/source/"

# Add dummy main to OBJS so the Makefile's link step succeeds
# (original main() was renamed to cap_triumviratus_main above)
grep -q 'cap_dummy_main' "$SOURCE_DIR/source/Makefile" || \
  echo 'OBJS += cap_dummy_main.o' >> "$SOURCE_DIR/source/Makefile"

make -C "$SOURCE_DIR/source" clean EXE=triumviratus_ios
make -C "$SOURCE_DIR/source" -j "$(sysctl -n hw.ncpu)" EXE=triumviratus_ios \
  CXX="$CXX" CC="$CC" CXXFLAGS="$CXXFLAGS" CFLAGS="$CFLAGS" LIBS=-lm

# Compile our entry point
$CXX -std=c++17 $TARGET_FLAGS -O3 -DNDEBUG -fvisibility=hidden -fvisibility-inlines-hidden \
  -c "$SOURCE_DIR/source/cap_triumviratus_entry.cpp" -o "$SOURCE_DIR/source/cap_triumviratus_entry.o"

# Archive all .o files except the dummy main
find "$SOURCE_DIR/source" -name '*.o' ! -name 'cap_dummy_main.o' -print0 \
  | xargs -0 $AR rcs "$LIB_DIR/libcap_triumviratus_raw.a"

# Merge into a single relocatable .o with all internal symbols localized.
LD=$(xcrun --sdk iphoneos --find ld)
$LD -r -arch arm64 -o "$LIB_DIR/cap_triumviratus_merged.o" \
  -all_load "$LIB_DIR/libcap_triumviratus_raw.a" \
  -exported_symbol _cap_triumviratus_run \
  -exported_symbol _cap_triumviratus_main
rm -f "$LIB_DIR/libcap_triumviratus_raw.a"

# Bundle the NNUE network in the .deb layout
LAYOUT_DIR="layout/Library/Application Support/ChessAssistantPro"
mkdir -p "$LAYOUT_DIR"
cp "$CACHE_DIR/$NET_NAME" "$LAYOUT_DIR/$NET_NAME"

echo "Built cap_triumviratus_merged.o ($(du -h "$LIB_DIR/cap_triumviratus_merged.o" | cut -f1))"
file "$LIB_DIR/cap_triumviratus_merged.o"
