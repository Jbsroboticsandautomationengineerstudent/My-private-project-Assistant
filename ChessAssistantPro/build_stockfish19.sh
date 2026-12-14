#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
SOURCE_DIR=.build-sources/stockfish19
CACHE_DIR=.asset-cache/stockfish19
LIB_DIR=.asset-cache/lib
NET_NAME=nn-1a298aa575a0.nnue
NET_URL="https://tests.stockfishchess.org/api/nn/$NET_NAME"
mkdir -p "$CACHE_DIR" "$LIB_DIR" .build-sources

verify_net() {
  [[ -f "$1" ]] && [[ "$(shasum -a 256 "$1" | cut -c 1-12)" == 1a298aa575a0 ]]
}

if ! verify_net "$CACHE_DIR/$NET_NAME"; then
  curl --fail --location --retry 3 --max-time 300 --output "$CACHE_DIR/$NET_NAME.tmp" "$NET_URL"
  verify_net "$CACHE_DIR/$NET_NAME.tmp" || { echo "Stockfish 19 NNUE checksum mismatch" >&2; exit 1; }
  mv "$CACHE_DIR/$NET_NAME.tmp" "$CACHE_DIR/$NET_NAME"
fi

if [[ ! -d "$SOURCE_DIR/.git" ]]; then
  git clone --filter=blob:none https://github.com/official-stockfish/Stockfish.git "$SOURCE_DIR"
fi
git -C "$SOURCE_DIR" fetch --depth 1 origin tag sf_19
git -C "$SOURCE_DIR" checkout --detach FETCH_HEAD
[[ "$(git -C "$SOURCE_DIR" rev-parse --short=7 HEAD)" == edb0d9d ]] || {
  echo "Stockfish 19 tag no longer points to the audited release" >&2
  exit 1
}
grep -q "EvalFileDefaultName \"$NET_NAME\"" "$SOURCE_DIR/src/evaluate.h"
cp "$CACHE_DIR/$NET_NAME" "$SOURCE_DIR/src/$NET_NAME"

if [[ -f "$LIB_DIR/cap_sf19_merged.o" ]]; then
  echo "Stockfish 19 in-process library already built, skipping compilation"
  exit 0
fi

SDK=$(xcrun --sdk iphoneos --show-sdk-path)
CXX=$(xcrun --sdk iphoneos --find clang++)
AR=$(xcrun --find ar)
TARGET_FLAGS="-target arm64-apple-ios17.0 -isysroot $SDK"

# Rename main() so it can coexist in a dylib without symbol collision
sed -i '' 's/^int main(int argc/int cap_sf19_main(int argc/' "$SOURCE_DIR/src/main.cpp"
# Provide a dummy main for the Makefile's link step (validates compilation)
cat > "$SOURCE_DIR/src/cap_dummy_main.cpp" << 'DUMMY'
int main(int, char*[]) { return 0; }
DUMMY

# Copy our entry-point wrapper into the source tree
cp cap_sf19_entry.cpp "$SOURCE_DIR/src/"

# Add dummy main to OBJS so the Makefile's link step succeeds
# (original main() was renamed to cap_sf19_main above)
grep -q 'cap_dummy_main' "$SOURCE_DIR/src/Makefile" || \
  echo 'OBJS += cap_dummy_main.o' >> "$SOURCE_DIR/src/Makefile"

# Build all objects with hidden visibility to prevent symbol leakage into Chess.dylib
make -C "$SOURCE_DIR/src" clean ARCH=armv8 COMP=clang TARGET_KERNEL=iOS
make -C "$SOURCE_DIR/src" -j "$(sysctl -n hw.ncpu)" all \
  ARCH=armv8 COMP=clang TARGET_KERNEL=iOS COMPCXX="$CXX" optimize=no \
  EXTRACXXFLAGS="$TARGET_FLAGS -O3 -DNDEBUG -fPIE -fvisibility=hidden -fvisibility-inlines-hidden" \
  LDFLAGS="$TARGET_FLAGS"

# Compile our entry point and dummy main (the Makefile already compiled the rest)
$CXX -std=c++17 $TARGET_FLAGS -O3 -DNDEBUG -fvisibility=hidden -fvisibility-inlines-hidden \
  -c "$SOURCE_DIR/src/cap_sf19_entry.cpp" -o "$SOURCE_DIR/src/cap_sf19_entry.o"

# Archive all .o files (except cap_dummy_main.o) into a raw static library
find "$SOURCE_DIR/src" -name '*.o' ! -name 'cap_dummy_main.o' -print0 \
  | xargs -0 $AR rcs "$LIB_DIR/libcap_sf19_raw.a"

# Merge into a single relocatable .o with all internal symbols localized.
# This prevents symbol collisions with Triumviratus (another Stockfish fork).
LD=$(xcrun --sdk iphoneos --find ld)
$LD -r -arch arm64 -o "$LIB_DIR/cap_sf19_merged.o" \
  -all_load "$LIB_DIR/libcap_sf19_raw.a" \
  -exported_symbol _cap_sf19_run \
  -exported_symbol _cap_sf19_main
rm -f "$LIB_DIR/libcap_sf19_raw.a"

echo "Built cap_sf19_merged.o ($(du -h "$LIB_DIR/cap_sf19_merged.o" | cut -f1))"
file "$LIB_DIR/cap_sf19_merged.o"
