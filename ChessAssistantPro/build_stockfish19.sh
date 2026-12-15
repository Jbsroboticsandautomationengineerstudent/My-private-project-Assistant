#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
SOURCE_DIR=.build-sources/stockfish19
CACHE_DIR=.asset-cache/stockfish19
LIB_DIR=.asset-cache/lib
NET_NAME=nn-1a298aa575a0.nnue
NET_URL="https://tests.stockfishchess.org/api/nn/$NET_NAME"
mkdir -p "$CACHE_DIR" "$LIB_DIR" .build-sources

sha_cmd() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -c 1-12
  else
    sha256sum "$1" | cut -c 1-12
  fi
}

verify_net() {
  [[ -f "$1" ]] && [[ "$(sha_cmd "$1")" == 1a298aa575a0 ]]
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

# Detect platform and set toolchain paths
OS=$(uname -s)
if [[ "$OS" == "Linux" ]]; then
  : "${THEOS:?THEOS not set}"
  # Auto-detect SDK
  SDK=$(ls -d "$THEOS"/sdks/iPhoneOS*.sdk 2>/dev/null | sort -V | tail -1)
  [[ -n "$SDK" ]] || { echo "ERROR: No iPhoneOS SDK in $THEOS/sdks/" >&2; exit 1; }
  # Auto-detect toolchain bin directory and tool names
  echo "==> Toolchain detection (THEOS=$THEOS)"
  echo "    toolchain/ top-level:"
  ls "$THEOS/toolchain/" 2>&1 || echo "    (no toolchain dir)"
  echo "    toolchain/linux/:"
  ls "$THEOS/toolchain/linux/" 2>&1 || echo "    (no linux dir)"
  echo "    toolchain/linux/iphone/:"
  ls "$THEOS/toolchain/linux/iphone/" 2>&1 || echo "    (no iphone dir)"
  echo "    toolchain/linux/iphone/bin/:"
  ls "$THEOS/toolchain/linux/iphone/bin/" 2>&1 | head -20 || echo "    (no bin dir)"
  echo "    find clang*:"
  find "$THEOS/toolchain" -name 'clang*' \( -type f -o -type l \) 2>/dev/null | head -15 || echo "    (none)"
  TOOLCHAIN_BIN=""
  for d in "$THEOS/toolchain/linux/iphone/bin" "$THEOS/toolchain/linux/iphone/usr/bin"; do
    if [[ -x "$d/clang++" ]] || ls "$d"/arm64-apple-darwin*-clang++ >/dev/null 2>&1; then
      TOOLCHAIN_BIN="$d"
      break
    fi
  done
  [[ -n "$TOOLCHAIN_BIN" ]] || { echo "ERROR: No iOS cross-compiler in THEOS toolchain" >&2; exit 1; }
  # Determine tool names (with or without arch prefix)
  if [[ -x "$TOOLCHAIN_BIN/clang++" ]]; then
    CXX="$TOOLCHAIN_BIN/clang++"
    AR="$TOOLCHAIN_BIN/ar"
    LD="$TOOLCHAIN_BIN/ld"
    NM="$TOOLCHAIN_BIN/nm"
  else
    PREFIX=$(ls "$TOOLCHAIN_BIN"/arm64-apple-darwin*-clang++ 2>/dev/null | head -1 | sed 's/-clang++$//' | xargs basename)
    CXX="$TOOLCHAIN_BIN/${PREFIX}-clang++"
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
  AR=$(xcrun --find ar)
  LD=$(xcrun --sdk iphoneos --find ld)
  NM=$(xcrun --find nm)
  TARGET_FLAGS="-target arm64-apple-ios17.0 -isysroot $SDK"
  NPROC=$(sysctl -n hw.ncpu)
  SED_INPLACE=(sed -i '')
fi

echo "CXX=$CXX  AR=$AR  LD=$LD  NM=$NM"
echo "SDK=$SDK"

# Rename main() so it can coexist in a dylib without symbol collision
"${SED_INPLACE[@]}" 's/^int main(int argc/int cap_sf19_main(int argc/' "$SOURCE_DIR/src/main.cpp"

# Copy our entry-point wrapper into the source tree
cp cap_sf19_entry.cpp "$SOURCE_DIR/src/"

# Compile all .cpp files directly to .o — NO standalone executable link, NO LTO.
SRCDIR="$SOURCE_DIR/src"
CXXFLAGS="-std=c++17 -O3 -DNDEBUG -fPIE -fno-lto -fvisibility=hidden -fvisibility-inlines-hidden $TARGET_FLAGS -I$SRCDIR"

CPPS=()
while IFS= read -r -d '' f; do
  CPPS+=("$f")
done < <(find "$SRCDIR" -maxdepth 1 -name '*.cpp' ! -name 'cap_dummy_main.cpp' -print0)

echo "Compiling ${#CPPS[@]} Stockfish 19 source files (${NPROC} parallel)..."
for f in "${CPPS[@]}"; do
  base=$(basename "$f" .cpp)
  $CXX $CXXFLAGS -c "$f" -o "$SRCDIR/$base.o" &
done
wait

# Archive all .o files into a raw static library
find "$SRCDIR" -maxdepth 1 -name '*.o' ! -name 'cap_dummy_main.o' -print0 \
  | xargs -0 $AR rcs "$LIB_DIR/libcap_sf19_raw.a"

# Merge into a single relocatable .o with all internal symbols localized.
$LD -r -arch arm64 -o "$LIB_DIR/cap_sf19_merged.o" \
  -all_load "$LIB_DIR/libcap_sf19_raw.a" \
  -exported_symbol _cap_sf19_run \
  -exported_symbol _cap_sf19_main
rm -f "$LIB_DIR/libcap_sf19_raw.a"

# Assert only intended symbols are externally visible
LEAKED=$($NM -gU "$LIB_DIR/cap_sf19_merged.o" | grep -v -E '_cap_sf19_(run|main)' || true)
if [[ -n "$LEAKED" ]]; then
  echo "ERROR: Leaked symbols in cap_sf19_merged.o:" >&2
  echo "$LEAKED" >&2
  exit 1
fi
echo "Symbol check passed — only _cap_sf19_run and _cap_sf19_main exported"

echo "Built cap_sf19_merged.o ($(du -h "$LIB_DIR/cap_sf19_merged.o" | cut -f1))"
file "$LIB_DIR/cap_sf19_merged.o"
