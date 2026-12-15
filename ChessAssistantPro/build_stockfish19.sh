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
  SDK=$(ls -d "$THEOS"/sdks/iPhoneOS*.sdk 2>/dev/null | sort -V | tail -1)
  [[ -n "$SDK" ]] || { echo "ERROR: No iPhoneOS SDK in $THEOS/sdks/" >&2; exit 1; }
  TOOLCHAIN_BIN="$THEOS/toolchain/linux/iphone/bin"
  chmod +x "$TOOLCHAIN_BIN/"* 2>/dev/null || true
  [[ -x "$TOOLCHAIN_BIN/clang++" ]] || { echo "ERROR: clang++ not executable at $TOOLCHAIN_BIN/clang++" >&2; exit 1; }
  CXX="$TOOLCHAIN_BIN/clang++"
  AR="$TOOLCHAIN_BIN/ar"
  LD="$TOOLCHAIN_BIN/ld"
  NM="$TOOLCHAIN_BIN/nm"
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

# Rename main() — ensure signature is (int argc, char** argv) for stable mangling
"${SED_INPLACE[@]}" -E 's/\bint[[:space:]]+main[[:space:]]*\([^)]*\)/int cap_sf19_main(int argc, char** argv)/' "$SOURCE_DIR/src/main.cpp"
grep -q 'cap_sf19_main(' "$SOURCE_DIR/src/main.cpp" || { echo "ERROR: main() rename failed in main.cpp" >&2; exit 1; }

# Copy our entry-point wrapper into the source tree
cp cap_sf19_entry.cpp "$SOURCE_DIR/src/"

# Compile all .cpp files recursively — includes nnue/, nnue/features/, syzygy/
SRCDIR="$SOURCE_DIR/src"
CXXFLAGS="-std=c++17 -O3 -DNDEBUG -fPIE -fno-lto -fvisibility=hidden -fvisibility-inlines-hidden $TARGET_FLAGS -I$SRCDIR"

CPPS=()
while IFS= read -r -d '' f; do
  CPPS+=("$f")
done < <(find "$SRCDIR" -name '*.cpp' ! -name 'cap_dummy_main.cpp' -print0)

echo "Compiling ${#CPPS[@]} Stockfish 19 source files (${NPROC} parallel)..."
for f in "${CPPS[@]}"; do
  ofile="${f%.cpp}.o"
  $CXX $CXXFLAGS -c "$f" -o "$ofile" &
done
wait

# Archive all .o files into a raw static library
find "$SRCDIR" -name '*.o' ! -name 'cap_dummy_main.o' -print0 \
  | xargs -0 $AR rcs "$LIB_DIR/libcap_sf19_raw.a"

# Merge into a single relocatable .o with all internal symbols localized.
$LD -r -arch arm64 -o "$LIB_DIR/cap_sf19_merged.o" \
  -all_load "$LIB_DIR/libcap_sf19_raw.a" \
  -exported_symbol _cap_sf19_run
rm -f "$LIB_DIR/libcap_sf19_raw.a"

# Assert only the entry-point wrapper is externally visible
LEAKED=$($NM -gU "$LIB_DIR/cap_sf19_merged.o" | grep -v '_cap_sf19_run' || true)
if [[ -n "$LEAKED" ]]; then
  echo "ERROR: Leaked symbols in cap_sf19_merged.o:" >&2
  echo "$LEAKED" >&2
  exit 1
fi
echo "Symbol check passed — only _cap_sf19_run exported"

UNDEF=$($NM -u "$LIB_DIR/cap_sf19_merged.o" | grep -E 'Stockfish|cap_sf19_main' || true)
if [[ -n "$UNDEF" ]]; then
  echo "ERROR: Critical undefined symbols in cap_sf19_merged.o:" >&2
  echo "$UNDEF" >&2
  exit 1
fi

echo "Built cap_sf19_merged.o ($(du -h "$LIB_DIR/cap_sf19_merged.o" | cut -f1))"
file "$LIB_DIR/cap_sf19_merged.o"
