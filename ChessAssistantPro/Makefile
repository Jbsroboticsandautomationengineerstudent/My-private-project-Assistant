# Tweak.xm is plain Objective-C++. Build directly with the selected Xcode.
# No implicit layout staging, Theos post-processing or bundled host libraries.
SHELL := /bin/bash
BUILD := .theos/pure-maia
TWEAK := ChessAssistantPro
DYLIB := $(BUILD)/$(TWEAK).dylib
DEB := packages/$(TWEAK).deb
WARN := -Wall -Wextra -Wpedantic -Werror
IOS := xcrun --sdk iphoneos clang++
HOST := xcrun --sdk macosx clang++

.PHONY: all test package
all: $(DYLIB)

test:
	@mkdir -p $(BUILD)
	@set -eu; for name in board_rules engine_pipeline; do \
	  $(HOST) -std=c++20 -O2 $(WARN) ../tests/$$name.cpp -o $(BUILD)/$$name; \
	  $(BUILD)/$$name; \
	done

$(DYLIB): Tweak.xm CAPChessBoard.hpp CAPMaiaEngine.hpp CAPPosition.hpp substrate.tbd Makefile
	@mkdir -p $(BUILD)
	@test "$$(xcrun --sdk iphoneos --show-sdk-version | cut -d. -f1)" -ge 17
	$(IOS) -arch arm64 -miphoneos-version-min=17.0 -std=c++20 $(WARN) \
	  -Oz -fvisibility=hidden -fobjc-arc -fblocks -dynamiclib \
	  -framework Foundation -framework UIKit -framework CoreML -framework QuartzCore \
	  -Wl,-dead_strip,-x,-install_name,@rpath/$(TWEAK).dylib,-rpath,@executable_path/Frameworks \
	  -x objective-c++ Tweak.xm -x none substrate.tbd -o $@
	codesign --force --sign - --timestamp=none $@
	codesign --verify $@
	@test "$$(xcrun lipo -archs $@)" = arm64
	@xcrun otool -L $@ | grep -F '@rpath/CydiaSubstrate.framework/CydiaSubstrate'

package: $(DYLIB)
	python3 package.py $(DYLIB) $(DEB)
