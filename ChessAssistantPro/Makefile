TARGET = iphone:clang:latest:17.0
# The official ONNX Runtime iOS framework contains arm64 only. arm64e
# devices can run the arm64 slice; linking a separate arm64e slice fails.
ARCHS = arm64
INSTALL_TARGET_PROCESSES = Chess

# Optional checksum override when the Hugging Face metadata API is unavailable.
export MAIA79_ONNX_SHA256

include $(THEOS)/makefiles/common.mk

TWEAK_NAME = ChessAssistantPro
ChessAssistantPro_FILES = Tweak.xm
ChessAssistantPro_FRAMEWORKS = Foundation UIKit CoreML QuartzCore
ChessAssistantPro_LIBRARIES = substrate z sqlite3
ChessAssistantPro_CFLAGS = -fobjc-arc -fblocks -I$(CURDIR)/.asset-cache/ort/ios-arm64/onnxruntime.framework/Headers \
  -Wno-error=unused-function -Wno-error=unused-variable -Wno-error=unused-but-set-variable
ChessAssistantPro_CCFLAGS = -std=c++17 \
  -Wno-error=unused-function -Wno-error=unused-variable -Wno-error=unused-but-set-variable
ChessAssistantPro_LDFLAGS = -F$(CURDIR)/.asset-cache/ort/ios-arm64 -framework onnxruntime \
  -Xlinker -rpath -Xlinker @executable_path/Frameworks \
  $(CURDIR)/.asset-cache/lib/cap_sf19_merged.o \
  $(CURDIR)/.asset-cache/lib/cap_triumviratus_merged.o

include $(THEOS_MAKE_PATH)/tweak.mk

.PHONY: assets
assets:
	@python3 prepare_assets.py
	@bash build_stockfish19.sh
	@bash build_triumviratus.sh

# Download before compilation so the ONNX Runtime headers and library exist.
before-all::
	@python3 prepare_assets.py
	@bash build_stockfish19.sh
	@bash build_triumviratus.sh

# After linking, rewrite the dylib's ORT reference from the build-time
# @rpath to @executable_path/Frameworks/ so it resolves inside the app
# bundle when sideloaded (no jailbreak runtime paths).
after-stage::
	@if [ "$$(uname -s)" = "Linux" ]; then \
		INT=""; \
		for d in "$(THEOS)/toolchain/linux/iphone/bin" "$(THEOS)/toolchain/linux/iphone/usr/bin"; do \
			if [ -x "$$d/install_name_tool" ]; then INT="$$d/install_name_tool"; break; fi; \
			for f in "$$d"/arm64-apple-darwin*-install_name_tool; do \
				[ -x "$$f" ] && INT="$$f" && break 2; \
			done; \
		done; \
		[ -n "$$INT" ] || { echo "ERROR: install_name_tool not found in THEOS toolchain"; exit 1; }; \
		"$$INT" -change @rpath/onnxruntime.framework/onnxruntime \
			@executable_path/Frameworks/onnxruntime.framework/onnxruntime \
			$(THEOS_STAGING_DIR)/Library/MobileSubstrate/DynamicLibraries/ChessAssistantPro.dylib; \
	else \
		install_name_tool -change @rpath/onnxruntime.framework/onnxruntime \
			@executable_path/Frameworks/onnxruntime.framework/onnxruntime \
			$(THEOS_STAGING_DIR)/Library/MobileSubstrate/DynamicLibraries/ChessAssistantPro.dylib; \
	fi
	@echo "Rewritten ORT load path to @executable_path/Frameworks/"
	@mkdir -p "layout/Library/Application Support/ChessAssistantPro"
	@for f in jb18_openings.json jb18_masterbook.json jb18_instinct.json jb18_weights.json; do \
		if [ -f "../JerichBrylle18/$$f" ]; then \
			cp "../JerichBrylle18/$$f" "layout/Library/Application Support/ChessAssistantPro/$$f"; \
			echo "Bundled $$f"; \
		else \
			echo "WARNING: JerichBrylle18/$$f not found"; \
		fi; \
	done
