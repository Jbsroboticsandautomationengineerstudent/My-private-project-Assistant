TARGET = iphone:clang:latest:17.0
ARCHS = arm64
INSTALL_TARGET_PROCESSES = Chess

include $(THEOS)/makefiles/common.mk

TWEAK_NAME = ChessAssistantPro
ChessAssistantPro_FILES = Tweak.xm
ChessAssistantPro_FRAMEWORKS = Foundation UIKit CoreML QuartzCore
ChessAssistantPro_LIBRARIES = substrate
ChessAssistantPro_CFLAGS = -fobjc-arc -fblocks \
  -Wno-error=unused-function -Wno-error=unused-variable -Wno-error=unused-but-set-variable
ChessAssistantPro_CCFLAGS = -std=c++17 \
  -Wno-error=unused-function -Wno-error=unused-variable -Wno-error=unused-but-set-variable

include $(THEOS_MAKE_PATH)/tweak.mk
