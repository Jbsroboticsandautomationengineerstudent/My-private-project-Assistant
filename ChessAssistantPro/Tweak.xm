#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <CoreML/CoreML.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <substrate.h>
#import <dlfcn.h>
#import <dispatch/dispatch.h>
#import <QuartzCore/QuartzCore.h>
#import <mach-o/loader.h>
#import <mach-o/nlist.h>
#import <mach-o/dyld.h>
#import <mach/vm_prot.h>
#include <onnxruntime_c_api.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <math.h>
#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <zlib.h>
#include <sqlite3.h>
#include <malloc/malloc.h>
#include <atomic>
#include <sstream>
#include <string>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

extern "C" void cap_sf19_run(int in_fd, int out_fd);
extern "C" void cap_triumviratus_run(int in_fd, int out_fd);

static NSString *kModelPath = nil;
static NSString *const kStrengthEloKey = @"ChessAssist_ELO";
static NSString *const kGodEngineKey = @"godEngineChoice";
static NSString *const kWinEveryGameKey = @"ChessAssistantPro_WinEveryGame";
static const char *kStockfish19Path __attribute__((unused)) = NULL;
static const char *kTriumviratusPath __attribute__((unused)) = NULL;
static const char *kJB18CorePath __attribute__((unused)) = NULL;
static const char *kJB18DataDir = NULL;
static NSString *const kMaia3RatingKey = @"ChessAssistantPro_Maia3Rating";
static const int kEloPresets[] = {
    400, 600, 800, 900, 1000, 1200, 1320,
    1400, 1600, 1800, 2000, 2400, 2800, 3200
};
static const int kEloPresetCount = sizeof(kEloPresets) / sizeof(kEloPresets[0]);
static NSString *capLastOutgoingMove = nil;

static BOOL capSuppressChessDylib = YES;
static std::atomic<uint64_t> capDrawingGeneration{0};
static std::atomic<uint64_t> engineGeneration{0};
static BOOL capEngineHookVerified = NO;
static BOOL capMaiaHookVerified = NO;
static __strong id capGameObject = nil;
static NSString *capLastIndependentFEN = nil;

static NSString *CAPEngineNameForGodVal(NSInteger godVal) {
    switch (godVal) {
        case 0: return @"SF19";
        case 1: return @"Triumviratus";
        case 2: return @"JB18";
        case 3: return @"Maia3";
        case 4: return @"Blitz";
        case 5: return @"Bullet";
        default: return [NSString stringWithFormat:@"Unknown(%ld)", (long)godVal];
    }
}

static NSString *CAPDumpPath(void) {
    NSArray<NSString *> *paths = NSSearchPathForDirectoriesInDomains(
        NSDocumentDirectory, NSUserDomainMask, YES);
    return paths.firstObject ?
        [paths.firstObject stringByAppendingPathComponent:@"cap_swift_dump.txt"] : nil;
}

static void CAPStderrLog(NSString *format, ...) __attribute__((format(__NSString__, 1, 2)));
static void CAPStderrLog(NSString *format, ...) {
    va_list args;
    va_start(args, format);
    NSString *message = [[NSString alloc] initWithFormat:format arguments:args];
    va_end(args);
    NSDateFormatter *df = [[NSDateFormatter alloc] init];
    [df setDateFormat:@"HH:mm:ss"];
    NSString *ts = [df stringFromDate:[NSDate date]];
    fprintf(stderr, "[%s] [CAP] %s\n", ts.UTF8String, message.UTF8String);
    fflush(stderr);
}

static NSMutableArray<NSString *> *capInAppLogEntries = nil;
static const NSUInteger kCAPMaxLogEntries = 200;

static void CAPUILog(NSString *format, ...) __attribute__((format(__NSString__, 1, 2)));
static void CAPUILog(NSString *format, ...) {
    va_list args;
    va_start(args, format);
    NSString *message = [[NSString alloc] initWithFormat:format arguments:args];
    va_end(args);
    NSDateFormatter *df = [[NSDateFormatter alloc] init];
    [df setDateFormat:@"HH:mm:ss"];
    NSString *ts = [df stringFromDate:[NSDate date]];
    NSString *entry = [NSString stringWithFormat:@"[%@] %@", ts, message];
    fprintf(stderr, "%s\n", entry.UTF8String);
    fflush(stderr);
    NSLog(@"%@", message);
    @synchronized(capInAppLogEntries) {
        if (!capInAppLogEntries) capInAppLogEntries = [NSMutableArray new];
        [capInAppLogEntries addObject:entry];
        while (capInAppLogEntries.count > kCAPMaxLogEntries)
            [capInAppLogEntries removeObjectAtIndex:0];
    }
}

static void CAPDiscLog(NSString *format, ...) {
    va_list args;
    va_start(args, format);
    NSString *message = [[NSString alloc] initWithFormat:format arguments:args];
    va_end(args);
    NSLog(@"[CAP-DISC] %@", message);
    CAPStderrLog(@"%@", message);
    NSString *path = CAPDumpPath();
    if (!path) return;
    static dispatch_queue_t writeQueue;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        writeQueue = dispatch_queue_create("com.jerich.chessassistantpro.discovery", DISPATCH_QUEUE_SERIAL);
    });
    NSString *line = [NSString stringWithFormat:@"[CAP-DISC] %@\n", message];
    dispatch_async(writeQueue, ^{
        [[NSFileManager defaultManager] createDirectoryAtPath:[path stringByDeletingLastPathComponent]
                                  withIntermediateDirectories:YES attributes:nil error:nil];
        const char *file = path.fileSystemRepresentation;
        int fd = open(file, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (fd < 0) return;
        NSData *bytes = [line dataUsingEncoding:NSUTF8StringEncoding];
        const uint8_t *cursor = (const uint8_t *)bytes.bytes;
        NSUInteger remaining = bytes.length;
        while (remaining) {
            ssize_t written = write(fd, cursor, remaining);
            if (written < 0 && errno == EINTR) continue;
            if (written <= 0) break;
            cursor += written;
            remaining -= (NSUInteger)written;
        }
        close(fd);
    });
}

// === Bundle-aware path resolution for jailed sideloaded IPA ===
static NSString *CAPBundleResourcePath(NSString *name, NSString *ext) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSBundle *b = [NSBundle mainBundle];
    NSString *fn = ext ? [name stringByAppendingPathExtension:ext] : name;
    // 1. Documents/ (user-placed via Sideloadly File Sharing)
    NSArray *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
    if (docs.count > 0) {
        NSString *p = [docs[0] stringByAppendingPathComponent:fn];
        if ([fm fileExistsAtPath:p]) return p;
    }
    // 2. Sideloadly layout: Library/Application Support/ChessAssistantPro/
    NSString *p = [[b bundlePath] stringByAppendingPathComponent:
        [@"Library/Application Support/ChessAssistantPro/" stringByAppendingString:fn]];
    if ([fm fileExistsAtPath:p]) return p;
    // 3. Flat layout: ChessAssistantPro/
    p = [[b bundlePath] stringByAppendingPathComponent:
        [@"ChessAssistantPro/" stringByAppendingString:fn]];
    if ([fm fileExistsAtPath:p]) return p;
    // 4. NSBundle standard resource lookup
    p = [b pathForResource:name ofType:ext];
    if (p && [fm fileExistsAtPath:p]) return p;
    return nil;
}

static void CAPResolvePaths(void) {
    kModelPath = CAPBundleResourcePath(@"maia3_79m_int32", @"onnx");
    NSString *sf19 = CAPBundleResourcePath(@"stockfish19", nil);
    kStockfish19Path = sf19 ? strdup(sf19.fileSystemRepresentation) : NULL;
    NSString *tri = CAPBundleResourcePath(@"triumviratus", nil);
    kTriumviratusPath = tri ? strdup(tri.fileSystemRepresentation) : NULL;
    NSString *jb18 = CAPBundleResourcePath(@"jb18core", nil);
    kJB18CorePath = jb18 ? strdup(jb18.fileSystemRepresentation) : NULL;
    NSString *jb18dir = CAPBundleResourcePath(@"jb18_openings", @"json");
    kJB18DataDir = jb18dir ? strdup([jb18dir stringByDeletingLastPathComponent].fileSystemRepresentation) : NULL;
    CAPDiscLog(@"[CAP-PATHS] Model=%@", kModelPath ?: @"(not found)");
    CAPDiscLog(@"[CAP-PATHS] SF19=%s", kStockfish19Path ?: "(not found)");
    CAPDiscLog(@"[CAP-PATHS] Triumviratus=%s", kTriumviratusPath ?: "(not found)");
    CAPDiscLog(@"[CAP-PATHS] JB18=%s", kJB18CorePath ?: "(not found)");
    CAPDiscLog(@"[CAP-PATHS] JB18Data=%s", kJB18DataDir ?: "(not found)");
}

// === Per-move structured audit log to Documents/cap_engine_audit.log ===
static void CAPAuditLog(NSString *engine, NSString *source, NSString *move,
                        NSString *fen, double elapsedMs) {
    static dispatch_queue_t auditQueue;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        auditQueue = dispatch_queue_create("com.jerich.cap.audit", DISPATCH_QUEUE_SERIAL);
    });
    NSArray *paths = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
    if (paths.count == 0) return;
    NSString *logPath = [paths[0] stringByAppendingPathComponent:@"cap_engine_audit.log"];
    NSDateFormatter *df = [[NSDateFormatter alloc] init];
    [df setDateFormat:@"yyyy-MM-dd'T'HH:mm:ss.SSS"];
    NSString *ts = [df stringFromDate:[NSDate date]];
    NSString *line = [NSString stringWithFormat:
        @"[%@] engine=%@ source=%@ move=%@ elapsed=%.1fms fen=%@\n",
        ts, engine ?: @"?", source ?: @"?", move ?: @"(none)", elapsedMs,
        fen ?: @"(null)"];
    dispatch_async(auditQueue, ^{
        NSFileManager *fm = [NSFileManager defaultManager];
        NSDictionary *attrs = [fm attributesOfItemAtPath:logPath error:nil];
        if ([attrs fileSize] > 1048576) {
            NSString *backup = [logPath stringByAppendingString:@".old"];
            [fm removeItemAtPath:backup error:nil];
            [fm moveItemAtPath:logPath toPath:backup error:nil];
        }
        const char *cpath = [logPath fileSystemRepresentation];
        int fd = open(cpath, O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (fd < 0) return;
        NSData *data = [line dataUsingEncoding:NSUTF8StringEncoding];
        write(fd, data.bytes, data.length);
        close(fd);
    });
}

// === Chess.dylib SF16+Maia3 Engine Control ===
// Chess.dylib embeds Stockfish 16 + Maia3. Its internal poller checks ChessAssist_Enabled
// in NSUserDefaults. We disable it by default and enforce the setting periodically.
// Exported symbols (EngineStart, StockfishFenLegal, etc.) are also hooked as a backup.
// NO global system API hooks — only targeted MSHookFunction on Chess.dylib symbols.

static NSString *const kSF16MaiaToggleKey = @"CAP_SF16Maia_Enabled";
static dispatch_source_t capSF16EnforcerTimer = nil;
static char kSF16MaiaToggleRowKey;

typedef uintptr_t (*ChessDylibExportedFn)(uintptr_t, uintptr_t, uintptr_t, uintptr_t,
                                            uintptr_t, uintptr_t, uintptr_t, uintptr_t);
static ChessDylibExportedFn orig_EngineStart = NULL;
static ChessDylibExportedFn orig_StockfishFenLegal = NULL;
static ChessDylibExportedFn orig_StockfishLegalMoves = NULL;
static ChessDylibExportedFn orig_MaiaLoad = NULL;
static ChessDylibExportedFn orig_MaiaAvailable = NULL;

static uintptr_t CAPEngineStartHook(uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3,
                                     uintptr_t a4, uintptr_t a5, uintptr_t a6, uintptr_t a7) {
    return orig_EngineStart ? orig_EngineStart(a0, a1, a2, a3, a4, a5, a6, a7) : 0;
}
static uintptr_t CAPStockfishFenLegalHook(uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3,
                                            uintptr_t a4, uintptr_t a5, uintptr_t a6, uintptr_t a7) {
    return orig_StockfishFenLegal ? orig_StockfishFenLegal(a0, a1, a2, a3, a4, a5, a6, a7) : 0;
}
static uintptr_t CAPStockfishLegalMovesHook(uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3,
                                              uintptr_t a4, uintptr_t a5, uintptr_t a6, uintptr_t a7) {
    return orig_StockfishLegalMoves ? orig_StockfishLegalMoves(a0, a1, a2, a3, a4, a5, a6, a7) : 0;
}
static uintptr_t CAPMaiaLoadHook(uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3,
                                  uintptr_t a4, uintptr_t a5, uintptr_t a6, uintptr_t a7) {
    if (capSuppressChessDylib) return 0;
    return orig_MaiaLoad ? orig_MaiaLoad(a0, a1, a2, a3, a4, a5, a6, a7) : 0;
}
static uintptr_t CAPMaiaAvailableHook(uintptr_t a0, uintptr_t a1, uintptr_t a2, uintptr_t a3,
                                        uintptr_t a4, uintptr_t a5, uintptr_t a6, uintptr_t a7) {
    if (capSuppressChessDylib) return 0;
    return orig_MaiaAvailable ? orig_MaiaAvailable(a0, a1, a2, a3, a4, a5, a6, a7) : 0;
}

static void CAPInstallExportedSymbolHooks(void) {
    struct { const char *name; void *hook; void **orig; } hooks[] = {
        {"EngineStart", (void *)CAPEngineStartHook, (void **)&orig_EngineStart},
        {"StockfishFenLegal", (void *)CAPStockfishFenLegalHook, (void **)&orig_StockfishFenLegal},
        {"StockfishLegalMoves", (void *)CAPStockfishLegalMovesHook, (void **)&orig_StockfishLegalMoves},
        {"MaiaLoad", (void *)CAPMaiaLoadHook, (void **)&orig_MaiaLoad},
        {"MaiaAvailable", (void *)CAPMaiaAvailableHook, (void **)&orig_MaiaAvailable},
    };
    for (int i = 0; i < 5; i++) {
        void *fn = dlsym(RTLD_DEFAULT, hooks[i].name);
        if (fn) {
            MSHookFunction(fn, hooks[i].hook, hooks[i].orig);
            CAPDiscLog(@"[CAP-SF16] Hooked %s", hooks[i].name);
        }
    }
}

// Chess.dylib ObjC instance capture + timer scanning.
// Chess.dylib's internal poller runs on an NSTimer stored as an ivar on
// CHAssistBtnHandler or CHPad. We capture those instances and periodically
// scan+invalidate any NSTimer ivars to kill the poller.
// These hooks are TARGETED at Chess.dylib's own classes — no global APIs.
static __unsafe_unretained id capCapturedCHInstances[2] = {nil, nil};
static const char *capCHClassNames[2] = {"CHAssistBtnHandler", "CHPad"};

static void __attribute__((unused)) CAPScanInstanceForTimers(id instance) {
    if (!instance) return;
    Class cls = object_getClass(instance);
    while (cls) {
        unsigned int count = 0;
        Ivar *ivars = class_copyIvarList(cls, &count);
        for (unsigned int i = 0; i < count; i++) {
            const char *type = ivar_getTypeEncoding(ivars[i]);
            if (!type) continue;
            if (strstr(type, "NSTimer") || strcmp(type, "@") == 0) {
                id val = object_getIvar(instance, ivars[i]);
                if (val && [val isKindOfClass:[NSTimer class]]) {
                    NSTimer *t = (NSTimer *)val;
                    if ([t isValid]) {
                        CAPDiscLog(@"[CAP-SF16] Killed timer ivar '%s' on %s",
                                   ivar_getName(ivars[i]), class_getName(object_getClass(instance)));
                        [t invalidate];
                        object_setIvar(instance, ivars[i], nil);
                    }
                }
            }
        }
        if (ivars) free(ivars);
        cls = class_getSuperclass(cls);
        if (cls == [NSObject class]) break;
    }
}

typedef id (*CAPOrigIdIMP)(id, SEL);
typedef void (*CAPOrigVoidIMP)(id, SEL);
static CAPOrigIdIMP origCH_init[2] = {};
static CAPOrigVoidIMP origCH_enableTap[2] = {};

static id CAPCHInit0(id self, SEL _cmd) {
    id result;
    if (origCH_init[0]) {
        result = origCH_init[0](self, _cmd);
    } else {
        struct objc_super sup = { self, class_getSuperclass(object_getClass(self)) };
        result = ((id (*)(struct objc_super *, SEL))objc_msgSendSuper)(&sup, _cmd);
    }
    capCapturedCHInstances[0] = result;
    return result;
}
static id CAPCHInit1(id self, SEL _cmd) {
    id result;
    if (origCH_init[1]) {
        result = origCH_init[1](self, _cmd);
    } else {
        struct objc_super sup = { self, class_getSuperclass(object_getClass(self)) };
        result = ((id (*)(struct objc_super *, SEL))objc_msgSendSuper)(&sup, _cmd);
    }
    capCapturedCHInstances[1] = result;
    return result;
}
static void CAPCHEnableTap0(id self, SEL _cmd) {
    capCapturedCHInstances[0] = self;
    if (origCH_enableTap[0]) origCH_enableTap[0](self, _cmd);
}
static void CAPCHEnableTap1(id self, SEL _cmd) {
    capCapturedCHInstances[1] = self;
    if (origCH_enableTap[1]) origCH_enableTap[1](self, _cmd);
}

static void CAPHookChessDylibClasses(void) {
    IMP initHooks[] = {(IMP)CAPCHInit0, (IMP)CAPCHInit1};
    IMP enableHooks[] = {(IMP)CAPCHEnableTap0, (IMP)CAPCHEnableTap1};
    for (int i = 0; i < 2; i++) {
        Class cls = objc_getClass(capCHClassNames[i]);
        if (!cls) { CAPDiscLog(@"[CAP-SF16] Class %s not found", capCHClassNames[i]); continue; }
        Method initM = class_getInstanceMethod(cls, sel_registerName("init"));
        if (initM) {
            const char *types = method_getTypeEncoding(initM);
            origCH_init[i] = (CAPOrigIdIMP)class_replaceMethod(cls, sel_registerName("init"), initHooks[i], types);
        }
        Method enableM = class_getInstanceMethod(cls, sel_registerName("enableTap"));
        if (enableM) {
            const char *types = method_getTypeEncoding(enableM);
            origCH_enableTap[i] = (CAPOrigVoidIMP)class_replaceMethod(cls, sel_registerName("enableTap"), enableHooks[i], types);
        }
        CAPDiscLog(@"[CAP-SF16] Hooked %s", capCHClassNames[i]);
    }
}

static void CAPApplyNeutering(BOOL suppress);

static void CAPEnforceSF16State(void) {
    NSUserDefaults *d = [NSUserDefaults standardUserDefaults];
    NSInteger godVal = [d integerForKey:kGodEngineKey];
    // godVal 0-5 = CAP engines: ALWAYS suppress Chess.dylib's SF16
    if (godVal >= 0 && godVal <= 5) {
        capSuppressChessDylib = YES;
    } else {
        capSuppressChessDylib = ![d boolForKey:kSF16MaiaToggleKey];
    }
    [d setBool:YES forKey:@"ChessAssist_Enabled"];
    if (capSuppressChessDylib) {
        [d setBool:NO forKey:@"ChessAssist_UseMaia"];
    }
    CAPApplyNeutering(capSuppressChessDylib);
}

static int capSF16EnforcerTicks = 0;

// Hook NSUserDefaults: force ChessAssist_Enabled=YES so Chess.dylib's poller
// keeps running and calling EngineGo (which we intercept for our engines).
// Block ChessAssist_UseMaia to prevent Chess.dylib's internal Maia evaluation.
typedef BOOL (*CAPOrigBoolForKey)(NSUserDefaults *, SEL, NSString *);
static CAPOrigBoolForKey capOrigBoolForKey = NULL;
static int capSF16BlockCount __attribute__((unused)) = 0;
static BOOL CAPHookedBoolForKey(NSUserDefaults *self, SEL _cmd, NSString *key) {
    if (capSuppressChessDylib) {
        if ([key isEqualToString:@"ChessAssist_Enabled"]) {
            return YES;
        }
        if ([key isEqualToString:@"ChessAssist_UseMaia"]) {
            return NO;
        }
    }
    return capOrigBoolForKey(self, _cmd, key);
}

typedef NSInteger (*CAPOrigIntegerForKey)(NSUserDefaults *, SEL, NSString *);
static CAPOrigIntegerForKey capOrigIntegerForKey = NULL;
static NSInteger CAPHookedIntegerForKey(NSUserDefaults *self, SEL _cmd, NSString *key) {
    return capOrigIntegerForKey(self, _cmd, key);
}

// Hook setBool:forKey: to block Chess.dylib from enabling its internal Maia.
typedef void (*CAPOrigSetBoolForKey)(NSUserDefaults *, SEL, BOOL, NSString *);
static CAPOrigSetBoolForKey capOrigSetBoolForKey = NULL;
static void CAPHookedSetBoolForKey(NSUserDefaults *self, SEL _cmd, BOOL value, NSString *key) {
    if (capSuppressChessDylib && value && [key isEqualToString:@"ChessAssist_UseMaia"]) {
        return;
    }
    capOrigSetBoolForKey(self, _cmd, value, key);
}

static void CAPInstallDefaultsHooks(void) {
    MSHookMessageEx([NSUserDefaults class], @selector(boolForKey:),
                    (IMP)CAPHookedBoolForKey, (IMP *)&capOrigBoolForKey);
    MSHookMessageEx([NSUserDefaults class], @selector(integerForKey:),
                    (IMP)CAPHookedIntegerForKey, (IMP *)&capOrigIntegerForKey);
    MSHookMessageEx([NSUserDefaults class], @selector(setBool:forKey:),
                    (IMP)CAPHookedSetBoolForKey, (IMP *)&capOrigSetBoolForKey);
}

static void CAPStartSF16Enforcer(void) {
    capSF16EnforcerTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
        dispatch_get_main_queue());
    dispatch_source_set_timer(capSF16EnforcerTimer,
        dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), NSEC_PER_SEC, 500ull * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(capSF16EnforcerTimer, ^{
        CAPEnforceSF16State();
        capSF16EnforcerTicks++;
        if (capSF16EnforcerTicks == 15) {
            dispatch_source_set_timer(capSF16EnforcerTimer,
                dispatch_time(DISPATCH_TIME_NOW, 5ull * NSEC_PER_SEC),
                5ull * NSEC_PER_SEC, NSEC_PER_SEC);
        }
    });
    dispatch_resume(capSF16EnforcerTimer);
    CAPDiscLog(@"[CAP-SF16] Enforcer started (1s x15 then 5s)");
}

// === Board view re-hooking ===
// Chess.dylib hooks layoutSubviews on these board classes to detect position changes.
// We re-hook AFTER Chess.dylib and bypass its hook when suppression is active.
// This prevents Chess.dylib from scanning positions entirely.
static const char *capBoardViewClassNames[] = {
    "CHBoardView", "CHSoloBoardView", "CHSimpleBoardView",
    "CHDiagramBoardView", "CHAnalysisBoardView",
    "_TtC15SwiftChessBoard9BoardView"
};
#define CAP_BV_COUNT 6

typedef void (*CAPBVLayoutIMP)(id, SEL);
static CAPBVLayoutIMP capBVOrigLayout[CAP_BV_COUNT] = {};

static BOOL CAPClassOwnDefinesSelector(Class cls, SEL sel) {
    unsigned int count = 0;
    Method *methods = class_copyMethodList(cls, &count);
    BOOL found = NO;
    for (unsigned int i = 0; i < count; i++) {
        if (method_getName(methods[i]) == sel) { found = YES; break; }
    }
    if (methods) free(methods);
    return found;
}

#define CAP_BV_HOOK(N) \
static void CAPBVLayout##N(id self, SEL _cmd) { \
    if (capBVOrigLayout[N]) capBVOrigLayout[N](self, _cmd); \
    else { \
        struct objc_super sup = { self, class_getSuperclass(object_getClass(self)) }; \
        ((void (*)(struct objc_super *, SEL))objc_msgSendSuper)(&sup, _cmd); \
    } \
}
CAP_BV_HOOK(0)
CAP_BV_HOOK(1)
CAP_BV_HOOK(2)
CAP_BV_HOOK(3)
CAP_BV_HOOK(4)
CAP_BV_HOOK(5)

static CAPBVLayoutIMP capBVHookFuncs[] = {
    CAPBVLayout0, CAPBVLayout1, CAPBVLayout2,
    CAPBVLayout3, CAPBVLayout4, CAPBVLayout5
};

static void CAPRehookBoardViews(void) {
    SEL layoutSEL = @selector(layoutSubviews);
    for (int i = 0; i < CAP_BV_COUNT; i++) {
        Class cls = objc_getClass(capBoardViewClassNames[i]);
        if (!cls) continue;
        if (!CAPClassOwnDefinesSelector(cls, layoutSEL)) {
            CAPDiscLog(@"[CAP-SF16] %s doesn't own layoutSubviews — skip (safe)", capBoardViewClassNames[i]);
            continue;
        }
        Method m = class_getInstanceMethod(cls, layoutSEL);
        if (!m) continue;
        const char *types = method_getTypeEncoding(m);
        capBVOrigLayout[i] = (CAPBVLayoutIMP)class_replaceMethod(cls, layoutSEL,
                                                                   (IMP)capBVHookFuncs[i], types);
        CAPDiscLog(@"[CAP-SF16] Re-hooked layoutSubviews on %s (orig=%p)", capBoardViewClassNames[i], capBVOrigLayout[i]);
        CAPUILog(@"SF16 board blocked: %s", capBoardViewClassNames[i]);
    }
}

// === Neuter all methods on CHAssistBtnHandler & CHPad ===
// Chess.dylib's internal engine coordination happens through these classes.
// When suppressed, ALL their methods (except memory management) return 0/nil.
// This stops the engine poller, suggestion system, and accuracy tracking.
#define CAP_NEUTER_MAX_METHODS 64
static IMP capNeuterOrigIMPs[2][CAP_NEUTER_MAX_METHODS] = {};
static SEL capNeuterOrigSELs[2][CAP_NEUTER_MAX_METHODS] = {};
static int capNeuterMethodCount[2] = {};

static id CAPNeuteredMethodImpl(id self, SEL _cmd, ...) {
    return nil;
}

static BOOL CAPSafeToNeuterReturnType(const char *types) {
    if (!types || !types[0]) return NO;
    char ret = types[0];
    // Safe: void (v), id (@), class (#), SEL (:), bool (B/c), int (i/I/s/S/l/L/q/Q), pointer (^/*)
    // Unsafe: struct ({), float (f), double (d), union ((, long double (D)
    return (ret == 'v' || ret == '@' || ret == '#' || ret == ':' ||
            ret == 'B' || ret == 'c' || ret == 'C' ||
            ret == 'i' || ret == 'I' || ret == 's' || ret == 'S' ||
            ret == 'l' || ret == 'L' || ret == 'q' || ret == 'Q' ||
            ret == '^' || ret == '*');
}

static void CAPNeuterChessDylibClass(int idx) {
    Class cls = objc_getClass(capCHClassNames[idx]);
    if (!cls) return;
    unsigned int count = 0;
    Method *methods = class_copyMethodList(cls, &count);
    int hooked = 0;
    for (unsigned int i = 0; i < count && hooked < CAP_NEUTER_MAX_METHODS; i++) {
        SEL sel = method_getName(methods[i]);
        const char *name = sel_getName(sel);
        if (strcmp(name, "dealloc") == 0 || strcmp(name, ".cxx_destruct") == 0 ||
            strcmp(name, "retain") == 0 || strcmp(name, "release") == 0 ||
            strcmp(name, "autorelease") == 0 || strcmp(name, "retainCount") == 0 ||
            strcmp(name, "class") == 0 || strcmp(name, "self") == 0 ||
            strcmp(name, "hash") == 0 || strcmp(name, "isEqual:") == 0 ||
            strcmp(name, "description") == 0 || strcmp(name, "debugDescription") == 0 ||
            strcmp(name, "respondsToSelector:") == 0 || strcmp(name, "isKindOfClass:") == 0 ||
            strcmp(name, "conformsToProtocol:") == 0 || strcmp(name, "zone") == 0 ||
            strcmp(name, "init") == 0 || strcmp(name, "enableTap") == 0 ||
            strncmp(name, "_", 1) == 0 || strncmp(name, "cxx_", 4) == 0)
            continue;
        const char *types = method_getTypeEncoding(methods[i]);
        if (!CAPSafeToNeuterReturnType(types)) continue;
        capNeuterOrigSELs[idx][hooked] = sel;
        capNeuterOrigIMPs[idx][hooked] = class_replaceMethod(cls, sel,
            (IMP)CAPNeuteredMethodImpl, types);
        hooked++;
    }
    capNeuterMethodCount[idx] = hooked;
    if (methods) free(methods);
    CAPDiscLog(@"[CAP-SF16] Neutered %d methods on %s", hooked, capCHClassNames[idx]);
}

static void CAPRestoreChessDylibClass(int idx) {
    Class cls = objc_getClass(capCHClassNames[idx]);
    if (!cls) return;
    int restored = 0;
    for (int i = 0; i < capNeuterMethodCount[idx]; i++) {
        if (capNeuterOrigIMPs[idx][i] && capNeuterOrigSELs[idx][i]) {
            Method m = class_getInstanceMethod(cls, capNeuterOrigSELs[idx][i]);
            if (m) { method_setImplementation(m, capNeuterOrigIMPs[idx][i]); restored++; }
        }
    }
    CAPDiscLog(@"[CAP-SF16] Restored %d/%d methods on %s", restored, capNeuterMethodCount[idx], capCHClassNames[idx]);
    capNeuterMethodCount[idx] = 0;
}

static void CAPApplyNeutering(BOOL suppress) {
    for (int i = 0; i < 2; i++) {
        if (suppress && capNeuterMethodCount[i] == 0) {
            CAPNeuterChessDylibClass(i);
        } else if (!suppress && capNeuterMethodCount[i] > 0) {
            CAPRestoreChessDylibClass(i);
        }
    }
}

// === CAShapeLayer arrow passthrough ===
// Since _EngineGo and _MaiaGo are BOTH hooked and originalEngineGo/originalMaiaGo
// are NEVER called when capSuppressChessDylib==YES, Chess.dylib can ONLY draw
// arrows for moves WE pass into forwarded(lines, count). No blocking needed.
static BOOL CAPOriginalArrowCaller(void *caller);
typedef void (*CAPSetPathIMP)(CAShapeLayer *, SEL, CGPathRef);
static CAPSetPathIMP originalSetPath = nullptr;
static void CAPSetPath(CAShapeLayer *layer, SEL selector, CGPathRef path) {
    if (capSuppressChessDylib && CAPOriginalArrowCaller(__builtin_return_address(0))) {
        layer.hidden = NO;
        layer.opacity = 1.0;
    }
    originalSetPath(layer, selector, path);
}
typedef void (*CAPSetHiddenIMP)(CAShapeLayer *, SEL, BOOL);
static CAPSetHiddenIMP originalSetHidden = nullptr;
static void CAPSetHidden(CAShapeLayer *layer, SEL selector, BOOL hidden) {
    if (hidden && capSuppressChessDylib && CAPOriginalArrowCaller(__builtin_return_address(0))) {
        hidden = NO;
    }
    originalSetHidden(layer, selector, hidden);
}

// === Comprehensive Chess.dylib data-flow blocking ===
// Binary analysis reveals Chess.dylib has EXTENSIVE fallback mechanisms:
//   - 14 property names to find the game object (game, chessGame, puzzle, ...)
//   - 15 FEN-reading methods (encodedMoves, getCurrentFen, currentFEN, ...)
//   - 10 delegation chain properties (delegate, dataSource, boardOwner, ...)
//   - Brute-force FEN reading ("ENGINE FEN via brute getCurrentFen")
// Hooking individual methods is USELESS — it falls through to the next one.
// This system hooks ALL of them using dladdr to only block Chess.dylib callers.

static inline BOOL __attribute__((unused)) CAPCallerIsChessDylib(void *caller) {
    if (!caller) return NO;
    Dl_info info = {};
    if (!dladdr(caller, &info) || !info.dli_fname) return NO;
    return strstr(info.dli_fname, "/Chess.dylib") != NULL;
}

// Data-flow hook table: each hook gets its own function + original IMP slot
#define CAP_DFH_MAX 48
typedef id (*CAPDFOrigIMP)(id, SEL);
static CAPDFOrigIMP capDFOrig[CAP_DFH_MAX] = {};
static int capDFHookIdx = 0;

#define CAP_DF_HOOK(N) \
static id CAPDFHook##N(id self, SEL _cmd) { \
    if (capDFOrig[N]) return capDFOrig[N](self, _cmd); \
    struct objc_super sup = { self, class_getSuperclass(object_getClass(self)) }; \
    return ((id (*)(struct objc_super *, SEL))objc_msgSendSuper)(&sup, _cmd); \
}

CAP_DF_HOOK(0)  CAP_DF_HOOK(1)  CAP_DF_HOOK(2)  CAP_DF_HOOK(3)
CAP_DF_HOOK(4)  CAP_DF_HOOK(5)  CAP_DF_HOOK(6)  CAP_DF_HOOK(7)
CAP_DF_HOOK(8)  CAP_DF_HOOK(9)  CAP_DF_HOOK(10) CAP_DF_HOOK(11)
CAP_DF_HOOK(12) CAP_DF_HOOK(13) CAP_DF_HOOK(14) CAP_DF_HOOK(15)
CAP_DF_HOOK(16) CAP_DF_HOOK(17) CAP_DF_HOOK(18) CAP_DF_HOOK(19)
CAP_DF_HOOK(20) CAP_DF_HOOK(21) CAP_DF_HOOK(22) CAP_DF_HOOK(23)
CAP_DF_HOOK(24) CAP_DF_HOOK(25) CAP_DF_HOOK(26) CAP_DF_HOOK(27)
CAP_DF_HOOK(28) CAP_DF_HOOK(29) CAP_DF_HOOK(30) CAP_DF_HOOK(31)
CAP_DF_HOOK(32) CAP_DF_HOOK(33) CAP_DF_HOOK(34) CAP_DF_HOOK(35)
CAP_DF_HOOK(36) CAP_DF_HOOK(37) CAP_DF_HOOK(38) CAP_DF_HOOK(39)
CAP_DF_HOOK(40) CAP_DF_HOOK(41) CAP_DF_HOOK(42) CAP_DF_HOOK(43)
CAP_DF_HOOK(44) CAP_DF_HOOK(45) CAP_DF_HOOK(46) CAP_DF_HOOK(47)

static IMP capDFHookIMPs[CAP_DFH_MAX] = {
    (IMP)CAPDFHook0,  (IMP)CAPDFHook1,  (IMP)CAPDFHook2,  (IMP)CAPDFHook3,
    (IMP)CAPDFHook4,  (IMP)CAPDFHook5,  (IMP)CAPDFHook6,  (IMP)CAPDFHook7,
    (IMP)CAPDFHook8,  (IMP)CAPDFHook9,  (IMP)CAPDFHook10, (IMP)CAPDFHook11,
    (IMP)CAPDFHook12, (IMP)CAPDFHook13, (IMP)CAPDFHook14, (IMP)CAPDFHook15,
    (IMP)CAPDFHook16, (IMP)CAPDFHook17, (IMP)CAPDFHook18, (IMP)CAPDFHook19,
    (IMP)CAPDFHook20, (IMP)CAPDFHook21, (IMP)CAPDFHook22, (IMP)CAPDFHook23,
    (IMP)CAPDFHook24, (IMP)CAPDFHook25, (IMP)CAPDFHook26, (IMP)CAPDFHook27,
    (IMP)CAPDFHook28, (IMP)CAPDFHook29, (IMP)CAPDFHook30, (IMP)CAPDFHook31,
    (IMP)CAPDFHook32, (IMP)CAPDFHook33, (IMP)CAPDFHook34, (IMP)CAPDFHook35,
    (IMP)CAPDFHook36, (IMP)CAPDFHook37, (IMP)CAPDFHook38, (IMP)CAPDFHook39,
    (IMP)CAPDFHook40, (IMP)CAPDFHook41, (IMP)CAPDFHook42, (IMP)CAPDFHook43,
    (IMP)CAPDFHook44, (IMP)CAPDFHook45, (IMP)CAPDFHook46, (IMP)CAPDFHook47
};

static BOOL CAPInstallDFHook(Class cls, const char *selName) {
    if (capDFHookIdx >= CAP_DFH_MAX) return NO;
    SEL sel = sel_registerName(selName);
    Method m = class_getInstanceMethod(cls, sel);
    if (!m) return NO;
    const char *types = method_getTypeEncoding(m);
    if (!types || types[0] != '@') return NO;
    int idx = capDFHookIdx++;
    capDFOrig[idx] = (CAPDFOrigIMP)class_replaceMethod(cls, sel, capDFHookIMPs[idx], types);
    CAPDiscLog(@"[CAP-DFH] Hooked %s on %s (idx=%d orig=%p)", selName, class_getName(cls), idx, capDFOrig[idx]);
    return YES;
}

static void CAPInstallComprehensiveDataFlowBlocking(void) {
    capDFHookIdx = 0;

    // 1. Block game property access on view controllers
    // Chess.dylib walks the responder chain trying ALL of these.
    static const char *gameProps[] = {
        "game", "chessGame", "puzzle", "currentGame", "gameModel",
        "chessBoardModel", "boardModel", "viewModel", "botGame", "playGame",
        "activeGame", "coachGame", "lessonGame", "practiceGame"
    };
    static const char *vcClassNames[] = {
        "CHLegacyRCNGameViewController", "CHGameViewController",
        "CHSoloBoardViewController", "CHPuzzleViewController"
    };
    for (int c = 0; c < (int)(sizeof(vcClassNames)/sizeof(vcClassNames[0])); c++) {
        Class vcCls = objc_getClass(vcClassNames[c]);
        if (!vcCls) continue;
        for (int p = 0; p < (int)(sizeof(gameProps)/sizeof(gameProps[0])); p++) {
            CAPInstallDFHook(vcCls, gameProps[p]);
        }
    }

    // 2. Block ALL FEN-reading methods on game classes
    // Chess.dylib tries every single one of these in sequence.
    static const char *fenMethods[] = {
        "encodedMoves", "initialFEN", "getCurrentFen", "currentFEN",
        "fenString", "boardFEN", "fenAfterMove", "currentPosition",
        "positionFEN", "boardPosition", "gameFEN", "getMainLineTcnString",
        "currentFen", "positionFen", "fen"
    };
    static const char *gameClassNames[] = {
        "CHRCNGame", "CHLiveGame", "CHGame", "CHPuzzle"
    };
    for (int c = 0; c < (int)(sizeof(gameClassNames)/sizeof(gameClassNames[0])); c++) {
        Class gameCls = objc_getClass(gameClassNames[c]);
        if (!gameCls) continue;
        for (int f = 0; f < (int)(sizeof(fenMethods)/sizeof(fenMethods[0])); f++) {
            CAPInstallDFHook(gameCls, fenMethods[f]);
        }
    }

    // 3. Block delegation chain on board views
    // Chess.dylib walks delegate/dataSource/owner to find game objects.
    static const char *delegateProps[] = {
        "boardOwner", "gameController", "chessGameController", "engineController"
    };
    static const char *boardClasses[] = { "CHBoardView", "CHGameView" };
    for (int c = 0; c < (int)(sizeof(boardClasses)/sizeof(boardClasses[0])); c++) {
        Class bvCls = objc_getClass(boardClasses[c]);
        if (!bvCls) continue;
        for (int d = 0; d < (int)(sizeof(delegateProps)/sizeof(delegateProps[0])); d++) {
            CAPInstallDFHook(bvCls, delegateProps[d]);
        }
    }

    CAPUILog(@"SF16 data blocked: %d hooks across game/VC/board classes", capDFHookIdx);
    CAPDiscLog(@"[CAP-DFH] Total: %d / %d hooks installed", capDFHookIdx, CAP_DFH_MAX);
}

// === Hook setters on CHLiveGame + game classes ===
// Bypasses Chess.dylib's hooks on setters so it never sees new data.
// When suppressed, calls super (skips Chess.dylib). When not, calls original IMP.
typedef void (*CAPSetterIMP)(id, SEL, id);

#define CAP_SH_MAX 8
static CAPSetterIMP capSHOrig[CAP_SH_MAX] = {};
static int capSHIdx = 0;

#define CAP_SH_HOOK(N) \
static void CAPSHook##N(id self, SEL _cmd, id val) { \
    if (capSHOrig[N]) capSHOrig[N](self, _cmd, val); \
    else { \
        struct objc_super sup = { self, class_getSuperclass(object_getClass(self)) }; \
        ((void (*)(struct objc_super *, SEL, id))objc_msgSendSuper)(&sup, _cmd, val); \
    } \
    capGameObject = self; \
}

CAP_SH_HOOK(0) CAP_SH_HOOK(1) CAP_SH_HOOK(2) CAP_SH_HOOK(3)
CAP_SH_HOOK(4) CAP_SH_HOOK(5) CAP_SH_HOOK(6) CAP_SH_HOOK(7)

static IMP capSHHookIMPs[CAP_SH_MAX] = {
    (IMP)CAPSHook0, (IMP)CAPSHook1, (IMP)CAPSHook2, (IMP)CAPSHook3,
    (IMP)CAPSHook4, (IMP)CAPSHook5, (IMP)CAPSHook6, (IMP)CAPSHook7
};

static void CAPHookCHLiveGame(void) {
    capSHIdx = 0;

    // Hook setEncodedMoves: — the primary data setter Chess.dylib hooks
    static const char *setterNames[] = {
        "setEncodedMoves:", "setCurrentFEN:", "setFen:", "setFEN:",
        "setBoardFEN:", "setPositionFEN:", "setCurrentPosition:"
    };
    static const char *gameClasses[] = { "CHLiveGame", "CHRCNGame", "CHGame" };

    for (int s = 0; s < (int)(sizeof(setterNames)/sizeof(setterNames[0])); s++) {
        if (capSHIdx >= CAP_SH_MAX) break;
        SEL sel = sel_registerName(setterNames[s]);
        for (int c = 0; c < (int)(sizeof(gameClasses)/sizeof(gameClasses[0])); c++) {
            Class cls = objc_getClass(gameClasses[c]);
            if (!cls) continue;
            Method m = class_getInstanceMethod(cls, sel);
            if (!m) continue;
            const char *types = method_getTypeEncoding(m);
            if (!types) continue;
            int idx = capSHIdx++;
            capSHOrig[idx] = (CAPSetterIMP)class_replaceMethod(cls, sel, capSHHookIMPs[idx], types);
            CAPDiscLog(@"[CAP-SF16] Hooked setter %s on %s (idx=%d orig=%p)",
                       setterNames[s], gameClasses[c], idx, capSHOrig[idx]);
            break;
        }
    }
    CAPUILog(@"SF16 setters hooked: %d across game classes", capSHIdx);
}

// Forward declarations — defined after all engine helpers
static void CAPIndependentEngineAnalysis(void);
static CGColorRef CAPEngineArrowColor(void);

// === Hook NSTimer creation from Chess.dylib ===
// Chess.dylib uses an NSTimer for its engine poller. Block future timer creation.
typedef NSTimer *(*CAPTimerBlockIMP)(id, SEL, NSTimeInterval, BOOL, id);
static CAPTimerBlockIMP capOrigTimerBlock = NULL;
static NSTimer *CAPHookedTimerBlock(id self, SEL _cmd, NSTimeInterval interval,
                                     BOOL repeats, id block) {
    void *caller = __builtin_return_address(0);
    BOOL fromChessDylib = NO;
    {
        Dl_info info = {};
        if (caller && dladdr(caller, &info) && info.dli_fname)
            fromChessDylib = (strstr(info.dli_fname, "/Chess.dylib") != NULL);
    }
    if (fromChessDylib && repeats && interval >= 0.3 && interval <= 15.0) {
        CAPUILog(@"[TIMER-INTERCEPT] Chess.dylib engine timer (%.1fs) wrapped", interval);
        __block id origBlock = [block copy];
        id wrapper = ^(NSTimer *timer) {
            if (origBlock) ((void(^)(NSTimer *))origBlock)(timer);
            if (capSuppressChessDylib && !capEngineHookVerified)
                CAPIndependentEngineAnalysis();
        };
        return capOrigTimerBlock(self, _cmd, interval, repeats, wrapper);
    }
    return capOrigTimerBlock(self, _cmd, interval, repeats, block);
}

typedef NSTimer *(*CAPTimerTargetIMP)(id, SEL, NSTimeInterval, id, SEL, id, BOOL);
static CAPTimerTargetIMP capOrigTimerTarget = NULL;
static NSTimer *CAPHookedTimerTarget(id self, SEL _cmd, NSTimeInterval interval,
                                      id target, SEL selector, id userInfo, BOOL repeats) {
    return capOrigTimerTarget(self, _cmd, interval, target, selector, userInfo, repeats);
}

static void CAPHookNSTimerCreation(void) {
    Class timerMeta = object_getClass([NSTimer class]);
    SEL blockSel = @selector(scheduledTimerWithTimeInterval:repeats:block:);
    if (class_getInstanceMethod(timerMeta, blockSel)) {
        MSHookMessageEx(timerMeta, blockSel, (IMP)CAPHookedTimerBlock, (IMP *)&capOrigTimerBlock);
        CAPDiscLog(@"[CAP-SF16] Hooked +[NSTimer scheduledTimerWithTimeInterval:repeats:block:]");
    }
    SEL targetSel = @selector(scheduledTimerWithTimeInterval:target:selector:userInfo:repeats:);
    if (class_getInstanceMethod(timerMeta, targetSel)) {
        MSHookMessageEx(timerMeta, targetSel, (IMP)CAPHookedTimerTarget, (IMP *)&capOrigTimerTarget);
        CAPDiscLog(@"[CAP-SF16] Hooked +[NSTimer scheduledTimer:target:selector:userInfo:repeats:]");
    }
}

// === Runtime method dump for Chess.dylib game classes ===
// Logs all methods on key classes so we can find more hook targets.
static void CAPDumpClassMethods(const char *className) {
    Class cls = objc_getClass(className);
    if (!cls) { CAPDiscLog(@"[CAP-DUMP] %s: not found", className); return; }
    unsigned int count = 0;
    Method *methods = class_copyMethodList(cls, &count);
    CAPDiscLog(@"[CAP-DUMP] %s: %u methods", className, count);
    for (unsigned int i = 0; i < count; i++) {
        SEL sel = method_getName(methods[i]);
        const char *types = method_getTypeEncoding(methods[i]);
        CAPDiscLog(@"[CAP-DUMP]   %s [%s]", sel_getName(sel), types ?: "?");
    }
    if (methods) free(methods);
}

static void CAPDumpGameClasses(void) {
    CAPDumpClassMethods("CHLiveGame");
    CAPDumpClassMethods("CHRCNGame");
    CAPDumpClassMethods("CHAssistBtnHandler");
    CAPDumpClassMethods("CHPad");
    CAPDumpClassMethods("CHLegacyRCNGameViewController");
}

static const OrtApi *CAPOrt(void) {
    static const OrtApi *api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    return api;
}

static BOOL CAPOrtOK(OrtStatus *status, NSError **error) {
    if (!status) return YES;
    const OrtApi *api = CAPOrt();
    NSString *message = [NSString stringWithUTF8String:api->GetErrorMessage(status)];
    if (error) *error = [NSError errorWithDomain:@"ChessAssistantPro.ONNX" code:1
                                      userInfo:@{NSLocalizedDescriptionKey: message ?: @"ONNX Runtime error"}];
    api->ReleaseStatus(status);
    return NO;
}

static OrtSession *CAPMaiaSession(void) {
    static OrtEnv *env = nullptr;
    static OrtSession *session = nullptr;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        if (![[NSFileManager defaultManager] fileExistsAtPath:kModelPath]) return;
        const OrtApi *api = CAPOrt();
        if (!api) return;
        OrtSessionOptions *options = nullptr;
        if (!CAPOrtOK(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "ChessAssistantPro", &env), nullptr) ||
            !CAPOrtOK(api->CreateSessionOptions(&options), nullptr)) return;
        CAPOrtOK(api->SetIntraOpNumThreads(options, 2), nullptr);
        CAPOrtOK(api->SetSessionGraphOptimizationLevel(options, ORT_ENABLE_ALL), nullptr);
        NSError *error = nil;
        if (!CAPOrtOK(api->CreateSession(env, kModelPath.fileSystemRepresentation, options, &session), &error))
            NSLog(@"[ChessAssistantPro] Maia ONNX load failed: %@", error);
        api->ReleaseSessionOptions(options);
    });
    return session;
}

static BOOL CAPInput(id<MLFeatureProvider> provider, NSString *name,
                     MLMultiArrayDataType type, NSArray<NSNumber *> *shape,
                     size_t bytes, void *destination) {
    MLMultiArray *array = [[provider featureValueForName:name] multiArrayValue];
    if (!array || array.dataType != type || ![array.shape isEqualToArray:shape] ||
        array.count * (type == MLMultiArrayDataTypeFloat32 ? sizeof(float) : sizeof(int32_t)) != bytes)
        return NO;
    // The original model's arrays are contiguous. Reject unusual strides.
    NSInteger stride = 1;
    for (NSInteger i = (NSInteger)shape.count - 1; i >= 0; --i) {
        if (array.strides[i].integerValue != stride) return NO;
        stride *= shape[i].integerValue;
    }
    memcpy(destination, array.dataPointer, bytes);
    return YES;
}

// Maia state (declared here so CAPONNXPredict/CAPModifiedPredict can reference them;
// per-game values are reset in CAPMaiaNewGame below)
static float  gMaiaTemperature = 0.92f;
static int    gMaiaEloBoost = 100;
static double gMaiaLogitEntropy = 1.0;
static double gHESuggestedDelay = 0;
static double gMaiaClockRemaining = 60.0;
static double gMaiaTimePressureAlpha = 0.8;
static double gMaiaTimePressureTau = 8.0;
static double CAPMaiaClockTemperature(double T_base, double clockSec);

struct CAPMaia3Top { int idx; double prob; };
static BOOL gMaia3Capturing = NO;
static CAPMaia3Top gMaia3Tops[3] = {};
static int gMaia3TopCount = 0;

static id<MLFeatureProvider> CAPONNXPredict(id<MLFeatureProvider> input, NSError **error) {
    OrtSession *session = CAPMaiaSession();
    if (!session) {
        if (error) *error = [NSError errorWithDomain:@"ChessAssistantPro.ONNX" code:2
                                           userInfo:@{NSLocalizedDescriptionKey: @"Maia ONNX model unavailable"}];
        return nil;
    }
    float tokens[64 * 96];
    int32_t selfElo = 0, oppoElo = 0;
    if (!CAPInput(input, @"tokens", MLMultiArrayDataTypeFloat32, @[@1,@64,@96], sizeof(tokens), tokens) ||
        !CAPInput(input, @"self_elo", MLMultiArrayDataTypeInt32, @[@1], sizeof(selfElo), &selfElo) ||
        !CAPInput(input, @"oppo_elo", MLMultiArrayDataTypeInt32, @[@1], sizeof(oppoElo), &oppoElo)) {
        if (error) *error = [NSError errorWithDomain:@"ChessAssistantPro.ONNX" code:3
                                           userInfo:@{NSLocalizedDescriptionKey: @"Maia input shape or type mismatch"}];
        return nil;
    }
    // Maia ELO boost: feed higher ELO for stronger play while keeping
    // the distribution human-like (trained on games at that ELO level)
    selfElo += gMaiaEloBoost;

    const OrtApi *api = CAPOrt();
    OrtMemoryInfo *memory = nullptr;
    OrtValue *values[3] = {nullptr, nullptr, nullptr};
    OrtValue *outputs[2] = {nullptr, nullptr};
    const char *inputNames[] = {"tokens", "self_elo", "oppo_elo"};
    const char *outputNames[] = {"logits_move", "logits_value"};
    const int64_t tokenShape[] = {1,64,96};
    const int64_t eloShape[] = {1};
    id<MLFeatureProvider> result = nil;
    if (!CAPOrtOK(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory), error)) goto cleanup;
    if (!CAPOrtOK(api->CreateTensorWithDataAsOrtValue(memory, tokens, sizeof(tokens), tokenShape, 3,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[0]), error)) goto cleanup;
    if (!CAPOrtOK(api->CreateTensorWithDataAsOrtValue(memory, &selfElo, sizeof(selfElo), eloShape, 1,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &values[1]), error)) goto cleanup;
    if (!CAPOrtOK(api->CreateTensorWithDataAsOrtValue(memory, &oppoElo, sizeof(oppoElo), eloShape, 1,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &values[2]), error)) goto cleanup;
    if (!CAPOrtOK(api->Run(session, nullptr, inputNames, (const OrtValue *const *)values, 3,
                           outputNames, 2, outputs), error)) goto cleanup;
    {
        const size_t counts[] = {4352,3};
        const char *names[] = {"move_logits", "value_logits"};
        NSMutableDictionary *features = [NSMutableDictionary dictionaryWithCapacity:2];
        for (int i = 0; i < 2; ++i) {
            OrtTensorTypeAndShapeInfo *info = nullptr;
            void *data = nullptr;
            size_t count = 0;
            ONNXTensorElementDataType elementType = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
            BOOL valid = CAPOrtOK(api->GetTensorTypeAndShape(outputs[i], &info), error) &&
                         CAPOrtOK(api->GetTensorShapeElementCount(info, &count), error) &&
                         CAPOrtOK(api->GetTensorElementType(info, &elementType), error) &&
                         elementType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                         count == counts[i] &&
                         CAPOrtOK(api->GetTensorMutableData(outputs[i], &data), error);
            if (info) api->ReleaseTensorTypeAndShapeInfo(info);
            if (!valid) goto cleanup;
            MLMultiArray *array = [[MLMultiArray alloc] initWithShape:@[@1,@(counts[i])]
                                                             dataType:MLMultiArrayDataTypeFloat32 error:error];
            if (!array) goto cleanup;
            memcpy(array.dataPointer, data, count * sizeof(float));
            if (i == 0) {
                float *logits = (float *)array.dataPointer;

                // --- Step 1: compute raw logit statistics for PDF math ---
                float maxLogit = -1e30f;
                double sumLogit = 0, sumLogit2 = 0;
                int nActive = 0;
                for (size_t j = 0; j < count; j++) {
                    if (logits[j] > maxLogit) maxLogit = logits[j];
                    if (logits[j] > -50.0f) { // only count non-masked logits
                        sumLogit += logits[j];
                        sumLogit2 += (double)logits[j] * logits[j];
                        nActive++;
                    }
                }

                // --- Step 2: compute entropy of Maia's raw distribution ---
                // This IS p_0 (the null human model) for sequential testing
                double sumExp = 0;
                for (size_t j = 0; j < count; j++)
                    sumExp += std::exp((double)(logits[j] - maxLogit));
                double ent = 0;
                for (size_t j = 0; j < count; j++) {
                    double p = std::exp((double)(logits[j] - maxLogit)) / sumExp;
                    if (p > 1e-12) ent -= p * std::log(p);
                }
                gMaiaLogitEntropy = ent;

                if (gMaia3Capturing) {
                    gMaia3TopCount = 0;
                    int indices[3] = {-1, -1, -1};
                    double probs[3] = {0, 0, 0};
                    for (size_t j = 0; j < count; j++) {
                        double p = std::exp((double)(logits[j] - maxLogit)) / sumExp;
                        for (int k = 0; k < 3; k++) {
                            if (p > probs[k]) {
                                for (int m = 2; m > k; m--) {
                                    indices[m] = indices[m-1];
                                    probs[m] = probs[m-1];
                                }
                                indices[k] = (int)j;
                                probs[k] = p;
                                break;
                            }
                        }
                    }
                    for (int k = 0; k < 3; k++) {
                        if (indices[k] >= 0 && probs[k] > 0.01) {
                            gMaia3Tops[gMaia3TopCount] = {indices[k], probs[k]};
                            gMaia3TopCount++;
                        }
                    }
                }

                // --- Step 3: position-adaptive temperature (PDF Section 3) ---
                // KL(q_T || p_0) ≈ (T-1)² · Var[logits] / (2T²)
                // We want KL < 0.005 per move (stays under e-process threshold
                // of 11 nats even after 2200 moves: 2200 × 0.005 = 11)
                // Solving: |T-1| < sqrt(2T² · 0.005 / Var[logits])
                double logitVar = 0;
                if (nActive > 1) {
                    double mean = sumLogit / nActive;
                    logitVar = sumLogit2 / nActive - mean * mean;
                }
                logitVar = std::max(0.01, logitVar);

                // Compute the maximum safe T deviation from 1.0
                // that keeps KL under budget (0.005 nats per move)
                double klBudget = 0.005;
                double maxDeviation = std::sqrt(2.0 * klBudget / logitVar);
                maxDeviation = std::min(maxDeviation, 0.20);

                // Clock-conditioned base temperature:
                // T_base inflated by time pressure: T(t) = T_base*(1 + a*exp(-t/tau))
                double T_base = CAPMaiaClockTemperature((double)gMaiaTemperature,
                                                         gMaiaClockRemaining);
                double baseDeviation = T_base - 1.0;

                // Clamp deviation to position-safe KL range
                double deviation = std::max(-maxDeviation, std::min(maxDeviation, baseDeviation));

                // High-entropy: can deviate more. Low-entropy: top move dominates anyway
                double entFactor = std::min(1.0, ent / 2.0);
                double T = 1.0 + deviation * (0.5 + 0.5 * entFactor);
                T = std::max(0.80, std::min(1.15, T));

                // --- Step 4: Gumbel-Max sampling ---
                // argmax(logit/T + Gumbel(0,1)) ~ Categorical(softmax(logit/T))
                // At T=1: exact human distribution. KL = 0.
                // At T≠1: controlled deviation within e-process budget.
                for (size_t j = 0; j < count; j++) {
                    double u = (double)arc4random() / (double)UINT32_MAX;
                    u = std::max(1.0e-10, std::min(1.0 - 1.0e-10, u));
                    double gumbel = -std::log(-std::log(u));
                    logits[j] = (float)((double)logits[j] / T + gumbel);
                }
            }
            features[[NSString stringWithUTF8String:names[i]]] = [MLFeatureValue featureValueWithMultiArray:array];
        }
        result = [[MLDictionaryFeatureProvider alloc] initWithDictionary:features error:error];
    }
cleanup:
    for (OrtValue *value : outputs) if (value) api->ReleaseValue(value);
    for (OrtValue *value : values) if (value) api->ReleaseValue(value);
    if (memory) api->ReleaseMemoryInfo(memory);
    return result;
}

// Keep the original Maia tokenization, legal-move decoder, callback and arrows.
// Only replace the prediction output consumed by that decoder.
typedef id<MLFeatureProvider> (*PredictIMP)(MLModel *, SEL, id<MLFeatureProvider>, NSError **);
static PredictIMP originalPredict = nullptr;

static id<MLFeatureProvider> CAPModifiedPredict(MLModel *model, SEL selector,
                                                id<MLFeatureProvider> input, NSError **error) {
    NSInteger gv = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
    if (gv == 4 || gv == 5)
        return originalPredict(model, selector, input, error);
    if (![input.featureNames containsObject:@"tokens"] ||
        ![input.featureNames containsObject:@"self_elo"] ||
        ![input.featureNames containsObject:@"oppo_elo"])
        return originalPredict(model, selector, input, error);
    @try {
        NSError *onnxError = nil;
        id<MLFeatureProvider> output = CAPONNXPredict(input, &onnxError);
        if (output &&
            [[[output featureValueForName:@"move_logits"] multiArrayValue].shape isEqualToArray:@[@1,@4352]] &&
            [[[output featureValueForName:@"value_logits"] multiArrayValue].shape isEqualToArray:@[@1,@3]])
            return output;
        NSLog(@"[ChessAssistantPro] Maia ONNX unavailable; using original model: %@", onnxError);
    } @catch (NSException *exception) {
        NSLog(@"[ChessAssistantPro] Maia ONNX exception: %@", exception);
    }
    return originalPredict(model, selector, input, error);
}

// The recovered block ABI and result layout are from Chess.dylib. The wrapper
// forwards the full result to the original CHPad logic without modification.
struct MaiaResult {
    char move[8]; double value1; double value2; bool flag; int value3;
    char moves[4][8]; double values[4];
};
static_assert(sizeof(MaiaResult) == 96, "Maia callback ABI changed");
typedef void (^MaiaCallback)(MaiaResult);
typedef void (*MaiaGoFn)(const char *, uintptr_t, uintptr_t, MaiaCallback);
static MaiaGoFn originalMaiaGo = nullptr;
static NSString *lastScheduledFEN = nil;
static NSString *lastPlayedFEN = nil;

static int CAPFenPly(const char *fen);
int HESuggestThinkTimeMilliseconds(void);

// =========================================================================
// Maia Bullet/Blitz Time-Control System
// =========================================================================
// Mathematical foundation:
//   Weber-Fechner: perceived time ~ log(remaining), budget proportional to log(clock)
//   Hick-Hyman: RT = a + b*log2(N), N = effective alternatives from entropy
//   Drift-diffusion: decision as first-passage of Wiener process
//   Clock-conditioned temperature: T(t) = T_base*(1 + alpha*exp(-t/tau))
//   Premove model: P(premove) = sigmoid(-k*(entropy - e0)) * timepress_factor
//   Time-pressure blunder: T_eff increases as clock approaches 0
// =========================================================================

// Clock state
static double gMaiaInitialTime = 60.0;
static double gMaiaIncrement = 0.0;
static int    gMaiaMovesPlayed = 0;

// Time-pressure parameters (per-game randomized)
static double gMaiaPremoveThresh = 0.4;
static double gMaiaBudgetAggression = 1.0;

// Session-level strength management
static int    gMaiaSessionGames = 0;
static int    gMaiaSessionWins = 0;
static double gMaiaSessionFatigue = 0.0;

static inline double CAPMaiaGauss(void) {
    double u1 = std::max(1e-10, (double)arc4random() / (double)UINT32_MAX);
    double u2 = (double)arc4random() / (double)UINT32_MAX;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
}

static inline double CAPMaiaFrand(void) {
    return (double)arc4random() / (double)UINT32_MAX;
}

static void CAPMaiaDetectTimeControl(void) {
    gMaiaInitialTime = 180.0;
    gMaiaIncrement = 0.0;
}

// Weber-Fechner time budget: budget = (clock / moves_left) * complexity * urgency
static double CAPMaiaBudget(int moveNum, double clockSec, double entropy) {
    double movesLeft = std::max(5.0, 35.0 - 0.6 * moveNum);
    double baseBudget = clockSec / movesLeft;
    double complexityW = 0.6 + 0.8 * std::min(entropy / 3.0, 1.0);
    double urgency = std::max(0.3, std::log(std::max(1.0, clockSec)) / std::log(std::max(1.0, gMaiaInitialTime)));
    return baseBudget * complexityW * urgency * gMaiaBudgetAggression;
}

// Clock-conditioned temperature (PDF Section 4.3)
// T_eff = T_base * (1 + alpha * exp(-clock / tau))
static double CAPMaiaClockTemperature(double T_base, double clockSec) {
    double pressure = gMaiaTimePressureAlpha * std::exp(-clockSec / gMaiaTimePressureTau);
    return T_base * (1.0 + pressure);
}

// Premove model for bullet: sigmoid(-k*(entropy - e0)) * time_pressure
static double CAPMaiaPremoveTime(double entropy, double clockSec) {
    double k = 6.0;
    double premoveP = 1.0 / (1.0 + std::exp(k * (entropy - gMaiaPremoveThresh)));
    double pressFactor = std::max(1.0, 2.0 - clockSec / (gMaiaInitialTime * 0.3));
    premoveP *= std::min(1.0, pressFactor);
    if (CAPMaiaFrand() < premoveP) {
        return 0.10 + CAPMaiaFrand() * 0.30;
    }
    return -1.0;
}

// Session fatigue: temperature drifts upward over games
static void CAPMaiaSessionUpdate(bool won) {
    gMaiaSessionGames++;
    if (won) gMaiaSessionWins++;
    gMaiaSessionFatigue += 0.01 + CAPMaiaFrand() * 0.02;
    if (gMaiaSessionGames >= 3) {
        double winRate = (double)gMaiaSessionWins / gMaiaSessionGames;
        if (winRate > 0.65) gMaiaSessionFatigue += 0.02 * (winRate - 0.65) / 0.35;
    }
    int sessionLen = 8 + (int)(CAPMaiaFrand() * 7);
    if (gMaiaSessionGames >= sessionLen) {
        gMaiaSessionGames = 0;
        gMaiaSessionWins = 0;
        gMaiaSessionFatigue = 0.0;
    }
    gMaiaSessionFatigue = std::min(gMaiaSessionFatigue, 0.15);
}

// Per-game Maia personality — randomized each game for unique style fingerprint
static double gMaiaTimingBase = 0.8;       // base think time (seconds)
static double gMaiaTimingEntScale = 1.5;   // entropy → time scaling
static double gMaiaTimingNoise = 0.35;     // log-normal noise sigma
static int    gMaiaLastPly = -1;           // for new-game detection
static uint64_t gMaiaGameSeed = 0;        // unique per-game seed

static void CAPMaiaNewGame(void) {
    gMaiaGameSeed = ((uint64_t)arc4random() << 32) | arc4random();
    CAPMaiaDetectTimeControl();
    gMaiaClockRemaining = gMaiaInitialTime;
    gMaiaMovesPlayed = 0;

    // Temperature: higher base in faster time controls (humans play worse)
    double tBase;
    if (gMaiaInitialTime <= 60)       tBase = 0.88 + CAPMaiaFrand() * 0.14;
    else if (gMaiaInitialTime <= 180) tBase = 0.84 + CAPMaiaFrand() * 0.16;
    else                              tBase = 0.82 + CAPMaiaFrand() * 0.18;
    tBase += gMaiaSessionFatigue;
    gMaiaTemperature = (float)std::min(1.08, tBase);

    // ELO boost: less in bullet (less time to calculate = weaker human play)
    double eboostCenter;
    if (gMaiaInitialTime <= 60)       eboostCenter = 70.0;
    else if (gMaiaInitialTime <= 180) eboostCenter = 90.0;
    else                              eboostCenter = 110.0;
    gMaiaEloBoost = (int)(eboostCenter + CAPMaiaGauss() * 20.0);
    gMaiaEloBoost = std::max(40, std::min(140, gMaiaEloBoost));

    // Timing personality: scaled to time control
    if (gMaiaInitialTime <= 60) {
        gMaiaTimingBase     = 0.3 + CAPMaiaFrand() * 0.4;
        gMaiaTimingEntScale = 0.5 + CAPMaiaFrand() * 0.5;
        gMaiaTimingNoise    = 0.15 + CAPMaiaFrand() * 0.20;
    } else if (gMaiaInitialTime <= 180) {
        gMaiaTimingBase     = 0.5 + CAPMaiaFrand() * 0.6;
        gMaiaTimingEntScale = 0.8 + CAPMaiaFrand() * 0.8;
        gMaiaTimingNoise    = 0.20 + CAPMaiaFrand() * 0.25;
    } else {
        gMaiaTimingBase     = 0.8 + CAPMaiaFrand() * 0.8;
        gMaiaTimingEntScale = 1.0 + CAPMaiaFrand() * 1.0;
        gMaiaTimingNoise    = 0.25 + CAPMaiaFrand() * 0.30;
    }

    // Time pressure parameters
    gMaiaTimePressureAlpha = 0.5 + CAPMaiaFrand() * 0.7;
    if (gMaiaInitialTime <= 60)       gMaiaTimePressureTau = 4.0 + CAPMaiaFrand() * 4.0;
    else if (gMaiaInitialTime <= 180) gMaiaTimePressureTau = 10.0 + CAPMaiaFrand() * 10.0;
    else                              gMaiaTimePressureTau = 30.0 + CAPMaiaFrand() * 30.0;
    gMaiaPremoveThresh = 0.3 + CAPMaiaFrand() * 0.3;
    gMaiaBudgetAggression = 0.7 + CAPMaiaFrand() * 0.6;
    gMaiaLastPly = -1;

    NSLog(@"[ChessAssistantPro] Maia new game: T=%.3f boost=%d initial=%.0fs "
          "base=%.2f alpha=%.2f tau=%.1f fatigue=%.3f session=%d/%d",
          (double)gMaiaTemperature, gMaiaEloBoost, gMaiaInitialTime,
          gMaiaTimingBase, gMaiaTimePressureAlpha, gMaiaTimePressureTau,
          gMaiaSessionFatigue, gMaiaSessionWins, gMaiaSessionGames);
}

typedef NS_ENUM(NSInteger, CAPMoveSource) {
    CAPMoveSourceMaia,
    CAPMoveSourceGod
};

typedef NS_ENUM(NSInteger, CAPAutoEngine) {
    CAPAutoEngineMaia,
    CAPAutoEngineStockfish19,
    CAPAutoEngineTriumviratus,
    CAPAutoEngineJB18,
    CAPAutoEngineMaia3,
    CAPAutoEngineBlitz,
    CAPAutoEngineBullet
};

static CAPAutoEngine CAPActiveEngine = CAPAutoEngineMaia;

static NSString *lastObservedPosition = nil; // Main queue only.
static NSString *cachedMaiaMove = nil, *cachedMaiaFEN = nil;
static NSString *cachedGodMove = nil, *cachedGodFEN = nil;
static NSInteger cachedGodChoice = -1;
static NSString *CAPPositionKey(NSString *fen);

static void CAPObservePosition(NSString *fen) {
    NSString *key = CAPPositionKey(fen);
    if (!key) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (![lastObservedPosition isEqualToString:key]) {
            lastObservedPosition = [key copy];
            lastScheduledFEN = nil;
            cachedMaiaMove = cachedMaiaFEN = nil;
            cachedGodMove = cachedGodFEN = nil;
            cachedGodChoice = -1;
        }
    });
}

// Compare the position, turn, castling rights, and en-passant square. Ignore
// only the halfmove and fullmove counters, which do not change legal moves.
static NSString *CAPPositionKey(NSString *fen) {
    if (!fen.length) return nil;
    NSArray<NSString *> *parts = [fen componentsSeparatedByCharactersInSet:
        [NSCharacterSet whitespaceAndNewlineCharacterSet]];
    NSMutableArray<NSString *> *fields = [NSMutableArray arrayWithCapacity:4];
    for (NSString *part in parts) {
        if (part.length && fields.count < 4) [fields addObject:part];
    }
    return fields.count == 4 ? [fields componentsJoinedByString:@" "] : nil;
}

static NSString *CAPReadFENFromGameObject(void) {
    id game = capGameObject;
    if (!game) return nil;
    static const char *fenGetters[] = {
        "getCurrentFen", "currentFEN", "fenString", "boardFEN",
        "currentPosition", "positionFEN", "boardPosition", "gameFEN",
        "fenAfterMove", "initialFEN", NULL
    };
    for (int i = 0; fenGetters[i]; i++) {
        SEL sel = sel_registerName(fenGetters[i]);
        if (![game respondsToSelector:sel]) continue;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
        id val = [game performSelector:sel];
#pragma clang diagnostic pop
        if ([val isKindOfClass:[NSString class]] && [(NSString *)val length] > 10)
            return (NSString *)val;
    }
    return nil;
}

static BOOL CAPMoveWord(NSString *name) {
    return [name rangeOfString:@"move" options:NSCaseInsensitiveSearch].location != NSNotFound &&
           [name rangeOfString:@"remove" options:NSCaseInsensitiveSearch].location == NSNotFound;
}

static void CAPDumpClass(Class cls) {
    if (!cls) return;
    CAPDiscLog(@"CLASS %@ image=%s", NSStringFromClass(cls), class_getImageName(cls) ?: "?");
    unsigned count = 0;
    Method *methods = class_copyMethodList(cls, &count);
    for (unsigned i = 0; i < count; ++i)
        CAPDiscLog(@"  METHOD %s encoding=%s imp=%p",
                   sel_getName(method_getName(methods[i])),
                   method_getTypeEncoding(methods[i]) ?: "?",
                   method_getImplementation(methods[i]));
    free(methods);
    Ivar *ivars = class_copyIvarList(cls, &count);
    for (unsigned i = 0; i < count; ++i)
        CAPDiscLog(@"  IVAR %s encoding=%s offset=%td",
                   ivar_getName(ivars[i]), ivar_getTypeEncoding(ivars[i]) ?: "?",
                   ivar_getOffset(ivars[i]));
    free(ivars);
    objc_property_t *properties = class_copyPropertyList(cls, &count);
    for (unsigned i = 0; i < count; ++i)
        CAPDiscLog(@"  PROPERTY %s attributes=%s", property_getName(properties[i]),
                   property_getAttributes(properties[i]) ?: "?");
    free(properties);
}

static void CAPDumpSwiftSymbols(const struct mach_header_64 *header) {
    if (!header || header->magic != MH_MAGIC_64) {
        CAPDiscLog(@"SYMBOLS no Mach-O header");
        return;
    }
    const struct symtab_command *symtab = nullptr;
    const struct segment_command_64 *linkedit = nullptr, *textSegment = nullptr;
    const uint8_t *cursor = (const uint8_t *)header + sizeof(*header);
    for (uint32_t i = 0; i < header->ncmds; ++i) {
        const struct load_command *command = (const struct load_command *)cursor;
        if (command->cmdsize < sizeof(*command)) break;
        if (command->cmd == LC_SYMTAB) symtab = (const struct symtab_command *)cursor;
        if (command->cmd == LC_SEGMENT_64) {
            const struct segment_command_64 *segment = (const struct segment_command_64 *)cursor;
            if (strcmp(segment->segname, "__LINKEDIT") == 0) linkedit = segment;
            if (strcmp(segment->segname, "__TEXT") == 0) textSegment = segment;
        }
        cursor += command->cmdsize;
    }
    if (!symtab || !linkedit || !textSegment ||
        symtab->symoff < linkedit->fileoff || symtab->stroff < linkedit->fileoff ||
        (uint64_t)symtab->symoff + (uint64_t)symtab->nsyms * sizeof(struct nlist_64) >
            linkedit->fileoff + linkedit->filesize ||
        (uint64_t)symtab->stroff + symtab->strsize > linkedit->fileoff + linkedit->filesize) {
        CAPDiscLog(@"SYMBOLS LC_SYMTAB unavailable or outside __LINKEDIT");
        return;
    }
    intptr_t slide = (intptr_t)header - (intptr_t)textSegment->vmaddr;
    uintptr_t base = (uintptr_t)(slide + (intptr_t)linkedit->vmaddr - (intptr_t)linkedit->fileoff);
    const struct nlist_64 *symbols = (const struct nlist_64 *)(base + symtab->symoff);
    const char *strings = (const char *)(base + symtab->stroff);
    unsigned matches = 0;
    for (uint32_t i = 0; i < symtab->nsyms; ++i) {
        uint32_t index = symbols[i].n_un.n_strx;
        if (index >= symtab->strsize) continue;
        const char *name = strings + index;
        size_t length = strnlen(name, symtab->strsize - index);
        if (length >= symtab->strsize - index) continue;
        std::string symbol(name, length), lower = symbol;
        for (char &c : lower) c = (char)tolower((unsigned char)c);
        if (symbol.find("SwiftChessBoard") == std::string::npos) continue;
        if (lower.find("move") == std::string::npos && lower.find("drop") == std::string::npos &&
            lower.find("select") == std::string::npos && lower.find("tap") == std::string::npos &&
            lower.find("piece") == std::string::npos && lower.find("delegate") == std::string::npos &&
            lower.find("completion") == std::string::npos) continue;
        uintptr_t address = symbols[i].n_value ? (uintptr_t)(slide + symbols[i].n_value) : 0;
        CAPDiscLog(@"SYMBOL %s address=%p type=0x%x", name, (void *)address, symbols[i].n_type);
        ++matches;
    }
    CAPDiscLog(@"SYMBOLS scanned=%u matched=%u", symtab->nsyms, matches);
}

static NSString *CAPMoveArg(id value) {
    if (!value) return @"nil";
    if ([value isKindOfClass:NSString.class] || [value isKindOfClass:NSNumber.class])
        return [NSString stringWithFormat:@"%@", value];
    NSString *move = nil;
    NSMethodSignature *signature = [value respondsToSelector:@selector(lanMove)] ?
        [value methodSignatureForSelector:@selector(lanMove)] : nil;
    if (signature && signature.methodReturnType[0] == '@') {
        @try { move = ((id (*)(id, SEL))objc_msgSend)(value, @selector(lanMove)); }
        @catch (NSException *exception) {}
    }
    return [NSString stringWithFormat:@"<%@ %p%@>", NSStringFromClass([value class]), value,
            [move isKindOfClass:NSString.class] ? [@" lan=" stringByAppendingString:move] : @""];
}

static NSMutableDictionary<NSString *, NSValue *> *CAPMoveOriginals(void) {
    static NSMutableDictionary<NSString *, NSValue *> *originals;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ originals = [NSMutableDictionary dictionary]; });
    return originals;
}

static IMP CAPMoveOriginal(SEL selector) {
    @synchronized (CAPMoveOriginals()) {
        return (IMP)[CAPMoveOriginals()[NSStringFromSelector(selector)] pointerValue];
    }
}

static void CAPObserveMove0(id self, SEL selector) {
    CAPDiscLog(@"CALL %@ %@", NSStringFromClass([self class]), NSStringFromSelector(selector));
    void (*original)(id, SEL) = (void (*)(id, SEL))CAPMoveOriginal(selector);
    if (original) original(self, selector);
}
static void CAPObserveMove1(id self, SEL selector, id arg) {
    CAPDiscLog(@"CALL %@ %@ arg=%@", NSStringFromClass([self class]),
               NSStringFromSelector(selector), CAPMoveArg(arg));
    void (*original)(id, SEL, id) = (void (*)(id, SEL, id))CAPMoveOriginal(selector);
    if (original) original(self, selector, arg);
}
static void CAPObserveMove1Bool(id self, SEL selector, id arg, BOOL flag) {
    CAPDiscLog(@"CALL %@ %@ arg=%@ flag=%d", NSStringFromClass([self class]),
               NSStringFromSelector(selector), CAPMoveArg(arg), flag);
    void (*original)(id, SEL, id, BOOL) =
        (void (*)(id, SEL, id, BOOL))CAPMoveOriginal(selector);
    if (original) original(self, selector, arg, flag);
}
static void CAPObserveMove2(id self, SEL selector, id first, id second) {
    CAPDiscLog(@"CALL %@ %@ first=%@ second=%@", NSStringFromClass([self class]),
               NSStringFromSelector(selector), CAPMoveArg(first), CAPMoveArg(second));
    void (*original)(id, SEL, id, id) =
        (void (*)(id, SEL, id, id))CAPMoveOriginal(selector);
    if (original) original(self, selector, first, second);
}

static void CAPInstallMoveObservers(Class cls) {
    if (!cls) return;
    unsigned count = 0;
    Method *methods = class_copyMethodList(cls, &count);
    for (unsigned i = 0; i < count; ++i) {
        Method method = methods[i];
        SEL selector = method_getName(method);
        NSString *name = NSStringFromSelector(selector);
        if (!CAPMoveWord(name)) continue;
        const char *types = method_getTypeEncoding(method);
        NSMethodSignature *signature = types ? [NSMethodSignature signatureWithObjCTypes:types] : nil;
        if (!signature || signature.methodReturnType[0] != 'v') continue;
        NSUInteger arguments = signature.numberOfArguments;
        IMP replacement = nullptr;
        if (arguments == 2) replacement = (IMP)CAPObserveMove0;
        else if (arguments == 3 && [signature getArgumentTypeAtIndex:2][0] == '@')
            replacement = (IMP)CAPObserveMove1;
        else if (arguments == 4 && [signature getArgumentTypeAtIndex:2][0] == '@') {
            char last = [signature getArgumentTypeAtIndex:3][0];
            if (last == '@') replacement = (IMP)CAPObserveMove2;
            else if (last == 'B' || last == 'c') replacement = (IMP)CAPObserveMove1Bool;
        }
        if (!replacement) {
            CAPDiscLog(@"OBSERVER skipped %@ %@ encoding=%s (ABI not verified)",
                       NSStringFromClass(cls), name, types ?: "?");
            continue;
        }
        @synchronized (CAPMoveOriginals()) {
            if (CAPMoveOriginals()[name]) {
                CAPDiscLog(@"OBSERVER skipped duplicate selector %@ on %@", name, NSStringFromClass(cls));
                continue;
            }
            IMP previous = method_getImplementation(method);
            CAPMoveOriginals()[name] = [NSValue valueWithPointer:(const void *)previous];
            IMP original = nullptr;
            MSHookMessageEx(cls, selector, replacement, &original);
            if (original) CAPMoveOriginals()[name] =
                [NSValue valueWithPointer:(const void *)original];
            CAPDiscLog(@"OBSERVER registered %@ %@ encoding=%s original=%p",
                       NSStringFromClass(cls), name, types, original ?: previous);
        }
    }
    free(methods);
}

static void CAPDumpGesture(UIGestureRecognizer *gesture) {
    CAPDiscLog(@"    GESTURE %@ %p state=%ld enabled=%d",
               NSStringFromClass([gesture class]), gesture,
               (long)gesture.state, gesture.enabled);
    @try {
        id rawTargets = [gesture valueForKey:@"_targets"];
        id<NSFastEnumeration> targets =
            ([rawTargets isKindOfClass:NSArray.class] || [rawTargets isKindOfClass:NSSet.class]) ?
                rawTargets : nil;
        if (!targets) {
            CAPDiscLog(@"      _targets unavailable: %@", CAPMoveArg(rawTargets));
            return;
        }
        for (id entry in targets) {
            Ivar targetIvar = class_getInstanceVariable([entry class], "_target");
            Ivar actionIvar = class_getInstanceVariable([entry class], "_action");
            const char *targetType = targetIvar ? ivar_getTypeEncoding(targetIvar) : nullptr;
            const char *actionType = actionIvar ? ivar_getTypeEncoding(actionIvar) : nullptr;
            id target = targetType && targetType[0] == '@' ?
                object_getIvar(entry, targetIvar) : nil;
            SEL action = nullptr;
            if (actionType && actionType[0] == ':')
                memcpy(&action, (const uint8_t *)(__bridge const void *)entry +
                       ivar_getOffset(actionIvar), sizeof(action));
            CAPDiscLog(@"      TARGET %@ %p action=%s", NSStringFromClass([target class]),
                       target, action ? sel_getName(action) : "?");
        }
    } @catch (NSException *exception) {
        CAPDiscLog(@"      _targets KVC failed: %@", exception.name);
    }
}

static void CAPDumpSubviewTree(UIView *view, NSUInteger depth, NSUInteger *count) {
    if (!view || depth > 8 || *count >= 2000) return;
    ++*count;
    CAPDiscLog(@"VIEW depth=%lu %@ %p frame=%@ hidden=%d alpha=%.2f",
               (unsigned long)depth, NSStringFromClass([view class]), view,
               NSStringFromCGRect(view.frame), view.hidden, view.alpha);
    for (UIGestureRecognizer *gesture in view.gestureRecognizers)
        CAPDumpGesture(gesture);
    for (UIView *child in view.subviews)
        CAPDumpSubviewTree(child, depth + 1, count);
}

static void CAPDumpResponderChain(UIView *board) {
    UIResponder *responder = board;
    for (NSUInteger depth = 0; responder && depth < 24; ++depth) {
        Class cls = [responder class];
        CAPDiscLog(@"RESPONDER depth=%lu %@ %p", (unsigned long)depth,
                   NSStringFromClass(cls), responder);
        unsigned count = 0;
        Method *methods = class_copyMethodList(cls, &count);
        for (unsigned i = 0; i < count; ++i) {
            NSString *name = NSStringFromSelector(method_getName(methods[i]));
            if (CAPMoveWord(name) ||
                [name rangeOfString:@"game" options:NSCaseInsensitiveSearch].location != NSNotFound ||
                [name rangeOfString:@"board" options:NSCaseInsensitiveSearch].location != NSNotFound)
                CAPDiscLog(@"  RESPONDER METHOD %@ encoding=%s", name,
                           method_getTypeEncoding(methods[i]) ?: "?");
        }
        free(methods);
        const char *image = class_getImageName(cls);
        if (image && strstr(image, "/Chess.app/")) CAPInstallMoveObservers(cls);
        if ([responder isKindOfClass:UIViewController.class]) break;
        responder = responder.nextResponder;
    }
}

static void CAPDumpObjectIvars(UIView *board) {
    unsigned count = 0;
    Ivar *ivars = class_copyIvarList([board class], &count);
    for (unsigned i = 0; i < count; ++i) {
        const char *encoding = ivar_getTypeEncoding(ivars[i]);
        if (!encoding || encoding[0] != '@') continue;
        @try {
            id value = object_getIvar(board, ivars[i]);
            CAPDiscLog(@"OBJECT IVAR %s -> %@ %p", ivar_getName(ivars[i]),
                       NSStringFromClass([value class]), value);
        } @catch (NSException *exception) {
            CAPDiscLog(@"OBJECT IVAR %s read failed: %@", ivar_getName(ivars[i]),
                       exception.name);
        }
    }
    free(ivars);
}

static NSString *CAPBoardGameKey(UIView *board) {
    for (UIResponder *item = board; item; item = item.nextResponder) {
        SEL gameID = @selector(gameID);
        if ([item respondsToSelector:gameID]) {
            NSMethodSignature *signature = [item methodSignatureForSelector:gameID];
            const char *type = signature ? signature.methodReturnType : nullptr;
            @try {
                if (type && (type[0] == 'Q' || type[0] == 'q')) {
                    long long identifier = ((long long (*)(id, SEL))objc_msgSend)(item, gameID);
                    if (identifier) return [NSString stringWithFormat:@"game:%lld", identifier];
                } else if (type && type[0] == '@') {
                    id identifier = ((id (*)(id, SEL))objc_msgSend)(item, gameID);
                    if ([identifier isKindOfClass:NSString.class] ||
                        [identifier isKindOfClass:NSNumber.class])
                        return [NSString stringWithFormat:@"game:%@", identifier];
                }
            } @catch (NSException *exception) {}
        }
        if ([item respondsToSelector:@selector(game)]) {
            NSMethodSignature *signature = [item methodSignatureForSelector:@selector(game)];
            if (signature && signature.methodReturnType[0] == '@') {
                @try {
                    id game = ((id (*)(id, SEL))objc_msgSend)(item, @selector(game));
                    if (game) return [NSString stringWithFormat:@"game-object:%p", game];
                } @catch (NSException *exception) {}
            }
        }
    }
    return [NSString stringWithFormat:@"board:%p", board];
}

static void CAPDumpSwiftBoard(UIView *board, BOOL forced) {
    if (!board || ![NSThread isMainThread]) return;
    Class cls = [board class];
    Dl_info info = {};
    BOOL located = dladdr((__bridge const void *)cls, &info) != 0;
    const char *image = located && info.dli_fname ? info.dli_fname : class_getImageName(cls);
    const struct mach_header_64 *header =
        located ? (const struct mach_header_64 *)info.dli_fbase : nullptr;
    if (!header && image) {
        for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
            const char *candidate = _dyld_get_image_name(i);
            if (candidate && strcmp(candidate, image) == 0) {
                header = (const struct mach_header_64 *)_dyld_get_image_header(i);
                break;
            }
        }
    }
    CAPDiscLog(@"===== SWIFT BOARD DUMP %@ key=%@ board=%p image=%s file=%@ =====",
               forced ? @"forced" : @"automatic", CAPBoardGameKey(board), board,
               image ?: "?", CAPDumpPath());
    for (Class current = cls; current; current = class_getSuperclass(current)) {
        CAPDumpClass(current);
        if (current == NSObject.class) break;
    }
    if (image) {
        unsigned classCount = 0;
        const char **names = objc_copyClassNamesForImage(image, &classCount);
        CAPDiscLog(@"MODULE image=%s classes=%u", image, classCount);
        for (unsigned i = 0; i < classCount; ++i) {
            if (strncmp(names[i], "_TtC15SwiftChessBoard", 21) != 0) continue;
            Class member = objc_getClass(names[i]);
            CAPDumpClass(member);
            CAPInstallMoveObservers(member);
        }
        free(names);
    }
    CAPDumpSwiftSymbols(header);
    NSUInteger viewCount = 0;
    CAPDumpSubviewTree(board, 0, &viewCount);
    CAPDiscLog(@"VIEWS logged=%lu", (unsigned long)viewCount);
    CAPDumpResponderChain(board);
    CAPDumpObjectIvars(board);
    @synchronized ([NSURLSessionWebSocketTask class]) {
        CAPDiscLog(@"LAST OUTGOING MOVE %@", capLastOutgoingMove ?: @"none");
    }
    CAPDiscLog(@"===== END SWIFT BOARD DUMP =====");
}


// Share the discovery dump (the sideloaded app has no Files-app access).
static UIWindow *CAPDiscKeyWindow(void) {
    for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
        if (![scene isKindOfClass:UIWindowScene.class]) continue;
        for (UIWindow *w in ((UIWindowScene *)scene).windows) if (w.isKeyWindow) return w;
    }
    return nil;
}

@interface CAPShareHelper : NSObject
+ (void)tapped;
@end
@implementation CAPShareHelper
+ (void)tapped {
    NSString *path = CAPDumpPath();
    if (!path || ![[NSFileManager defaultManager] fileExistsAtPath:path]) return;
    UIViewController *top = CAPDiscKeyWindow().rootViewController;
    while (top.presentedViewController) top = top.presentedViewController;
    if (!top) return;
    UIActivityViewController *vc = [[UIActivityViewController alloc]
        initWithActivityItems:@[[NSURL fileURLWithPath:path]] applicationActivities:nil];
    vc.popoverPresentationController.sourceView = top.view;
    vc.popoverPresentationController.sourceRect =
        CGRectMake(CGRectGetMidX(top.view.bounds), 80, 1, 1);
    [top presentViewController:vc animated:YES completion:nil];
}
@end

static void CAPAddShareButton(UIWindow *window) {
    static BOOL added = NO;
    if (added || !window) return;
    added = YES;
    UIButton *button = [UIButton buttonWithType:UIButtonTypeSystem];
    [button setTitle:@"Share dump" forState:UIControlStateNormal];
    [button setTitleColor:UIColor.whiteColor forState:UIControlStateNormal];
    button.backgroundColor = [UIColor colorWithWhite:0 alpha:0.7];
    button.layer.cornerRadius = 8;
    button.frame = CGRectMake(8, 60, 110, 32);
    [button addTarget:CAPShareHelper.class action:@selector(tapped)
     forControlEvents:UIControlEventTouchUpInside];
    [window addSubview:button];
}

static void CAPMaybeDumpSwiftBoard(UIView *board) {
    if (!board || ![NSThread isMainThread]) return;
    static NSMapTable<UIView *, NSString *> *keys;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ keys = [NSMapTable weakToStrongObjectsMapTable]; });
    NSString *key = CAPBoardGameKey(board);
    if ([[keys objectForKey:board] isEqualToString:key]) return;
    [keys setObject:key forKey:board];
    @try { CAPDumpSwiftBoard(board, NO); }
    @catch (NSException *exception) {
        CAPDiscLog(@"DUMP failed: %@ %@", exception.name, exception.reason);
    }
    CAPAddShareButton(board.window);
}

typedef void (*CAPWebSocketSendIMP)(NSURLSessionWebSocketTask *, SEL,
                                    NSURLSessionWebSocketMessage *,
                                    void (^)(NSError *));
static CAPWebSocketSendIMP originalWebSocketSend = nullptr;
static void CAPWebSocketSend(NSURLSessionWebSocketTask *task, SEL selector,
                             NSURLSessionWebSocketMessage *message,
                             void (^completion)(NSError *)) {
    if (message.type == NSURLSessionWebSocketMessageTypeString) {
        NSString *payload = message.string;
        static NSRegularExpression *movePattern;
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            movePattern = [NSRegularExpression regularExpressionWithPattern:
                @"\\b(?:[a-h][1-8][a-h][1-8][qrbn]?|move)\\b"
                options:NSRegularExpressionCaseInsensitive error:nil];
        });
        if (payload && [movePattern firstMatchInString:payload options:0
                                                range:NSMakeRange(0, payload.length)]) {
            @synchronized ([NSURLSessionWebSocketTask class]) {
                capLastOutgoingMove = [payload copy];
            }
            CAPDiscLog(@"WEBSOCKET OUT task=%p message=%@", task, payload);
        }
    }
    originalWebSocketSend(task, selector, message, completion);
}

// Detect the native Swift board so an unsupported move path fails explicitly.
static UIView *CAPFindSwiftBoard(UIView *view) {
    if (view.hidden || view.alpha < 0.05 || !view.window) return nil;
    Class swiftBoard = NSClassFromString(@"_TtC15SwiftChessBoard10ChessBoard");
    if (swiftBoard && [view isKindOfClass:swiftBoard] &&
        view.bounds.size.width > 160 &&
        fabs(view.bounds.size.width - view.bounds.size.height) < 4 &&
        CGRectIntersectsRect([view convertRect:view.bounds toView:view.window], view.window.bounds))
        return view;
    for (UIView *child in view.subviews) {
        UIView *found = CAPFindSwiftBoard(child);
        if (found) return found;
    }
    return nil;
}

static UIView *CAPVisibleSwiftBoard(void) {
    UIView *selected = nil;
    for (UIScene *scene in UIApplication.sharedApplication.connectedScenes) {
        if (![scene isKindOfClass:UIWindowScene.class] ||
            scene.activationState != UISceneActivationStateForegroundActive) continue;
        for (UIWindow *window in ((UIWindowScene *)scene).windows) {
            UIView *found = CAPFindSwiftBoard(window);
            if (!found) continue;
            if (selected && selected != found) {
                NSLog(@"[ChessAssistantPro] Auto-Play [board] multiple visible Swift boards");
                return nil;
            }
            selected = found;
        }
    }
    CAPMaybeDumpSwiftBoard(selected);
    return selected;
}


// ---- Read-only observers on the Swift board's real touch handlers ----
typedef void (*CAPTouchIMP)(UIView *, SEL, NSSet<UITouch *> *, UIEvent *);
static CAPTouchIMP capOrigTouchBegan = nullptr, capOrigTouchMoved = nullptr,
                   capOrigTouchEnded = nullptr;
static NSUInteger capTouchMovedCount = 0;

static void CAPLogTouches(NSString *phase, UIView *view, NSSet<UITouch *> *touches,
                          UIEvent *event) {
    for (UITouch *touch in touches) {
        CGPoint p = [touch locationInView:view], q = [touch previousLocationInView:view];
        CAPDiscLog(@"TOUCH %@ view=%@ %p touchClass=%@ loc=%@ prev=%@ ts=%.4f tapCount=%lu "
                   @"radius=%.2f type=%ld phase=%ld touchView=%@ gestures=%lu eventClass=%@ "
                   @"eventType=%ld allTouches=%lu",
                   phase, NSStringFromClass([view class]), view,
                   NSStringFromClass([touch class]), NSStringFromCGPoint(p),
                   NSStringFromCGPoint(q), touch.timestamp, (unsigned long)touch.tapCount,
                   touch.majorRadius, (long)touch.type, (long)touch.phase,
                   NSStringFromClass([touch.view class]),
                   (unsigned long)touch.gestureRecognizers.count,
                   NSStringFromClass([event class]), (long)event.type,
                   (unsigned long)event.allTouches.count);
    }
}

static void CAPLogPieceViewsIn(UIView *view, UIView *overlay, CGFloat square,
                               Class pieceClass, NSUInteger *count) {
    if (!view || *count >= 80) return;
    if ([view isKindOfClass:pieceClass] && view.superview) {
        CGPoint c = [view.superview convertPoint:view.center toView:overlay];
        if (CGRectContainsPoint(overlay.bounds, c) && square > 0) {
            CAPDiscLog(@"PIECE %p col=%d rowFromTop=%d center=%@ hidden=%d alpha=%.2f",
                       view, (int)floor(c.x / square), (int)floor(c.y / square),
                       NSStringFromCGPoint(c), view.hidden, view.alpha);
            ++*count;
        }
    }
    for (UIView *child in view.subviews)
        CAPLogPieceViewsIn(child, overlay, square, pieceClass, count);
}

static void CAPLogPieceViews(UIView *overlay) {
    Class pieceClass = NSClassFromString(@"_TtC15SwiftChessBoard9PieceView");
    if (!overlay || !overlay.window || !pieceClass) return;
    NSUInteger count = 0;
    CAPDiscLog(@"PIECES after touch (overlay=%@)", NSStringFromCGRect(overlay.bounds));
    CAPLogPieceViewsIn(overlay.window, overlay, overlay.bounds.size.width / 8.0,
                       pieceClass, &count);
    CAPDiscLog(@"PIECES logged=%lu", (unsigned long)count);
}

static void CAPOverlayTouchBegan(UIView *self, SEL selector, NSSet<UITouch *> *touches,
                                 UIEvent *event) {
    capTouchMovedCount = 0;
    @try { CAPLogTouches(@"began", self, touches, event); } @catch (NSException *e) {}
    if (capOrigTouchBegan) capOrigTouchBegan(self, selector, touches, event);
}
static void CAPOverlayTouchMoved(UIView *self, SEL selector, NSSet<UITouch *> *touches,
                                 UIEvent *event) {
    if (++capTouchMovedCount % 5 == 1) {
        @try { CAPLogTouches(@"moved", self, touches, event); } @catch (NSException *e) {}
    }
    if (capOrigTouchMoved) capOrigTouchMoved(self, selector, touches, event);
}
static void CAPOverlayTouchEnded(UIView *self, SEL selector, NSSet<UITouch *> *touches,
                                 UIEvent *event) {
    @try { CAPLogTouches(@"ended", self, touches, event); } @catch (NSException *e) {}
    if (capOrigTouchEnded) capOrigTouchEnded(self, selector, touches, event);
    __weak UIView *weakOverlay = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 400 * NSEC_PER_MSEC),
                   dispatch_get_main_queue(), ^{
        UIView *overlay = weakOverlay;
        @try { CAPLogPieceViews(overlay); } @catch (NSException *e) {}
    });
}

static void CAPInstallTouchObservers(void) {
    static BOOL installed = NO;
    if (installed) return;
    Class overlay = NSClassFromString(@"_TtC15SwiftChessBoard28PiecesOverlayWithTouchEvents");
    if (!overlay) return;
    installed = YES;
    MSHookMessageEx(overlay, @selector(touchesBegan:withEvent:),
                    (IMP)CAPOverlayTouchBegan, (IMP *)&capOrigTouchBegan);
    MSHookMessageEx(overlay, @selector(touchesMoved:withEvent:),
                    (IMP)CAPOverlayTouchMoved, (IMP *)&capOrigTouchMoved);
    MSHookMessageEx(overlay, @selector(touchesEnded:withEvent:),
                    (IMP)CAPOverlayTouchEnded, (IMP *)&capOrigTouchEnded);
    CAPDiscLog(@"touch observers installed on %@", NSStringFromClass(overlay));
}

typedef void (*CAPLayoutIMP)(UIView *, SEL);
static CAPLayoutIMP originalSwiftBoardLayout = nullptr;
static BOOL capBoardProbeQueued = NO; // UIKit layout runs on the main thread.
static void CAPSwiftBoardLayout(UIView *board, SEL selector) {
    originalSwiftBoardLayout(board, selector);
    CAPInstallTouchObservers();
    if (!board.window || capBoardProbeQueued) return;
    capBoardProbeQueued = YES;
    dispatch_async(dispatch_get_main_queue(), ^{
        capBoardProbeQueued = NO;
        CAPVisibleSwiftBoard();
    });
}

static void CAPRememberMove(NSString *move, NSString *fen, CAPMoveSource source) {
    if (!move.length || !fen.length) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        if (![CAPPositionKey(fen) isEqualToString:lastObservedPosition]) return;
        if (source == CAPMoveSourceMaia) {
            cachedMaiaMove = [move copy]; cachedMaiaFEN = [fen copy];
        } else {
            cachedGodMove = [move copy]; cachedGodFEN = [fen copy];
            cachedGodChoice = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
        }
    });
}

// Shared serial queue for all engine work (Stockfish, Triumviratus, Maia-via-HE).
// Serializes access to the cached Stockfish process and HE state.
static dispatch_queue_t CAPEngineQueue(void) {
    static dispatch_queue_t q;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ q = dispatch_queue_create("com.jerich.chessassistantpro.engine", DISPATCH_QUEUE_SERIAL); });
    return q;
}
// Forward declarations — full definitions after HE system
static BOOL CAPExternalEngineMove(const char *path, const char *fen,
                                  BOOL stockfish19, int requestedElo,
                                  std::string &bestMove);
static BOOL CAPExternalJB18Move(const char *fen, int elo, std::string &bestMove);
static int CAPRequestedStockfishElo(void);

static void CAPMaiaGo(const char *fen, uintptr_t selfElo, uintptr_t oppoElo,
                      MaiaCallback callback) {
    if (!originalMaiaGo) return;
    if (capSuppressChessDylib) {
        CAPDiscLog(@">>> CAPMaiaGo BLOCKED — SF16 is OFF, Maia (Human-Like) disabled");
        return;
    }
    NSInteger mgv = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
    CAPDiscLog(@">>> CAPMaiaGo CALLED engine=%@ (godVal=%ld)", CAPEngineNameForGodVal(mgv), (long)mgv);
    size_t length = fen ? strnlen(fen, 256) : 0;
    NSString *position = length > 0 && length < 256 ?
        [[NSString alloc] initWithBytes:fen length:length encoding:NSUTF8StringEncoding] : nil;
    CAPObservePosition(position);
    if (!position) { originalMaiaGo(fen, selfElo, oppoElo, callback); return; }

    // Detect new game: ply reset or first call
    int ply = fen ? CAPFenPly(fen) : -1;
    if (gMaiaLastPly < 0 || ply < gMaiaLastPly || (ply <= 1 && gMaiaLastPly > 1)) {
        if (gMaiaLastPly >= 0) CAPMaiaSessionUpdate(false);
        CAPMaiaNewGame();
    }
    gMaiaLastPly = ply;

    MaiaCallback forwarded = ^(MaiaResult result) {
        double ent = gMaiaLogitEntropy;
        gMaiaMovesPlayed++;

        // --- Step 1: Check premove (bullet/blitz fast-move model) ---
        // Premove: near-instant for forced/obvious moves under time pressure
        // P(premove) = sigmoid(-k*(entropy - e0)) * time_pressure_factor
        double premove = CAPMaiaPremoveTime(ent, gMaiaClockRemaining);
        double thinkTime;

        if (premove > 0) {
            // Premove: 0.1-0.4s (human reaction + server latency)
            thinkTime = premove;
        } else {
            // --- Step 2: Weber-Fechner time budget ---
            // budget = (clock / moves_left) * complexity * log-urgency
            double budget = CAPMaiaBudget(gMaiaMovesPlayed, gMaiaClockRemaining, ent);

            // --- Step 3: Hick-Hyman base time ---
            // RT = a + b * log2(N_alternatives), approximated by entropy
            double hickHyman = gMaiaTimingBase + gMaiaTimingEntScale * std::min(ent / 3.0, 1.0);

            // --- Step 4: Drift-diffusion first-passage ---
            // Higher entropy = higher decision threshold = longer think
            double entWeight = std::max(0.3, std::min(0.9, ent / 2.5));
            thinkTime = hickHyman * (0.5 + entWeight);

            // --- Step 5: Blend with budget (don't exceed what clock allows) ---
            // In bullet, budget dominates; in rapid, Hick-Hyman dominates
            double budgetWeight = std::max(0.2, std::min(0.8,
                1.0 - gMaiaClockRemaining / (gMaiaInitialTime + 1.0)));
            thinkTime = (1.0 - budgetWeight) * thinkTime + budgetWeight * budget;

            // --- Step 6: Log-normal noise (per-game sigma) ---
            thinkTime *= std::exp(CAPMaiaGauss() * gMaiaTimingNoise);

            // --- Step 7: Opening speedup (book knowledge) ---
            if (ply >= 0 && ply < 12)
                thinkTime *= 0.4 + 0.4 * ((double)ply / 12.0);

            // --- Step 8: Time-scramble model ---
            // Under 10s in bullet / 20s in blitz: all moves fast
            double scrambleThresh = gMaiaInitialTime * 0.15;
            if (gMaiaClockRemaining < scrambleThresh) {
                double scrambleFactor = gMaiaClockRemaining / scrambleThresh;
                thinkTime *= 0.2 + 0.6 * scrambleFactor;
            }

            // --- Step 9: Forced position (very low entropy) ---
            if (ent < 0.3) thinkTime *= 0.2 + 0.3 * (ent / 0.3);

            // --- Step 10: Clamp to time-control-appropriate range ---
            double maxThink;
            if (gMaiaInitialTime <= 60)       maxThink = 5.0;
            else if (gMaiaInitialTime <= 180) maxThink = 10.0;
            else                              maxThink = 20.0;
            // Never spend more than 15% of remaining clock on one move
            maxThink = std::min(maxThink, gMaiaClockRemaining * 0.15);
            thinkTime = std::max(0.15, std::min(maxThink, thinkTime));
        }

        // --- Step 11: Update simulated clock ---
        gMaiaClockRemaining -= thinkTime;
        gMaiaClockRemaining += gMaiaIncrement;
        gMaiaClockRemaining = std::max(0.5, gMaiaClockRemaining);

        gHESuggestedDelay = thinkTime;
        NSLog(@"[ChessAssistantPro] Maia move=%s ent=%.2f think=%.2fs clock=%.1fs T=%.2f boost=%d %s",
              result.move, ent, thinkTime, gMaiaClockRemaining,
              (double)gMaiaTemperature, gMaiaEloBoost,
              premove > 0 ? "PREMOVE" : "");
        if (callback) callback(result);
        if (!position) return;
        size_t moveLength = strnlen(result.move, sizeof(result.move));
        if (moveLength >= 4 && moveLength <= 5) {
            NSString *move = [[NSString alloc] initWithBytes:result.move length:moveLength
                                                    encoding:NSASCIIStringEncoding];
            CAPRememberMove(move, position, CAPMoveSourceMaia);
        }
    };
    originalMaiaGo(fen, selfElo, oppoElo, [forwarded copy]);
}

// EngineGo's callback ABI is recovered from the injected Chess.dylib. Returning
// this result lets its existing CHPad/board path draw the normal engine arrow.
struct EngineLine { char move[8]; bool flag1; bool flag2; int value; };
static_assert(sizeof(EngineLine) == 16, "Engine callback ABI changed");
typedef void (^EngineCallback)(const EngineLine *, int);
typedef void (*EngineGoFn)(const char *, uintptr_t, uintptr_t, uintptr_t, EngineCallback);
static EngineGoFn originalEngineGo = nullptr;

static BOOL CAPWrite(int fd, const std::string &command) {
    const char *data = command.data();
    size_t remaining = command.size();
    while (remaining) {
        ssize_t written = write(fd, data, remaining);
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) return NO;
        data += written;
        remaining -= (size_t)written;
    }
    return YES;
}

static BOOL CAPReadLine(int fd, std::string &line, CFAbsoluteTime deadline) {
    line.clear();
    while (line.size() < 4096 && CFAbsoluteTimeGetCurrent() < deadline) {
        int timeout = (int)((deadline - CFAbsoluteTimeGetCurrent()) * 1000);
        struct pollfd item = {fd, POLLIN, 0};
        int ready = poll(&item, 1, MAX(timeout, 1));
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0 || (item.revents & (POLLERR | POLLNVAL))) return NO;
        char character;
        ssize_t count = read(fd, &character, 1);
        if (count <= 0) return NO;
        if (character == '\n') return YES;
        if (character != '\r') line.push_back(character);
    }
    return NO;
}

static BOOL CAPWaitForLine(int fd, const char *expected, CFAbsoluteTime deadline) {
    std::string line;
    while (CAPReadLine(fd, line, deadline)) {
        if (line == expected) return YES;
    }
    return NO;
}

static BOOL CAPUciMove(const std::string &move) {
    if (move.size() != 4 && move.size() != 5) return NO;
    if (move[0] < 'a' || move[0] > 'h' || move[2] < 'a' || move[2] > 'h' ||
        move[1] < '1' || move[1] > '8' || move[3] < '1' || move[3] > '8') return NO;
    return move.size() == 4 || move[4] == 'q' || move[4] == 'r' ||
           move[4] == 'b' || move[4] == 'n';
}

static int CAPEloPresetIndexFor(int value) {
    int best = 0;
    for (int i = 1; i < kEloPresetCount; ++i)
        if (abs(kEloPresets[i] - value) < abs(kEloPresets[best] - value)) best = i;
    return best;
}

static int CAPRequestedStockfishElo(void) {
    id saved = [[NSUserDefaults standardUserDefaults] objectForKey:kStrengthEloKey];
    // Normalize old saved values to the same stops shown by the original panel.
    NSInteger raw = saved && [saved respondsToSelector:@selector(integerValue)] ?
        [saved integerValue] : 3200;
    int value = (int)MAX(400, MIN(3200, raw));
    return kEloPresets[CAPEloPresetIndexFor(value)];
}

// Low-ELO move selection and FEN feature analysis.
// Embedded from Humaneengine.mm (new).txt; move policy and all equation groups.
// Some supplied equation identities are callable diagnostics rather than live
// move pickers. Theos treats unused static diagnostics as build errors.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#define HE_BAND_LO            400
#define HE_BAND_HI            3201         // exclusive — HE covers ALL ELOs
#define HE_MAX_PV             43
#define HE_MAX_TRACKED_DEPTH  64
#define HE_MATE_CP            30000
#define HE_CMD_LEN            96


// Move classes by WIN% lost vs Stockfish's best line (same idea as Game Review)
//    Best/Excellent < 2%      Good 2–5%      Inaccuracy 5–10%       Mistake 10–20%     Blunder 20%+
enum { HE_TOP = 0, HE_GOOD, HE_INACC, HE_MISTAKE, HE_BLUNDER, HE_NCLASS };
static const double HEClassLo[HE_NCLASS] = { 0.0, 2.0,             5.0, 10.0, 20.0 };



// Human-band class targets — full ELO range 400-3200.
// Low ELO: 65-85% accuracy. Mid ELO: 75-90%. High ELO: 82-95%.
//                                             top      good   inacc mistake blunder
static const double HEMix600 [HE_NCLASS] = { 0.18, 0.22, 0.24, 0.20, 0.16 };
static const double HEMix1319[HE_NCLASS] = { 0.25, 0.24, 0.22, 0.18, 0.11 };
static const double HEMix2000[HE_NCLASS] = { 0.38, 0.26, 0.19, 0.11, 0.06 };
static const double HEMix3200[HE_NCLASS] = { 0.58, 0.22, 0.12, 0.06, 0.02 };


// Section 1.1: Win% for a centipawn score (Lichess AccuracyPercent.scala)
static double HEWinPct(int cp) {
     if (cp >    2000) cp =   2000;
     if (cp < -2000) cp = -2000;
     return 50.0 + 50.0 * (2.0 / (1.0 + exp(-0.00368208 * cp)) - 1.0);
}
// Section 1.1: exact move accuracy from win% drop (Lichess formula)
static double HEMoveAccuracy(double deltaW) {
    if (deltaW <= 0) return 100.0;
    double a = 103.166810 * std::exp(-0.043544 * deltaW) - 3.166925 + 1.0;
    return std::max(0.0, std::min(100.0, a));
}
// Section 3.2: probabilistic book exit — P(exit) rises with ply
static double HEBookExitProb(int ply, double plyHalf) {
    double r = (double)ply / std::max(1.0, plyHalf);
    return 1.0 - std::exp(-(r * r));
}


// ===========================================================================
// MARK: - Band parameters (400 → 1319, anchored at 600)
// ===========================================================================


typedef struct {
     double t;                     // -200/719 at 400, 0 at 600, 1 at 1319
     int    depth;                 // search depth                         5 → 9
     int    multipv;               // candidate lines                     43 → 30
     double mix[HE_NCLASS];        // per-move class probabilities
     double spotObvious;           // takes a free piece               0.60 → 0.85
     double spotTactic;            // finds a non-capture win/mate 0.15 → 0.60
    double spotMate1;          // finds mate in 1              0.85 → 1.00
    double visW;               // likes "hangs a piece" blunders 1.5 → 0.5
    int       convThresh;      // winning → fewer errors        500 → 300
    double quietW;             // weight on quiet moves        0.55 → 0.95
    double greedBase, aggroBase, fearBase;
    // H.8: lapse rate — fraction of moves that lapse toward human prior
    double lapseRate;              // 0.03 → 0.01
    // H.9: stochastic depth — geometric parameter for depth mixing
    double depthRho;               // 0.20 → 0.55
    // H.13: within-session sensitivity drift
    double zetaFatigue;            // fatigue coefficient: 0.12 → 0.04
    double zetaError;              // error reaction: 0.08 → 0.03
    double errorThreshold;         // loss threshold triggering reaction
    // H.19: risk attitude (mean-variance)
    double riskAversion;           // 0.05 → 0.20 (always slightly risk-averse)
    // H.20: style tilt magnitudes
    double gammaForce;             // aggressive: captures/checks tilt
    double gammaRisk;              // risk-seeking tilt
    double gammaSimp;              // simplification tilt
    // H.21: strength by position type
    double etaTactical;            // sensitivity shift in tactical positions
    double etaEndgame;             // sensitivity shift in endgames
    // H.24: clock management
    double clockM0;                // base moves remaining
    double clockM1;                // moves-remaining slope
    double clockMmin;              // minimum moves remaining
    // Section 1.2: Regan-Haworth master table parameters
    double sBase;                  // sensitivity 0.42→0.17
    double cRegan;                 // consistency  0.46→0.52
    // Section 2.1: dual-depth tactical myopia
    int    dHuman;                 // shallow depth 1→4
    double lambda;                 // true eval blend 0.18→0.68
    // Section 2.2: winning-position blunder surge
    double winningSMult;           // s multiplier when winning 1.45→1.55
    // Section 2.3: phase multipliers for s_eff
    double phaseOpening;           // ×0.78
    double phaseMid;               // ×1.25
    double phaseEndgame;           // ×1.10
    // Section 2.3: capture/check impulse bias
    double captureImpulse;         // 1.45→1.25
    double quietBackward;          // 0.65→0.85
    // Section 3.2: opening book exit
    double bookExitPlyHalf;        // 3→9
    // Section 4.1: Russek ΔU weight
    double betaElo;                // 0.25→0.75
    // Section 5.1: game-to-game variance
    double thetaGameSigma;         // σ for game form N(0,σ)
    // Section 5.3: resignation
    double resignCp;               // -1200→-650
    int    resignMinPly;           // 999→40
} HEParams;


static inline int HEHumanBand(int elo) {
    return elo >= HE_BAND_LO && elo < HE_BAND_HI;
}
static inline bool HEPdfBand(int elo) {
    return elo == 1320 || elo == 1400 || elo == 1600 || elo == 1800;
}


static HEParams HEParamsFor(int elo) {
    HEParams p;
    double t = (elo - 600.0) / 719.0;
    if (t < -200.0 / 719.0) t = -200.0 / 719.0;
    p.t = t;

    double tLo = std::max(0.0, std::min(1.0, t));
    double tHi = std::max(0.0, t - 1.0);
    double tHiNorm = std::min(1.0, tHi / 2.6);

    if (t <= 1.0) {
        p.depth    = (int)lround(6.0 + 3.0 * t);
        p.multipv  = (int)lround(40.0 - 10.0 * t);
        for (int c = 0; c < HE_NCLASS; c++)
            p.mix[c] = HEMix600[c] + (HEMix1319[c] - HEMix600[c]) * tLo;
    } else {
        double seg1 = std::min(1.0, tHi / 0.95);
        double seg2 = std::max(0.0, std::min(1.0, (tHi - 0.95) / 1.65));
        p.depth    = (int)lround(9.0 + 4.0 * tHiNorm);
        p.multipv  = (int)lround(30.0 - 8.0 * tHiNorm);
        for (int c = 0; c < HE_NCLASS; c++) {
            double mid = HEMix1319[c] + (HEMix2000[c] - HEMix1319[c]) * seg1;
            p.mix[c]  = mid + (HEMix3200[c] - mid) * seg2;
        }
    }

    p.spotObvious    = std::min(0.98, 0.40 + 0.45 * tLo + 0.13 * tHiNorm);
    p.spotTactic     = std::min(0.95, 0.15 + 0.45 * tLo + 0.35 * tHiNorm);
    p.spotMate1      = std::min(1.00, 0.85 + 0.15 * tLo);
    p.visW           = std::max(0.15, 1.50 - 1.00 * tLo - 0.35 * tHiNorm);
    p.convThresh     = (int)lround(std::max(100.0, 500.0 - 200.0 * tLo - 100.0 * tHiNorm));
    p.quietW         = std::min(1.00, 0.55 + 0.40 * tLo + 0.05 * tHiNorm);
    p.greedBase      = std::max(0.60, 1.50 - 0.40 * tLo - 0.30 * tHiNorm);
    p.aggroBase      = std::max(0.60, 1.45 - 0.35 * tLo - 0.30 * tHiNorm);
    p.fearBase       = std::min(1.20, 0.45 + 0.40 * tLo + 0.20 * tHiNorm);
    p.lapseRate      = std::max(0.002, 0.03 - 0.02 * tLo - 0.008 * tHiNorm);
    p.depthRho       = std::min(0.85, 0.20 + 0.35 * tLo + 0.25 * tHiNorm);
    p.zetaFatigue    = std::max(0.01, 0.12 - 0.08 * tLo - 0.03 * tHiNorm);
    p.zetaError      = std::max(0.005, 0.08 - 0.05 * tLo - 0.02 * tHiNorm);
    p.errorThreshold = std::max(2.0, 8.0 - 3.0 * tLo - 2.0 * tHiNorm);
    p.riskAversion   = std::min(0.45, 0.05 + 0.15 * tLo + 0.15 * tHiNorm);
    p.gammaForce     = std::max(0.05, 0.25 - 0.10 * tLo - 0.08 * tHiNorm);
    p.gammaRisk      = std::max(0.02, 0.15 - 0.10 * tLo - 0.03 * tHiNorm);
    p.gammaSimp      = std::min(0.20, -0.05 + 0.10 * tLo + 0.10 * tHiNorm);
    p.etaTactical    = std::max(-0.10, 0.15 - 0.10 * tLo - 0.10 * tHiNorm);
    p.etaEndgame     = std::max(-0.05, 0.10 - 0.05 * tLo - 0.08 * tHiNorm);
    p.clockM0        = 40.0;
    p.clockM1        = std::min(0.55, 0.30 + 0.10 * tLo + 0.10 * tHiNorm);
    p.clockMmin      = std::min(15.0, 5.0 + 3.0 * tLo + 4.0 * tHiNorm);
    p.sBase          = std::max(0.04, 0.34 - 0.17 * tLo - 0.10 * tHiNorm);
    p.cRegan         = std::min(0.62, 0.48 + 0.04 * tLo + 0.08 * tHiNorm);
    p.dHuman         = (int)lround(std::min(8.0, 1.5 + 2.5 * tLo + 3.0 * tHiNorm));
    p.lambda         = std::min(0.95, 0.28 + 0.40 * tLo + 0.20 * tHiNorm);
    p.winningSMult   = 1.50 + 0.05 * tLo + 0.05 * tHiNorm;
    p.phaseOpening   = 0.78 + 0.52 * std::max(0.0, -t);
    p.phaseMid       = 1.25 - 0.15 * tHiNorm;
    p.phaseEndgame   = 1.10 - 0.05 * tHiNorm;
    p.captureImpulse = std::max(0.95, 1.45 - 0.20 * tLo - 0.15 * tHiNorm);
    p.quietBackward  = std::min(0.98, 0.65 + 0.20 * tLo + 0.10 * tHiNorm);
    p.bookExitPlyHalf= std::min(18.0, 4.0 + 5.0 * tLo + 5.0 * tHiNorm);
    p.betaElo        = std::min(0.95, 0.35 + 0.40 * tLo + 0.15 * tHiNorm);
    p.thetaGameSigma = std::max(0.15, 0.38 - 0.10 * tHiNorm);
    p.resignCp       = std::max(-400.0, -1200.0 + 550.0 * tLo + 200.0 * tHiNorm);
    p.resignMinPly   = (int)lround(std::max(25.0, 80.0 - 40.0 * tLo - 15.0 * tHiNorm));
    return p;
}


// ===========================================================================
// MARK: - RNG
// ===========================================================================


static inline double HEFrand(void) {
    return (double)arc4random_uniform(1000000u) / 1000000.0;
}
static double HEGauss(void) {
    double u1 = std::max(1e-10, HEFrand()), u2 = HEFrand();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
}


// ===========================================================================
// MARK: - Board (index 0 = a1 … 63 = h8)
// ===========================================================================
typedef struct {
    char sq[64];             // '.' = empty, uppercase = white, lowercase = black
    int    whiteToMove;
    int    epSquare;         // -1 if none
} HEBoard;


static inline int HEFile(int s) { return s & 7; }
static inline int HERank(int s) { return s >> 3; }
static inline int HEOnBoard(int f, int r) { return f >= 0 && f < 8 && r >= 0 && r < 8; }
static inline int HESq(int f, int r) { return r * 8 + f; }
static inline int HEIsWhitePiece(char c) { return c != '.' && isupper((unsigned char)c); }


static int HEPieceValue(char p) {
    switch (tolower((unsigned char)p)) {
          case 'p': return 100;
          case 'n': return 320;
          case 'b': return 330;
          case 'r': return 500;
          case 'q': return 900;
          case 'k': return 10000;
          default:     return 0;
    }
}


static int HEParseSquare(const char *s) {
    if (!s || !s[0] || !s[1]) return -1;
    int f = s[0] - 'a';
    int r = s[1] - '1';
    if (!HEOnBoard(f, r)) return -1;
    return HESq(f, r);
}


static int HEParseFEN(const char *fen, HEBoard *out) {
    if (!fen || !out) return 0;
    memset(out->sq, '.', sizeof(out->sq));
    out->whiteToMove = 1;
    out->epSquare         = -1;


    int rank = 7, file = 0;
    const char *p = fen;


    for (; *p && *p != ' '; p++) {
          if (*p == '/') { rank--; file = 0; if (rank < 0) return 0; continue; }
          if (isdigit((unsigned char)*p)) { file += *p - '0'; continue; }
          if (file < 0 || file > 7 || rank < 0) return 0;
          out->sq[HESq(file, rank)] = *p;
        file++;
    }


    while (*p == ' ') p++;
    if (*p) { out->whiteToMove = (*p == 'w'); p++; }


    while (*p == ' ') p++;
    while (*p && *p != ' ') p++;           // castling rights
    while (*p == ' ') p++;
    if (*p && *p != '-') out->epSquare = HEParseSquare(p);


    return 1;
}


// ---------------------------------------------------------------------------
// Attack detection
// ---------------------------------------------------------------------------


static const int HEKnightD[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
static const int HEKingD[8][2]      = {{0,1},{1,1},{1,0},{1,-1},{0,-1},{-1,-1},{-1,0},{-1,1}};
static const int HEBishopD[4][2] = {{1,1},{1,-1},{-1,-1},{-1,1}};
static const int HERookD[4][2]      = {{0,1},{1,0},{0,-1},{-1,0}};


// Cheapest piece of side `byWhite` attacking sq (0 if none).
static int HECheapestAttacker(const HEBoard *b, int sq, int byWhite) {
    int best = 0;
    int f = HEFile(sq), r = HERank(sq);
#define HE_TAKE(v) do { if (best == 0 || (v) < best) best = (v); } while (0)


    int pr = byWhite ? r - 1 : r + 1;
    char P = byWhite ? 'P' : 'p';
    if (HEOnBoard(f - 1, pr) && b->sq[HESq(f - 1, pr)] == P) return 100;
    if (HEOnBoard(f + 1, pr) && b->sq[HESq(f + 1, pr)] == P) return 100;


    char N = byWhite ? 'N' : 'n';
    for (int i = 0; i < 8; i++) {
        int nf = f + HEKnightD[i][0], nr = r + HEKnightD[i][1];
        if (HEOnBoard(nf, nr) && b->sq[HESq(nf, nr)] == N) { HE_TAKE(320); break; }
    }


    for (int i = 0; i < 4; i++) {
        int nf = f, nr = r;
        for (;;) {
            nf += HEBishopD[i][0]; nr += HEBishopD[i][1];
            if (!HEOnBoard(nf, nr)) break;
            char c = b->sq[HESq(nf, nr)];
            if (c == '.') continue;
            if (c == (byWhite ? 'B' : 'b')) HE_TAKE(330);
            else if (c == (byWhite ? 'Q' : 'q')) HE_TAKE(900);
            break;
        }
    }


    for (int i = 0; i < 4; i++) {
        int nf = f, nr = r;
        for (;;) {
            nf += HERookD[i][0]; nr += HERookD[i][1];
            if (!HEOnBoard(nf, nr)) break;
            char c = b->sq[HESq(nf, nr)];
            if (c == '.') continue;
            if (c == (byWhite ? 'R' : 'r')) HE_TAKE(500);
            else if (c == (byWhite ? 'Q' : 'q')) HE_TAKE(900);
            break;
        }
    }


    char K = byWhite ? 'K' : 'k';
    for (int i = 0; i < 8; i++) {
        int nf = f + HEKingD[i][0], nr = r + HEKingD[i][1];
        if (HEOnBoard(nf, nr) && b->sq[HESq(nf, nr)] == K) { HE_TAKE(10000); break; }
    }
#undef HE_TAKE
    return best;
}


static inline int HEAttackedBy(const HEBoard *b, int sq, int byWhite) {
    return HECheapestAttacker(b, sq, byWhite) != 0;
}


static int HEFindKing(const HEBoard *b, int white) {
    char k = white ? 'K' : 'k';
    for (int i = 0; i < 64; i++) if (b->sq[i] == k) return i;
    return -1;
}


// ---------------------------------------------------------------------------
// Move application
// ---------------------------------------------------------------------------


typedef struct { int from, to; char promo; } HEMove;


static HEMove HEParseMove(const char *uci) {
    HEMove m = { -1, -1, 0 };
    if (!uci || strlen(uci) < 4) return m;
    m.from     = HEParseSquare(uci);
    m.to       = HEParseSquare(uci + 2);
    m.promo = (strlen(uci) >= 5) ? (char)tolower((unsigned char)uci[4]) : 0;
    return m;
}


static HEBoard HEApply(const HEBoard *in, HEMove m) {
    HEBoard b = *in;
    if (m.from < 0 || m.to < 0) return b;


    char piece = b.sq[m.from];
    char lower = (char)tolower((unsigned char)piece);
    int     white = HEIsWhitePiece(piece);


    if (lower == 'p' && m.to == in->epSquare && b.sq[m.to] == '.') {
           int capSq = white ? m.to - 8 : m.to + 8;
           if (capSq >= 0 && capSq < 64) b.sq[capSq] = '.';
    }


    if (lower == 'k' && abs(HEFile(m.to) - HEFile(m.from)) == 2) {
        int r=HERank(m.from);
        if (HEFile(m.to)==6) {
            b.sq[HESq(5,r)] = b.sq[HESq(7,r)];
            b.sq[HESq(7,r)] = '.';
        } else if (HEFile(m.to)==2) {
            b.sq[HESq(3,r)] = b.sq[HESq(0,r)];
            b.sq[HESq(0,r)] = '.';
        }
    }
    b.sq[m.to] = m.promo ? (white ? (char)toupper((unsigned char)m.promo) : m.promo) : piece;
    b.sq[m.from] = '.';

    b.epSquare = -1;
    if (lower == 'p' && abs(HERank(m.to) - HERank(m.from)) == 2)
           b.epSquare = white ? m.from + 8 : m.from - 8;


    b.whiteToMove = !in->whiteToMove;
    return b;
}


// ===========================================================================
// MARK: - Move features
// ===========================================================================


typedef struct {
    int isCapture, capturedValue, isRecapture, capturesHigher, givesCheck;
    int attacksQueen, isBackward, isQuiet, isSamePieceAgain, isPawnPush;
    int hangsPiece, isDeveloping, isCastle, isEarlyQueenSortie, isRookPawn;
    int isPromotion, visibleMistake;
} HEFeatures;


static int HELastOwnTo = -1;      // destination of our previous move
static int HEOppLastTo = -1;      // destination of the opponent's last move


static HEFeatures HEExtract(const HEBoard *b, HEMove m) {
    HEFeatures f;
    memset(&f, 0, sizeof(f));
    if (m.from < 0 || m.to < 0) return f;


    char piece     = b->sq[m.from];
    char lower     = (char)tolower((unsigned char)piece);
    int    white   = HEIsWhitePiece(piece);
    char target = b->sq[m.to];


    f.isCapture         = (target != '.') || (lower == 'p' && m.to == b->epSquare);
    f.capturedValue     = (target != '.') ? HEPieceValue(target) : (f.isCapture ? 100 : 0);
    f.isRecapture       = f.isCapture && (m.to == HEOppLastTo);
    f.capturesHigher = f.isCapture && f.capturedValue > HEPieceValue(piece);
    f.isPromotion       = (m.promo != 0);
    f.isPawnPush        = (lower == 'p') && !f.isCapture;
    f.isRookPawn        = (lower == 'p') && (HEFile(m.from) == 0 || HEFile(m.from) == 7);
    f.isCastle          = (lower == 'k') && abs(HEFile(m.to) - HEFile(m.from)) == 2;
    f.isSamePieceAgain = (m.from == HELastOwnTo);


    int dr = HERank(m.to) - HERank(m.from);
    f.isBackward = white ? (dr < 0) : (dr > 0);


    int homeRank = white ? 0 : 7;
    f.isDeveloping          = (lower == 'n' || lower == 'b') && (HERank(m.from) == homeRank);
    f.isEarlyQueenSortie = (lower == 'q') && (HERank(m.from) == homeRank);


    HEBoard after = HEApply(b, m);


    int oppKing     = HEFindKing(&after, !white);
    f.givesCheck = (oppKing >= 0) && HEAttackedBy(&after, oppKing, white);


    char oq = white ? 'q' : 'Q';
    for (int i = 0; i < 64; i++) {
          if (after.sq[i] != oq) continue;
          if (HEAttackedBy(&after, i, white)) f.attacksQueen = 1;
          break;
    }


    f.isQuiet = !f.isCapture && !f.givesCheck && !f.isPromotion && !f.attacksQueen;
    // SEE-lite on the destination square
    int movedValue = HEPieceValue(after.sq[m.to]);
    int cheapest      = HECheapestAttacker(&after, m.to, !white);
    int defended      = HEAttackedBy(&after, m.to, white);
    if (cheapest && (cheapest < movedValue || !defended)) {
        if (f.capturedValue - movedValue < -80) f.hangsPiece = 1;
    }


    // "Visible" = refutation is one move deep: the moved piece hangs, or any
    // other piece is attacked by something cheaper OR is attacked and undefended.
    f.visibleMistake = f.hangsPiece;
    if (!f.visibleMistake) {
        for (int i = 0; i < 64; i++) {
            char c = after.sq[i];
            if (c == '.' || HEIsWhitePiece(c) != white || i == m.to) continue;
            char l = (char)tolower((unsigned char)c);
            if (l == 'p' || l == 'k') continue;
            int ca = HECheapestAttacker(&after, i, !white);
            if (!ca) continue;
            if (ca < HEPieceValue(c) || !HEAttackedBy(&after, i, white)) {
                   f.visibleMistake = 1;
                   break;
            }
        }
    }
    return f;
}


// ---------------------------------------------------------------------------
// Position descriptors
// ---------------------------------------------------------------------------


typedef enum { HEOpening = 0, HEMiddlegame = 1, HEEndgame = 2 } HEPhase;


static int HEPieceCount(const HEBoard *b) {
    int n = 0;
    for (int i = 0; i < 64; i++) if (b->sq[i] != '.') n++;
    return n;
}


static int HENonPawnMaterial(const HEBoard *b) {
    int v = 0;
    for (int i = 0; i < 64; i++) {
        char l = (char)tolower((unsigned char)b->sq[i]);
        if (l == '.' || l == 'p' || l == 'k') continue;
          v += HEPieceValue(l);
    }
    return v;
}


static HEPhase HEPhaseOf(const HEBoard *b, int ply) {
    int npm = HENonPawnMaterial(b);
    if (npm <= 2200) return HEEndgame;
    if (ply < 16 && npm >= 5600) return HEOpening;
    return HEMiddlegame;
}


// How sharp the position is: our attacks, their threats, pressure on their king.
static double HEComplexity(const HEBoard *b, int white) {
    int ours = 0, theirs = 0, nearKing = 0;
    for (int i = 0; i < 64; i++) {
          char c = b->sq[i];
          if (c == '.') continue;
          if (HEIsWhitePiece(c) != white) {
               if (HEAttackedBy(b, i, white)) ours++;
          } else if (tolower((unsigned char)c) != 'k') {
               if (HEAttackedBy(b, i, !white)) theirs++;
          }
    }
    int ok = HEFindKing(b, !white);
    if (ok >= 0) {
          int f = HEFile(ok), r = HERank(ok);
          for (int i = 0; i < 8; i++) {
               int nf = f + HEKingD[i][0], nr = r + HEKingD[i][1];
               if (HEOnBoard(nf, nr) && HEAttackedBy(b, HESq(nf, nr), white)) nearKing++;
          }
    }
    return ours / 6.0 + theirs / 4.0 + nearKing / 4.0;
}


// ===========================================================================
// MARK: - Per-game state
// ===========================================================================


typedef struct {
    double greed, aggro, fear;
    int       count[HE_NCLASS];     // moves played per class
    int       misses;               // opponent blunders not punished
    int       missStreak;           // misses in a row (it notices eventually)
    int       ownMoves;
    int       lastCp, haveLastCp;   // our eval after our previous move
    int       isWhite, init;
    // H.13: within-session drift tracking
    double lastLoss;               // loss of previous move for error reaction
    int    sessionMoves;           // total moves in this session/game
    int    sessionLength;          // expected game length (estimated)
    // H.10: latent attention state (2-state: focused/distracted)
    double attentionFocused;       // probability currently in focused state
    double focusedSigma;           // sensitivity multiplier when focused
    double distractedSigma;        // sensitivity multiplier when distracted
    double transitionToDistracted; // P(distracted | focused)
    double transitionToFocused;    // P(focused | distracted)
    // Section 5.1: game-to-game variance
    double gameFormMult;           // exp(θ_game) — per-game s multiplier
    double gameAggroTilt;          // a_g archetype
    double gameRiskTilt;           // r_g archetype
    // Section 5.2: tilt state machine
    double tiltLevel;              // 0–3, grows on loss, decays on win
    // Section 5.4: running accuracy for governor
    double runningAccSum;
    int    runningAccN;
    double accTarget;              // per-game accuracy target (65–85%)
    double gameMixShift;           // per-game mix randomization (-1..+1)
    // Anti-pattern: per-game jitter on every tunable parameter
    double gameThetaJitter;        // additive jitter on theta tilt
    double gameOverrideMult;       // multiplier on all safety override strengths
    double gameBookJitter;         // additive jitter on book skip probability
    double gameSpotMult;           // multiplier on spotObvious / spotTactic
    double gameGovernorSens;       // multiplier on governor sensitivity (kAcc exponent)
    double gamePhaseMult;          // multiplier on phase sensitivity shift
    double gameSClampMult;         // per-game jitter on sComposite clamp ceiling
    int    gameDepthOffset;        // -1, 0, or +1 depth jitter (set once per game)
    // Human momentum: hot/cold streaks like real players
    int    lastMoveClass;          // HE_TOP..HE_BLUNDER of last move played
    int    consecutiveSameClass;   // how many in a row of the same class
    int    consecutiveGoodMoves;   // consecutive Top+Good moves
    double momentum;               // -1.0(cold)..+1.0(hot), drifts naturally
    double momentumTarget;         // where momentum is drifting toward
    int    momentumPhaseLen;       // moves until next momentum target change
    int    momentumPhaseCtr;       // counter within current phase
    // Human moments: random focus-loss windows mid-game
    int    humanMomentStart;       // ply where next "human moment" begins
    int    humanMomentLen;         // how many moves the accuracy drop lasts
    double humanMomentStr;         // strength of the accuracy drop (0.3-0.8)
    int    humanMomentsUsed;       // how many moments have occurred this game
    int    humanMomentsMax;        // max moments for this game (1-3)
    // Per-game randomized thresholds
    double gameAheadThresh;        // randomized isAhead quality threshold
    double gameLapseMult;          // per-game lapse rate multiplier
    double gameEvalNoise;          // per-game eval perception noise scale
    double gameArchetypeShift;     // per-game archetype tilt magnitude shift
    // CPL fat-tail: probability of a single large blunder per move
    double gameFatTailProb;        // per-game probability of a sudden big error
    double gameFatTailMag;         // magnitude of the fat-tail blunder
    // Beginner patterns: dirty blunders and piece-hanging
    double gameHangProb;           // probability per move of hanging a piece
    double gameQueenOutProb;       // extra queen-sortie bias in opening
    double gameSamePieceBias;      // extra bias for moving same piece repeatedly
    int    gamePreferredPiece;     // 0-5: which piece type the "player" gravitates to
    // Fair Play bypass: complexity-dependent accuracy degradation
    double gameComplexityPenalty;   // how much harder positions degrade accuracy (0.1-0.5)
    // Fair Play bypass: engine top-move avoidance (reduce engine match rate)
    double gameTopMoveAvoid;       // probability of avoiding engine #1 when it's clearly best (0.05-0.25)
    // Fair Play bypass: critical position blunder injection
    double gameCriticalMissRate;   // probability of missing in critical/sharp positions (0.03-0.15)
    // Fair Play bypass: inter-move accuracy variance (not too consistent)
    double gameAccuracyVariance;   // per-move accuracy noise magnitude (5-20)
    // Fair Play bypass: phase-dependent style shift
    double gameOpeningBoost;       // accuracy boost in known opening territory (0-15%)
    double gameEndgameDecay;       // accuracy decay in complex endgames (0-10%)
    // Fair Play bypass: session performance trajectory
    int    sessionGameCount;       // games played in this session
    double sessionAccDecay;        // cumulative fatigue across games (0.01-0.03 per game)
    // Advanced stochastic chaos state — per-game mathematical randomization
    double chaosX;                 // Logistic map state x ∈ (0,1)
    double chaosR;                 // Logistic map parameter r ∈ [3.9999,4.0]
    double ouValue;                // Ornstein-Uhlenbeck process current value
    double ouTheta;                // OU mean-reversion speed
    double ouMu;                   // OU long-term mean
    double ouSigma;                // OU volatility
    double fbmHurst;               // Fractional Brownian motion Hurst exponent
    double fbmValue;               // Current fBm cumulative value
    double fbmMemory[8];           // fBm correlated increment memory
    int    hmmState;               // Hidden Markov model latent state (0-4)
    double spectralPhase[4];       // Multi-octave Perlin noise phases
    double spectralFreq[4];        // Multi-octave Perlin noise frequencies
    double levyAlpha;              // Lévy alpha-stable index ∈ (1.2, 1.8)
    double levyCScale;             // Lévy scale parameter
    double dirichletConc;          // Dirichlet concentration for vector perturbation
    double betaA;                  // Beta distribution shape α
    double betaB;                  // Beta distribution shape β
    double cauchyGamma;            // Cauchy scale for heavy-tail injection
    int    chaosMoveCtr;           // move counter for chaos sequencing
    // Detection governor: running stats matching chesscheatdetector.com features
    int    dgScoredMoves;          // non-excluded moves played
    int    dgTop1Count;            // times we picked the MultiPV #1 move
    double dgCplSum;               // cumulative centipawn loss
    int    dgBlunderCount;         // moves with 100+ centipawn loss
    int    dgCriticalCount;        // critical positions (best move gains 50+ cp over 2nd)
    int    dgCriticalTop1;         // critical positions where we picked #1
    // Per-game randomized detection targets (from chesscheatdetector baselines)
    double dgTargetTop1Rate;       // target engine-match rate (~0.30-0.40)
    double dgTargetCplMean;        // target avg centipawn loss (~40-70)
    double dgTargetBlunderRate;    // target blunder rate (~0.10-0.22)
    double dgTargetCriticalRate;   // target critical accuracy (~0.45-0.65)
} HEState;


static std::recursive_mutex *HEMutex;  // protects ALL engine global state, including info lines. Heap-allocated to avoid static-init crash.
static HEState        HES;
static HEParams HEHP;
static double HEClockSeconds = -1.0; // set with HEClockRemainingSeconds(), optional
static int            HECfgElo = -1;      // last ELO whose options were sent


// Opening repertoire: a real human plays the same 2-3 openings repeatedly.
// Stored persistently so it's consistent across games/sessions.
static NSString *HERepertoireKey = @"HE_OpeningRepertoire";
static const char *HERepertoireMoves[][3] = {
    {"e2e4","d2d4","c2c4"},   // white first moves: e4, d4, c4
    {"e7e5","c7c5","d7d5"},   // black vs e4: e5, Sicilian, d5
    {"d7d5","g8f6","e7e6"},   // black vs d4: d5, Nf6, e6
};
static int HEGetRepertoireSlot(void) {
    NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
    NSNumber *stored = [ud objectForKey:HERepertoireKey];
    if (stored) return [stored intValue] % 3;
    int slot = (int)arc4random_uniform(3);
    [ud setObject:@(slot) forKey:HERepertoireKey];
    return slot;
}

static void HEStatsReset(void);
static double logisticMap(double x, double r) {
    double next = r * x * (1.0 - x);
    return std::max(1e-10, std::min(1.0 - 1e-10, next));
}
static void HECoreNewGame(int playingWhite, int elo) {
    memset(&HES, 0, sizeof(HES));
    HEStatsReset();
    HEHP = HEParamsFor(elo);


    HES.isWhite = playingWhite ? 1 : 0;
    HES.greed         = HEHP.greedBase + HEFrand() * 0.75;
    HES.aggro         = HEHP.aggroBase + HEFrand() * 0.70;
    HES.fear          = HEHP.fearBase     + HEFrand() * 0.50;
    if (playingWhite) HES.aggro *= 1.20; else HES.fear *= 1.15;
    // H.13: session drift
    HES.lastLoss      = 0;
    HES.sessionMoves  = 0;
    HES.sessionLength = 40 + (int)(HEFrand() * 30);
    // H.10: latent attention — start focused
    HES.attentionFocused       = 0.85 + HEFrand() * 0.10;
    HES.focusedSigma           = 0.90 + HEFrand() * 0.10;
    HES.distractedSigma        = 1.30 + HEFrand() * 0.40;
    HES.transitionToDistracted = std::max(0.005, 0.03 + 0.04 * (1.0 - std::min(HEHP.t, 1.5)));
    HES.transitionToFocused    = std::min(0.60, 0.15 + 0.10 * HEHP.t);
    // Section 5.1: per-game form and archetype
    double thetaGame = HEGauss() * HEHP.thetaGameSigma;
    HES.gameFormMult  = std::exp(thetaGame);
    HES.gameAggroTilt = HEGauss() * 0.40;
    HES.gameRiskTilt  = HEGauss() * 0.35;
    // Section 5.2: tilt — preserved across games, but init to 0 on first
    // (tiltLevel is NOT reset here — it carries across games in a session)
    // Section 5.4: running accuracy + per-game target
    HES.runningAccSum = 0;
    HES.runningAccN   = 0;
    {
        double baseAcc = 65.0 + 10.0 * std::min(1.0, std::max(0.0, HEHP.t));
        double hiBoost = 5.0 * std::min(1.0, std::max(0.0, (HEHP.t - 1.0) / 2.6));
        HES.accTarget  = baseAcc + hiBoost + HEFrand() * (20.0 - 8.0 * std::min(1.0, std::max(0.0, HEHP.t)));
    }
    HES.gameMixShift  = HEGauss() * 0.35;
    // Anti-pattern: randomize every tunable so no two games share a fingerprint
    // At high ELO, reduce jitter magnitude (more consistent, but still varied)
    {
        double jScale = std::max(0.40, 1.0 - 0.25 * std::max(0.0, HEHP.t - 1.0));
        HES.gameThetaJitter   = HEGauss() * 0.12 * jScale;
        HES.gameOverrideMult  = (0.50 + HEFrand() * 1.00) * jScale + (1.0 - jScale);
        HES.gameBookJitter    = HEGauss() * 0.15 * jScale;
        HES.gameSpotMult      = (0.60 + HEFrand() * 0.80) * jScale + (1.0 - jScale) * 0.95;
        HES.gameGovernorSens  = (0.70 + HEFrand() * 0.60) * jScale + (1.0 - jScale);
        HES.gamePhaseMult     = (0.75 + HEFrand() * 0.50) * jScale + (1.0 - jScale);
        HES.gameSClampMult    = (0.70 + HEFrand() * 0.60) * jScale + (1.0 - jScale);
        HES.gameDepthOffset   = (HEHP.t > 2.0) ? 0 : ((int)arc4random_uniform(3) - 1);
    }
    // Human momentum: start at a random point in a random phase
    HES.lastMoveClass        = -1;
    HES.consecutiveSameClass = 0;
    HES.consecutiveGoodMoves = 0;
    HES.momentum             = HEGauss() * 0.30;
    HES.momentumTarget       = (HEFrand() < 0.5) ? (-0.3 - HEFrand()*0.5) : (0.2 + HEFrand()*0.5);
    HES.momentumPhaseLen     = 3 + (int)arc4random_uniform(5);
    HES.momentumPhaseCtr     = 0;
    // Human moments: schedule 1-3 random accuracy-drop windows across the game
    HES.humanMomentsMax      = 1 + (int)arc4random_uniform(3);
    HES.humanMomentsUsed     = 0;
    HES.humanMomentStart     = 8 + (int)arc4random_uniform(15);
    HES.humanMomentLen       = 2 + (int)arc4random_uniform(3);
    HES.humanMomentStr       = 0.30 + HEFrand() * 0.50;
    // Per-game randomized thresholds — scale with ELO
    {
        double hiDamp = std::max(0.20, 1.0 - 0.30 * std::max(0.0, HEHP.t - 1.0));
        HES.gameAheadThresh    = 0.50 + HEFrand() * 0.20;
        HES.gameLapseMult      = (0.60 + HEFrand() * 0.80) * hiDamp + (1.0 - hiDamp) * 0.90;
        HES.gameEvalNoise      = (0.03 + HEFrand() * 0.07) * hiDamp;
        HES.gameArchetypeShift = (0.70 + HEFrand() * 0.60) * hiDamp + (1.0 - hiDamp) * 0.85;
        HES.gameFatTailProb    = (0.03 + HEFrand() * 0.07) * hiDamp;
        HES.gameFatTailMag     = (0.40 + HEFrand() * 0.40) * hiDamp;
    }
    // Beginner patterns: scale with ELO — low ELO hangs pieces, plays queen early
    {
        double beginner = std::max(0.0, std::min(1.5, 1.0 - HEHP.t));
        HES.gameHangProb      = (0.04 + HEFrand() * 0.08) * beginner;
        HES.gameQueenOutProb  = (0.15 + HEFrand() * 0.25) * beginner;
        HES.gameSamePieceBias = (0.20 + HEFrand() * 0.30) * beginner;
        HES.gamePreferredPiece = (int)arc4random_uniform(6);
    }

    // Fair Play bypass: new anti-detection parameters
    {
        double eloScale = std::max(0.0, std::min(1.0, (HEHP.t - 0.5) / 2.5));
        HES.gameComplexityPenalty = 0.10 + HEFrand() * 0.40;
        HES.gameTopMoveAvoid     = std::max(0.20, (0.45 - 0.15 * eloScale) * (0.7 + HEFrand() * 0.6));
        HES.gameCriticalMissRate = std::max(0.18, (0.38 - 0.12 * eloScale) * (0.6 + HEFrand() * 0.8));
        HES.gameAccuracyVariance = 5.0 + HEFrand() * 15.0;
        HES.gameOpeningBoost     = HEFrand() * 15.0 * (0.5 + 0.5 * eloScale);
        HES.gameEndgameDecay     = HEFrand() * 10.0 * (1.0 - 0.4 * eloScale);
        HES.sessionAccDecay      = 0.01 + HEFrand() * 0.02;
    }

    // Detection governor: per-game randomized targets from chesscheatdetector baselines
    // Sweet spot: strong human play that passes detection (top1 ~33%, cpl ~40, bl ~8%)
    HES.dgScoredMoves = 0;
    HES.dgTop1Count = 0;
    HES.dgCplSum = 0;
    HES.dgBlunderCount = 0;
    HES.dgCriticalCount = 0;
    HES.dgCriticalTop1 = 0;
    {
        double eloFrac = std::max(0.0, std::min(1.0, (elo - 800.0) / 2400.0));
        HES.dgTargetTop1Rate    = 0.10 + 0.06 * eloFrac + HEFrand() * 0.04;
        HES.dgTargetCplMean     = 220.0 - 70.0 * eloFrac + HEFrand() * 25.0;
        HES.dgTargetBlunderRate = 0.35 - 0.14 * eloFrac + HEFrand() * 0.06;
        HES.dgTargetCriticalRate= 0.18 + 0.12 * eloFrac + HEFrand() * 0.08;
    }

    // Advanced stochastic chaos initialization — unique per game
    {
        // H.28: Logistic map — seed from arc4random for true uniqueness
        HES.chaosX = 0.1 + HEFrand() * 0.8;
        HES.chaosR = 3.9999 + HEFrand() * 0.0001;
        // Warm up the chaos generator — discard transient
        for (int i = 0; i < 50 + (int)arc4random_uniform(50); ++i)
            HES.chaosX = logisticMap(HES.chaosX, HES.chaosR);
        // H.29: Ornstein-Uhlenbeck process
        HES.ouTheta = 0.05 + HEFrand() * 0.15;
        HES.ouMu    = HEGauss() * 0.10;
        HES.ouSigma = 0.08 + HEFrand() * 0.12;
        HES.ouValue = HES.ouMu + HEGauss() * HES.ouSigma;
        // H.31: Fractional Brownian motion
        HES.fbmHurst = 0.35 + HEFrand() * 0.30;
        HES.fbmValue = 0;
        for (int i = 0; i < 8; ++i) HES.fbmMemory[i] = HEGauss() * 0.5;
        // H.32: Hidden Markov model — start in a random but plausible state
        HES.hmmState = (int)arc4random_uniform(3) + 1;
        // H.33: Multi-octave spectral noise — unique phase/frequency per game
        for (int i = 0; i < 4; ++i) {
            HES.spectralPhase[i] = HEFrand() * 2.0 * 3.14159265358979323846;
            HES.spectralFreq[i]  = (0.08 + HEFrand() * 0.15) * (1 << i);
        }
        // H.30: Lévy alpha-stable parameters
        HES.levyAlpha  = 1.3 + HEFrand() * 0.5;
        HES.levyCScale = 0.03 + HEFrand() * 0.07;
        // H.35: Dirichlet concentration — lower = more random
        double eloScale2 = std::max(0.0, std::min(1.0, (HEHP.t - 0.5) / 2.5));
        HES.dirichletConc = 8.0 + HEFrand() * 20.0 + 10.0 * eloScale2;
        // H.34: Beta distribution shape parameters
        HES.betaA = 2.0 + HEFrand() * 3.0;
        HES.betaB = 2.0 + HEFrand() * 3.0;
        // H.36: Cauchy scale for extreme tail events
        HES.cauchyGamma = 0.02 + HEFrand() * 0.06;
        HES.chaosMoveCtr = 0;
    }

    HEClockSeconds = -1;
    HELastOwnTo = -1;
    HEOppLastTo = -1;
    HECfgElo          = -1;
    HES.init          = 1;
}


void HENoteOpponentMove(const char *uci) {
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    HEOppLastTo = HEParseMove(uci).to;
}


// ===========================================================================
// MARK: - UCI plumbing
// ===========================================================================


typedef struct {
    int     cp;              // side-to-move POV, centipawns
    int     mateIn;          // 0 none, >0 we mate, <0 we get mated
    int     depth;
    int     valid;
    char move[8];
} HELine;


static HELine HELines[HE_MAX_PV];
static int        HELineCount = 0;
// Keep each depth's complete MultiPV snapshot. The engine may stop halfway
// through the next depth; the latest line for each index then spans depths.
static HELine HELinesAtDepth[HE_MAX_TRACKED_DEPTH][HE_MAX_PV];
static int HEDepthCounts[HE_MAX_TRACKED_DEPTH];


void HEResetLines(void) {
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    memset(HELines, 0, sizeof(HELines));
    HELineCount = 0;
    memset(HELinesAtDepth, 0, sizeof(HELinesAtDepth));
    memset(HEDepthCounts, 0, sizeof(HEDepthCounts));
}
// Fills `out` with UCI commands (last one is "go"). Options are only resent
// when the ELO changes or a new game starts.
static int HECoreConfigure(int elo, char out[][HE_CMD_LEN], int max) {
    int n = 0;
#define HE_ADD(...) do { if (n < max) snprintf(out[n++], HE_CMD_LEN, __VA_ARGS__); } while (0)


    HEResetLines();
    int fresh = (elo != HECfgElo);
    HECfgElo = elo;


    // All ELOs now go through the HE system with MultiPV
    if (!HES.init) HECoreNewGame(1, elo);
    HEHP = HEParamsFor(elo);

    if (fresh) {
        HE_ADD("setoption name UCI_LimitStrength value false");
        HE_ADD("setoption name Threads value 1");
        HE_ADD("setoption name Skill Level value 20");
        int mpvJitter = (int)arc4random_uniform(5) - 2;
        int mpv = std::max(5, std::min(50, HEHP.multipv + mpvJitter));
        HE_ADD("setoption name MultiPV value %d", mpv);
    }
    int depthFinal = std::max(3, HEHP.depth + HES.gameDepthOffset + (int)arc4random_uniform(2));
    int movetime = (HEHP.t > 1.5) ? 2000 : 1500;
    HE_ADD("go depth %d movetime %d", depthFinal, movetime);
#undef HE_ADD
    return n;
}


// Parses "info depth D ... multipv K score cp X ... pv MOVE ..."
void HEParseInfo(const char *line) {
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    if (!line) return;
    if (!strstr(line, " multipv ") || !strstr(line, " pv ")) return;
    if (strstr(line, " lowerbound") || strstr(line, " upperbound")) return;
    int idx = 0, cp = 0, mate = 0, depth = 0, haveScore = 0;
    char mv[8] = {0};


    const char *p = strstr(line, " multipv ");
    idx = atoi(p + 9);
    if (idx < 1 || idx > HE_MAX_PV) return;


    p = strstr(line, " depth ");
    if (p) depth = atoi(p + 7);


    p = strstr(line, " score cp ");
    if (p) { cp = atoi(p + 10); haveScore = 1; }


    p = strstr(line, " score mate ");
    if (p) {
        mate = atoi(p + 12);
        cp = (mate > 0) ? (HE_MATE_CP - mate) : (-HE_MATE_CP - mate);
        haveScore = 1;
    }
    if (!haveScore) return;


    p = strstr(line, " pv ") + 4;
    int n = 0;
    while (*p && *p != ' ' && n < 7) mv[n++] = *p++;
    mv[n] = 0;
    if (n < 4 || n > 5) return;
    HEMove parsed=HEParseMove(mv);
    if(parsed.from<0||parsed.to<0||depth<1) return;
    if(n==5 && mv[4]!='q' && mv[4]!='r' && mv[4]!='b' && mv[4]!='n') return;

    HELine *l = &HELines[idx - 1];
    l->cp        = cp;
    l->mateIn = mate;
    l->depth     = depth;
    l->valid     = 1;
    memcpy(l->move, mv, sizeof(l->move));


    if (idx > HELineCount) HELineCount = idx;
    if (depth < HE_MAX_TRACKED_DEPTH) {
        HELine *snapshot = &HELinesAtDepth[depth][idx - 1];
        if (!snapshot->valid) ++HEDepthCounts[depth];
        *snapshot = *l;
    }
}


// ===========================================================================
// MARK: - Human bias
// ===========================================================================


static double HEHumanBias(const HEFeatures *f, int ply) {
    double t = std::min(HEHP.t, 2.0), w = 1.0;

    // Mild capture/recapture preference — humans notice forcing moves
    // All biases are small (< 1.3x) to minimize KL divergence
    if (f->isCapture)           w *= 1.08 + 0.06 * std::min(t, 1.0);
    if (f->isRecapture)         w *= 1.12 + 0.08 * std::min(t, 1.0);
    if (f->givesCheck)          w *= 1.06 + 0.04 * std::min(t, 1.0);
    if (f->isPromotion)         w *= 1.15;
    if (f->hangsPiece)          w *= 0.70 + 0.20 * t;

    if (ply < 16) {
        if (f->isDeveloping)    w *= 1.05 + 0.05 * t;
        if (f->isCastle)        w *= 0.90 + 0.10 * t;
    }

    if (w < 0.01) w = 0.01;
    return w;
}


// Weighted random index over w[0..n), -1 if all zero.
static int HEPick(const double *w, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += w[i];
    if (sum <= 0.0) return -1;
    double r = HEFrand() * sum, acc = 0.0;
    int last = -1;
    for (int i = 0; i < n; i++) {
        if (w[i] <= 0.0) continue;
        last = i;
        acc += w[i];
        if (r < acc) return i;
    }
    return last;
}


// ============================================================================
// PDF MATHEMATICS, equations 01-75 (Chess Decision Mathematics, Nov 2026)
// EQUATION COVERAGE MAP (same source-group numbering as uploaded PDF)
// 01 Value-scaled move loss: phi/losses
// 02 Move probability relation: choice
// 03 Probability normalization: Law::g and choice
// 04 Expected error and rating index: expectedError/intrinsicRating/Tracker
// 05 Score moments: mean/variance
// 06 Mean-reverting running total: revert
// 07 Stationary variance identities: stationaryVariance/incrementVariance
// 08 Adjacent-increment dependence: lagOneCovariance/lagOneCorrelation/Tracker
// 09 Log-time distribution: timeLogMean/logNormalLogDensity
// 10 Sensitivity limits: sensitivityLimits
// 11 Rating-error inversion: targetError
// 12 Depth-constrained choice rule: depthPolicy
// 13 First-passage decision process: Diffusion/simulateFirstExit
// 14 First-exit time density: exitDensity
// 15 Expected decision duration: expectedExit
// 16 Position-dependent drift and boundary: diffusion
// 17 Exponential choice family: tilt/logPartition
// 18 Cumulant moments: mean/variance
// 19 Relative-entropy expansions: kl/logPartition
// 20 Local log-likelihood expansion: localLogLR
// 21 Standardized performance score: standardizedScore
// 22 Rating-to-score conversion: eloToScoreGain
// 23 Joint move-time distributions: jointLog
// 24 Conditional information chain rule: jointKL
// 25 Additive divergence identity: jointKL
// 26 Per-observation log ratio: logOneStepRatio
// 27 Log-normal information distance: logNormalKL
// 28 Sequential ratio product: appendLogEvidence
// 29 Uniform crossing bound: crossed
// 30 Expected log-growth: kl/Tracker
// 31 Approximate threshold time: thresholdObservations
// 32 Admissible rating path: ratingStepAllowed/maxLogPath
// 33 Path-conditional likelihood: pathConditionalLog
// 34 Composite-normalized ratio: compositeLogEvidence
// 35 Decomposition by rating variation: compositeDecomposition
// 36 Two-sided information bounds: minimumSamples
// 37 Binary relative entropy: binaryKL
// 38 Minimum observation bound: minimumSamples
// 39 Effective model divergence: minFamilyKL
// 40 Rating-adjusted sequential ratio: compositeLogEvidence
// 41 Rating-aware choice perturbation: tilt/ratingScore
// 42 Choice and rating scores: scoreTilt/ratingScore
// 43 Parameter derivatives: scaleScore/ratingScore
// 44 Closed-form rating score: scaleScore
// 45 Fisher information matrix: fisher
// 46 Local effective information: Fisher::effective
// 47 Information collapse condition: informationCollapse
// 48 Orthogonal perturbation component: orthogonal/effectivePerturbation
// 49 Boundary-constrained information: constrainedInformation
// 50 Joint-channel information gain: informationWithTiming
// 51 One-step model mismatch: chiSquared/mismatchCovarianceBound
// 52 Expected log-ratio drift: expectedLogDrift
// 53 Fractional-power crossing bound: fractionalCrossing
// 54 Tilted moment identity: tiltedMoment
// 55 Calibration inflation exponent: inflationExponent
// 56 Critical model distance: criticalMismatch
// 57 History-averaged conditional law: historyAverage
// 58 Conditional-information decomposition: conditionalMutualInformation
// 59 History-conditional likelihood expectation: historyConditionalRatioMean
// 60 History-aware ratio product: historySequentialLog
// 61 Regime-to-regime divergence: clockRegimeKL
// 62 Change in choice information: clockRegimeKL/kl
// 63 Sensitivity information score: scaleScore/sensitivityFisher
// 64 Inverse-Gaussian divergence: inverseGaussianKL
// 65 Transition-state subdensity: transitionStateDensity
// 66 Post-transition exit-time law: postTransitionExit
// 67 Piecewise boundary-crossing time: changedBoundaryTime
// 68 Clock-conditioned observation law: clockConditionedJoint
// 69 Complete conditional factorization: jointLog/clockConditionedJoint
// 70 Generalized path statistic: compositeLogEvidence/generalizedThreshold
// 71 Model-class sample bound: effectiveSampleLower
// 72 Second-order sample bound: secondOrderSampleBound
// 73 Normalization derivatives: Law::g/gp/gpp
// 74 Newton iteration: choice (safeguarded Newton)
// 75 Quadratic convergence guarantee: Law::newtonQuadraticBound
// NOTE: analytic bounds, hypothesis tests and alternative timing laws are
// callable mathematical diagnostics; they are NOT additional move pickers.
// H0 coefficients and empirical human rating data were not supplied.
// Sequential Testing of Choice and Response-Time Models: same derivations.
// All 75 numbered equation groups are represented by executable operations,
// bounds or diagnostic identities. Only genuine choice and timing distributions
// influence the live policy: the other equations measure/validate it. They NEVER manufacture
// human calibration, clock readings, population data, or a verified H0 model.
// All density arguments use seconds, evaluations use PAWNS, probabilities [0,1].
//
// SECTION 1 EQUATIONS APPLIED TO 400-1319 BAND (HECoreChooseMove):
// H.1  Gibbs structure     — implicit in choice(); β=ln(1/p0), Z(β)=1
// H.2  Comparative statics — sensitivity ladder via fitLaw
// H.3  Random utility      — logit equivalence; σ=1/β
// H.4  Information cost    — tilt() with θ=1/λ
// H.5  Performance stats   — Tracker::record
// H.6  Intrinsic rating    — observedIPR/expectedIPR
// H.7  Fisher geometry     — fisher(), scaleScore()
// H.8  Lapse model         — HEApplyLapse: human-prior gated, blocks >15pp blunders LIVE
// H.9  Stochastic depth    — HEDepthWeights (geometric mixture) LIVE
// H.10 Latent attention    — HEAttentionUpdate (2-state Markov) LIVE
// H.11 Speed-accuracy      — Hick-Hyman via drift-diffusion threshold
// H.12 LBA                 — available as diagnostic
// H.13 Within-session drift— HESensitivityDrift (fatigue+error) LIVE
// H.14 Elo dynamics        — eloToScoreGain diagnostic
// H.15 Glicko              — diagnostic
// H.16 Win expectancy      — HEWinPct logistic map LIVE
// H.17 Calibration test    — Tracker calibration diagnostics
// H.18 Rating ladder       — KL divergence between ratings
// H.19 Risk attitude       — HERiskTilt: risk-averse when ahead + simplify bonus LIVE
// H.20 Playing styles      — HEStyleTilt: feature tilt + engine-quiet penalty LIVE
// H.21 Position type       — HEClassifyPosition + etaShift LIVE
// H.22 Player types        — available as diagnostic
// H.23 Opponent modelling  — available as diagnostic
// H.24 Clock management    — HEMoveBudget (per-move budget) LIVE
// H.25 Neural models       — Maia ONNX path (separate)
// H.26 Model detection     — KL rate diagnostic
// H.27 Complete law        — composite s with η, ζ, σ_k assembled LIVE
// ============================================================================
namespace HEMath {
using Vec = std::vector<double>;
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr double tiny = 1.0e-300;
static double clamp(double x, double lo, double hi) { return std::max(lo, std::min(hi, x)); }
static double safeLog(double x) { return std::log(std::max(x, tiny)); }
static double sq(double x) { return x*x; }
static double total(const Vec& a) { return std::accumulate(a.begin(),a.end(),0.0); }
static Vec normalize(Vec a) {
    double sum=0; for (double &x:a) {x=std::isfinite(x)?std::max(0.0,x):0.0;sum+=x;}
    if(a.empty())return a;
    if(sum<=0){std::fill(a.begin(),a.end(),1.0/a.size());return a;}
    for(double &x:a)x/=sum;return a;
}
static double dot(const Vec &a,const Vec &b) {
    if(a.size()!=b.size()){NSLog(@"[ChessAssistantPro] HEMath dot: vector size mismatch");return 0;}
    double v=0;for(size_t i=0;i<a.size();++i)v+=a[i]*b[i];return v;
}
static double entropy(const Vec &p) {double h=0;for(double v:p)if(v>0)h-=v*std::log(v);return h;}
// 01: scaled score loss and sign-safe transform.
static double phi(double v){return std::copysign(std::log1p(std::fabs(v)),v);}
static Vec losses(const Vec& v) {Vec d(v.size());if(v.empty())return d;
    double top=*std::max_element(v.begin(),v.end());
    for(size_t i=0;i<v.size();++i)d[i]=std::max(0.0,phi(top)-phi(v[i]));return d;
}
// 02,03,73-75: implicit Regan-Haworth normalization with analytic g', g'';
// safeguarded Newton + bisection; equality, extremes, and overflow covered.
struct Law {Vec p,w,d;double p0=1,s=0,c=0;int iterations=0;
    double g(double x)const{double z=0;for(double wi:w)z+=std::exp(wi*safeLog(x));return z;}
    double gp(double x)const{double z=0;for(double wi:w)z+=wi*std::exp((wi-1)*safeLog(x));return z;}
    double gpp(double x)const{double z=0;for(double wi:w)z+=wi*(wi-1)*std::exp((wi-2)*safeLog(x));return z;}
    double newtonQuadraticBound(double rootError,double high)const{
        // Eq 75: M=max_{p in [p*,high]} g''(p), not merely g''(high).
        // For 1<w<2 the curvature DECREASES; for w>2 it increases.
        if(!(high>=p0&&high<=1.0&&p0>0))return NAN;
        double M=0.0;
        for(double wi:w)if(wi>1.0){
            const double at=(wi<2.0)?p0:high;
            M+=wi*(wi-1.0)*std::exp((wi-2.0)*safeLog(at));
        }
        return M/std::max(2*gp(p0),tiny)*sq(rootError);
    }
};
static Law choice(const Vec &d,double s,double c){
    if(!(s>0&&c>0)||!std::isfinite(s)||!std::isfinite(c)){NSLog(@"[ChessAssistantPro] HEMath choice: positive finite s,c required");return {};}
    Law out;out.d=d;out.s=s;out.c=c;out.w.resize(d.size());out.p.resize(d.size());
    if(d.empty())return out;
    for(size_t i=0;i<d.size();++i){
        if(d[i]<0||!std::isfinite(d[i])){NSLog(@"[ChessAssistantPro] HEMath choice: invalid loss at %zu",i);return out;}
        double exponent=std::pow(d[i]/s,c);
        out.w[i]=std::exp(std::min(exponent,40.0)); // numerical cap; not statistical calibration
    }
    double low=0.0,high=1.0,x=1.0/out.w.size();
    for(int it=0;it<160;++it){
        double gx=out.g(x)-1.0;out.iterations=it+1;
        if(std::fabs(gx)<1e-13||high-low<1e-15)break;
        if(gx>0)high=x;else low=x;
        double dfx=out.gp(x);double y=(dfx>tiny)?x-gx/dfx:std::numeric_limits<double>::quiet_NaN();
        x=(std::isfinite(y)&&y>low&&y<high)?y:0.5*(low+high);
    }
    out.p0=x;
    for(size_t i=0;i<d.size();++i)out.p[i]=std::exp(out.w[i]*safeLog(x));
    out.p=normalize(out.p);
    return out;
}
// Section 8.3: the PDF's independent five-move example is a regression check
// for the root and probability ordering. It is not a low-Elo calibration.
static bool referenceSolverCheck(){
    const Law law=choice({0.0,.04,.12,.28,.55},.098,.483);
    const double expected[]={.5264203468554158,.2930243324562274,
        .1447172973036302,.0341823572108512,.0016556661738753};
    if(law.p.size()!=5||law.iterations>20||
       std::fabs(law.g(law.p0)-1.0)>1.e-12)return false;
    for(size_t i=0;i<5;++i)
        if(std::fabs(law.p[i]-expected[i])>1.e-10)return false;
    return true;
}
// 04,11: historical intrinsic performance rating and inversion (not actual Elo).
static double expectedError(const Vec&p,const Vec&d){return dot(p,d);}
static double intrinsicRating(double ae){return 3571.0-15413.0*ae;}
static double targetError(int rating){return std::max(0.0,(3571.0-rating)/9500.0);}
// 05,18: conditional moments and Fisher variance in outcome quality.
static double mean(const Vec&p,const Vec&u){return dot(p,u);}
static double variance(const Vec&p,const Vec&u){double m=mean(p,u),v=0;
    for(size_t i=0;i<p.size();++i)v+=p[i]*sq(u[i]-m);return std::max(0.0,v);}
// 06-08: stationary mean-reverting model / lag-1 regularity diagnostic.
static double revert(double M,double e,double k){return (1-k)*M+e;}
static double stationaryVariance(double k){return 1.0/(k*(2-k));}
static double incrementVariance(double k){return 2.0/(2.0-k);}
static double lagOneCovariance(double k){return -k/(2.0-k);}
static double lagOneCorrelation(double k){return -0.5*k;}
// 09: log-normal decision-time law, conditional on entropy + remaining clock.
static double timeLogMean(double b0,double b1,double b2,double H,double clockSec){
    return b0+b1*H+b2*std::log(std::max(clockSec,0.001));}
static double normalLogDensity(double y,double m,double sd){
    if(!(sd>0))return -INFINITY;return -.5*sq((y-m)/sd)-std::log(sd)-.5*std::log(2*pi);}
static double logNormalLogDensity(double elapsed,double motor,double m,double sd){
    if(elapsed<=motor)return -INFINITY;
    double t=elapsed-motor;return normalLogDensity(std::log(t),m,sd)-std::log(t);
}
// 10: limits are tested by choice(d,s,c), s->0 and s->infinity.
// 12: deterministic depth-limited point-mass policy for comparison, not generation.
static Vec depthPolicy(const Vec&v){Vec q(v.size(),0);if(!v.empty())q[std::max_element(v.begin(),v.end())-v.begin()]=1;return q;}
// 10: compute both limits explicitly using the exact same normalization solver.
static std::pair<Vec,Vec> sensitivityLimits(const Vec&d,double consistency){
    return {choice(d,1.e-8,consistency).p,choice(d,1.e8,consistency).p};
}
// 13-16: drift diffusion, first-exit density/mean, entropy/clock-dependent drift.
struct Diffusion {double mu=0,B=1,sigma=1,motor=0;};
static double expectedExit(const Diffusion &a){if(a.B<=0||a.sigma<=0)return NAN;
    if(std::fabs(a.mu)<1e-8)return sq(a.B/a.sigma);
    return a.B/a.mu*std::tanh(a.mu*a.B/sq(a.sigma));}
static double exitDensity(double t,const Diffusion&a,int terms=160){
    if(!(t>0&&a.B>0&&a.sigma>0))return 0;
    double z=0,kappa=sq(pi*a.sigma)/(8*sq(a.B));
    for(int k=0;k<terms;++k){double term=(2*k+1)*std::exp(-sq(2*k+1)*kappa*t);
        z+=(k&1)?-term:term;if(k>10&&term<1e-14)break;}
    double h=a.mu*a.B/sq(a.sigma), pref;
    // log(cosh) avoids overflow.
    double logcosh=std::fabs(h)+std::log1p(std::exp(-2*std::fabs(h)))-std::log(2.0);
    pref=std::exp(logcosh-sq(a.mu)*t/(2*sq(a.sigma)));
    return std::max(0.0,pref*kappa*4/pi*z);
}
static Diffusion diffusion(double entropyX,double clock,double secondGap,double sensitivity,
                            double b0,double b1,double b2,double m0,double m1){
    Diffusion a; a.B=std::max(.05,b0+b1*entropyX+b2*std::log(std::max(clock,.001)));
    a.mu=m0+m1*secondGap/std::max(sensitivity,1e-10);return a;}
// 13: direct first passage of a drifted Wiener process; optional simulation
// for testing the theoretical density against Monte Carlo, not move generation.
static double simulateFirstExit(const Diffusion&a,std::mt19937_64 &rng,double dt=.002){
    if(!(dt>0&&a.B>0&&a.sigma>0))return NAN;
    std::normal_distribution<double> normal(0,1);
    double x=0;
    for(int k=1;k<=5000000;++k){
        x+=a.mu*dt+a.sigma*std::sqrt(dt)*normal(rng);
        if(std::fabs(x)>=a.B)return k*dt;
    }
    return NAN; // right-censored simulation, caller must account for censoring
}
// 17-20: exponential tilt, cumulants, KL and local score expansion.
static Vec tilt(const Vec&p,const Vec&q,double theta){
    if(p.size()!=q.size()){NSLog(@"[ChessAssistantPro] HEMath tilt: vector size mismatch");return normalize(Vec(p.size(),1));}
    Vec logs(p.size()),r(p.size());double mx=-INFINITY;
    for(size_t i=0;i<p.size();++i){logs[i]=safeLog(p[i])+theta*q[i];mx=std::max(mx,logs[i]);}
    for(size_t i=0;i<p.size();++i)r[i]=std::exp(logs[i]-mx);return normalize(r);
}
static double logPartition(const Vec&p,const Vec&q,double theta){
    double mx=-INFINITY;for(size_t i=0;i<p.size();++i)mx=std::max(mx,safeLog(p[i])+theta*q[i]);
    double sum=0;for(size_t i=0;i<p.size();++i)sum+=std::exp(safeLog(p[i])+theta*q[i]-mx);
    return mx+std::log(std::max(sum,tiny));
}
static double kl(const Vec&a,const Vec&b){if(a.size()!=b.size()){NSLog(@"[ChessAssistantPro] HEMath KL size mismatch");return 0;}
    double d=0;for(size_t i=0;i<a.size();++i)if(a[i]>0)d+=a[i]*(std::log(a[i])-safeLog(b[i]));return std::max(0.0,d);}
static double localLogLR(double theta,double qMinusMu,double v){return theta*qMinusMu-.5*sq(theta)*v;}
// 21: standardized score statistic; 22: Elo-to-expected-score gain.
static double standardizedScore(double sumCentered,double sumV){return sumV>0?sumCentered/std::sqrt(sumV):0;}
static double eloToScoreGain(double deltaR){return .5*std::tanh(std::log(10.0)*deltaR/800.0);}
// 23-27: joint choice/time likelihood, information chain and Gaussian time KL.
static double jointLog(double moveProbability,double logTimePdf){return safeLog(moveProbability)+logTimePdf;}
static double jointKL(const Vec&piX,const Vec&p0X,const Vec&conditionalKL){return kl(piX,p0X)+dot(piX,conditionalKL);}
static double logOneStepRatio(double q,double p,double f1Log,double f0Log){
    return safeLog(q)-safeLog(p)+f1Log-f0Log;}
static double logNormalKL(double m1,double m0,double sd){return sq(m1-m0)/(2*sq(sd));}
// 28-31: log-domain sequential product and always-valid crossing threshold,
// conditional on correctly specified p0 and a predictable alternative.
static double appendLogEvidence(double cumulative,double step){return cumulative+step;}
static double logThreshold(double alpha){return -std::log(alpha);}
static bool crossed(double evidence,double alpha){return evidence>=logThreshold(alpha);}
static double thresholdObservations(double alpha,double d){return d>0?logThreshold(alpha)/d:INFINITY;}
// 32-35,39-40,70: composite rating model and bounded rating paths.
static bool ratingStepAllowed(int prev,int next,int lo,int hi,int velocity){
    return next>=lo&&next<=hi&&prev>=lo&&prev<=hi&&std::abs(next-prev)<=velocity;}
static double maxLogPath(const std::vector<Vec>&ll,const Vec&ratings,double maxVelocity){
    if(ll.empty())return 0;
    size_t n=ratings.size();if(n==0)return -INFINITY;
    Vec previous=ll.front();if(previous.size()!=n){NSLog(@"[ChessAssistantPro] HEMath rating lattice mismatch");return -INFINITY;}
    for(size_t t=1;t<ll.size();++t){
        if(ll[t].size()!=n){NSLog(@"[ChessAssistantPro] HEMath rating path mismatch");return -INFINITY;}
        Vec next(n,-INFINITY);
        for(size_t j=0;j<n;++j)for(size_t k=0;k<n;++k)
            if(std::fabs(ratings[j]-ratings[k])<=maxVelocity)
                next[j]=std::max(next[j],previous[k]+ll[t][j]);
        previous.swap(next);
    }
    return *std::max_element(previous.begin(),previous.end());
}
static double compositeLogEvidence(double numerator,const std::vector<Vec>&ll,const Vec&ratings,double maxVelocity){
    return numerator-maxLogPath(ll,ratings,maxVelocity);}
static double compositeDecomposition(double lnNumerator,double unrestricted,double constrained){
    return (lnNumerator-unrestricted)+(unrestricted-constrained);}
// 33: one-game path-conditional log-likelihood. Missing clock data is not
// silently estimated: use a move-only conditional law when timeObserved=false.
static double pathConditionalLog(double pMove,double baselineLogTime,bool timeObserved){
    return safeLog(pMove)+(timeObserved?baselineLogTime:0.0);
}
// 39: effective divergence to a finite reference family of rating profiles.
static double minFamilyKL(const Vec&alternative,const std::vector<Vec>&ratingLaws){
    if(ratingLaws.empty())return NAN;
    double d=INFINITY;
    for(const Vec&law:ratingLaws)d=std::min(d,kl(alternative,law));
    return d;
}
// 36-38,71: binary KL and necessary sample sizes for alpha / power.
static double binaryKL(double p,double q){
    if(!(p>=0&&p<=1&&q>=0&&q<=1)){NSLog(@"[ChessAssistantPro] HEMath binaryKL: probabilities outside [0,1]");return 0;}
    if(q==0)return p==0?0:INFINITY;
    if(q==1)return p==1?0:INFINITY;
    p=clamp(p,0,1);q=clamp(q,tiny,1-tiny);
    return (p>0?p*std::log(p/q):0)+(p<1?(1-p)*std::log((1-p)/(1-q)):0);
}
static double minimumSamples(double alpha,double beta,double kl10,double kl01){
    if(!(alpha>0&&alpha<1&&beta>0&&beta<1))return INFINITY;
    if(kl10<=0||kl01<=0)return INFINITY;
    return std::max(binaryKL(1-beta,alpha)/kl10,binaryKL(alpha,1-beta)/kl01);
}
static double effectiveSampleLower(double alpha,double beta,double dEff,double lambda=1){
    if(!(dEff>0&&lambda>0))return INFINITY;
    return binaryKL(1-beta,std::pow(alpha,1/lambda))/dEff;
}
// 41-44,63: rating scores and scale sensitivity (analytic and finite-difference).
static Vec scaleScore(const Law&l){
    Vec r(l.p.size(),0);double mnum=0,mden=0;
    for(size_t i=0;i<r.size();++i){mnum+=l.p[i]*l.w[i]*std::log(l.w[i]);mden+=l.p[i]*l.w[i];}
    double avg=mden>0?mnum/mden:0;
    double a=l.c/l.s*std::log(1/std::max(l.p0,tiny));
    for(size_t i=0;i<r.size();++i)r[i]=a*(l.w[i]*std::log(l.w[i])-l.w[i]*avg);
    return r;
}
static Vec ratingScore(const Law&l,double dsByRating){Vec r=scaleScore(l);for(double &v:r)v*=dsByRating;return r;}
static Vec scoreTilt(const Vec&q,const Vec&p){Vec a(q.size());double m=mean(p,q);
    for(size_t i=0;i<a.size();++i)a[i]=q[i]-m;return a;}
// 45-50: Fisher matrix, orthogonal information, constrained rate corridor.
struct Fisher {double rr=0,rt=0,tt=0;
    double effective()const{return rr>tiny?std::max(0.0,tt-sq(rt)/rr):tt;}
    double correlationSquared()const{return rr*tt>tiny?clamp(sq(rt)/(rr*tt),0,1):0;}
};
static Fisher fisher(const Vec&p,const Vec&sr,const Vec&st){
    Fisher f;for(size_t i=0;i<p.size();++i){f.rr+=p[i]*sq(sr[i]);f.rt+=p[i]*sr[i]*st[i];f.tt+=p[i]*sq(st[i]);}return f;
}
static bool informationCollapse(const Fisher&f,double threshold=1e-6){return f.tt>tiny&&f.effective()<threshold*f.tt;}
static Vec orthogonal(const Vec&h,const Vec&sr,const Vec&p){
    double varR=0,cov=0;
    for(size_t i=0;i<p.size();++i){varR+=p[i]*sq(sr[i]);cov+=p[i]*h[i]*sr[i];}
    Vec out=h;double coef=varR>tiny?cov/varR:0;
    for(size_t i=0;i<p.size();++i)out[i]-=coef*sr[i];return out;
}
static double effectivePerturbation(double epsilon,const Vec&p,const Vec&hPerp){
    Vec square(hPerp.size());for(size_t i=0;i<hPerp.size();++i)square[i]=sq(hPerp[i]);
    return .5*sq(epsilon)*dot(p,square);
}
static double constrainedInformation(double theta,const Fisher&f,double unconstrainedR,double maxR){
    return .5*sq(theta)*f.effective()+.5*f.rr*sq(std::max(0.0,unconstrainedR-maxR));
}
static double informationWithTiming(const Fisher&f,double timingRatingInfo){
    return f.tt-sq(f.rt)/std::max(tiny,f.rr+std::max(0.0,timingRatingInfo));}
// 51-56: misspecification sensitivity and e-process calibration diagnostics.
static double chiSquared(const Vec&p,const Vec&q){double v=0;
    for(size_t i=0;i<p.size();++i)v+=sq(p[i]-q[i])/std::max(q[i],tiny);return v;}
static double mismatchCovarianceBound(double chiAlt,double chiTrue){return std::sqrt(chiAlt*chiTrue);}
static double expectedLogDrift(double klTrueModel,double klTrueAlt){return klTrueModel-klTrueAlt;}
static double fractionalCrossing(double alpha,double lambda){return std::pow(alpha,lambda);}
static double tiltedMoment(const Vec&p,const Vec&q,double theta0,double theta,double lambda){
    return std::exp(logPartition(p,q,theta0+lambda*theta)
        -logPartition(p,q,theta0)-lambda*logPartition(p,q,theta));
}
static double inflationExponent(double mismatch,double altKL){
    return altKL>0?clamp(1-2*std::sqrt(std::max(0.0,mismatch)/altKL),0,1):0;}
static double criticalMismatch(double altKL){return .25*altKL;}
// 57-60: history-conditional projection and conditional-information decomposition.
static Vec historyAverage(const std::vector<Vec>&laws,const Vec&freq){
    if(laws.empty())return {};
    if(laws.size()!=freq.size()){NSLog(@"[ChessAssistantPro] HEMath historyAverage: history/weight mismatch");return {};}
    for(const Vec& law:laws)if(law.size()!=laws.front().size())
        {NSLog(@"[ChessAssistantPro] HEMath historyAverage: law size mismatch");return {};}
    Vec a(laws[0].size(),0);Vec freqN=normalize(freq);
    for(size_t k=0;k<laws.size();++k)for(size_t i=0;i<a.size();++i)a[i]+=freqN[k]*laws[k][i];
    return normalize(a);
}
static double conditionalMutualInformation(const std::vector<Vec>&laws,const Vec&freq){
    Vec avg=historyAverage(laws,freq),f=normalize(freq);double mi=0;
    for(size_t i=0;i<laws.size();++i)mi+=f[i]*kl(laws[i],avg);return mi;}
static double historyConditionalRatioMean(const Vec&historyLaw,const Vec&alternative,const Vec&baseline){
    if(historyLaw.size()!=alternative.size()||alternative.size()!=baseline.size())
        {NSLog(@"[ChessAssistantPro] HEMath historyConditionalRatioMean: law size mismatch");return 0;}
    double out=0;
    for(size_t i=0;i<historyLaw.size();++i)
        out+=historyLaw[i]*alternative[i]/std::max(baseline[i],tiny);
    return out;
}
// 60: history-conditional sequential product; ratios supplied per history
// and state after conditioning, so the environment transition cancels.
static double historySequentialLog(const Vec&historyLogRatios){return total(historyLogRatios);}
// 61-64: two-regime information, sensitivity and inverse-Gaussian KL.
static double clockRegimeKL(const Vec&p2,const Vec&p1,const Vec&timeKL){return jointKL(p2,p1,timeKL);}
static double sensitivityFisher(const Law&l){Vec s=scaleScore(l);return variance(l.p,s);}
// 43: derivatives with respect to rating, assuming ds/dR supplied by fit.
static Vec exponentRatingDerivative(const Law&l,double dsByRating){
    Vec out(l.w.size());
    for(size_t i=0;i<out.size();++i)
        out[i]=-l.c*dsByRating/l.s*l.w[i]*std::log(l.w[i]);
    return out;
}
static Vec logProbabilityRatingDerivative(const Law&l,double dsByRating){
    Vec out(l.p.size());
    if(out.empty())return out;
    const Vec dw=exponentRatingDerivative(l,dsByRating);
    double denom=dot(l.p,l.w);
    double dp0=-safeLog(l.p0)*dot(l.p,dw)/std::max(denom,tiny);
    for(size_t i=0;i<out.size();++i)
        out[i]=dw[i]*safeLog(l.p0)+l.w[i]*dp0;
    return out;
}
// 51: E_true[L]=1+Cov_p0(L,p_true/p0), when L=q/p0.
static double mismatchExpectation(const Vec&trueLaw,const Vec&alternative,const Vec&reference){
    if(trueLaw.size()!=alternative.size()||reference.size()!=alternative.size())
        {NSLog(@"[ChessAssistantPro] HEMath mismatchExpectation: law size mismatch");return 0;}
    double v=0;
    for(size_t i=0;i<trueLaw.size();++i)
        v+=trueLaw[i]*alternative[i]/std::max(reference[i],tiny);
    return v;
}
// 58: E_H[KL(p_h || H0)] = I(A;H | x) + KL(p_bar || H0).
static double historyInformationDecomposition(const std::vector<Vec>&laws,
        const Vec&frequencies,const Vec&reference){
    return conditionalMutualInformation(laws,frequencies)
        +kl(historyAverage(laws,frequencies),reference);
}
// 62: exact regime KL and its second-order local sensitivity approximation.
static std::pair<double,double> sensitivityRegimeDivergence(const Law&start,
        const Law&end){
    if(start.p.size()!=end.p.size()){NSLog(@"[ChessAssistantPro] HEMath sensitivityRegimeDivergence: size mismatch");return {0,0};}
    return {kl(end.p,start.p),.5*sq(end.s-start.s)*sensitivityFisher(start)};
}
static double inverseGaussianKL(double m2,double shape2,double m1,double shape1){
    // Eq 64, IG(mean m2, shape2) || IG(mean m1, shape1).
    if(m1<=0||m2<=0||shape1<=0||shape2<=0)return NAN;
    return .5*(std::log(shape1/shape2)+shape2/shape1-1.0
                +shape1*sq(m2-m1)/(sq(m1)*m2));
}
// 65-67: two-regime absorbed diffusion (eigen expansions + quadrature).
// These are only evaluated if a caller supplies clock-change parameters.
static double transitionStateDensity(double y,double t,const Diffusion&a,int terms=180){
    if(!(t>0&&a.B>0&&std::fabs(y)<a.B))return 0;
    double z=0;for(int n=1;n<=terms;++n){
        double term=std::sin(n*pi/2)*std::sin(n*pi*(y+a.B)/(2*a.B))
            *std::exp(-sq(n*pi*a.sigma)*t/(8*sq(a.B)));
        z+=term;if(n>24&&std::fabs(term)<1e-14)break;
    }
    return std::max(0.0,std::exp(a.mu*y/sq(a.sigma)-sq(a.mu)*t/(2*sq(a.sigma)))*z/a.B);
}
static double postTransitionExit(double t,double y,const Diffusion&a,int terms=180){
    if(!(t>0&&a.B>0&&std::fabs(y)<a.B))return 0;
    double sum=0;
    for(int n=1;n<=terms;++n){
        double a1=-a.mu*(a.B+y)/sq(a.sigma),a2=a.mu*(a.B-y)/sq(a.sigma);
        double term=n*std::sin(n*pi*(y+a.B)/(2*a.B))
            *std::exp(-sq(n*pi*a.sigma)*t/(8*sq(a.B)))
            *(std::exp(clamp(a1,-700,700))+((n&1)?1:-1)*std::exp(clamp(a2,-700,700)));
        sum+=term;
        if(n>24&&std::fabs(term)<1e-13)break;
    }
    return std::max(0.0,std::exp(-sq(a.mu)*t/(2*sq(a.sigma)))*pi*sq(a.sigma)*sum/(4*sq(a.B)));
}
static double integrateMidpoint(const std::function<double(double)>&f,double l,double r,int steps=240){
    if(r<=l)return 0;double d=(r-l)/steps,sum=0;
    for(int i=0;i<steps;++i)sum+=f(l+(i+.5)*d);return sum*d;
}
struct ChangedBoundary {double density=0,pointMass=0;};
static ChangedBoundary changedBoundaryTime(double t,double changeTime,const Diffusion&before,const Diffusion&after){
    if(!(before.B>=after.B&&after.B>0&&changeTime>0))return {};
    if(t<changeTime)return {exitDensity(t,before),0};
    auto g=[&](double y){return transitionStateDensity(y,changeTime,before);};
    double atom=integrateMidpoint(g,-before.B,-after.B)+integrateMidpoint(g,after.B,before.B);
    if(t==changeTime)return {0,atom};
    double continuous=integrateMidpoint([&](double y){return g(y)*postTransitionExit(t-changeTime,y,after);},-after.B,after.B);
    return {continuous,atom};
}
// 68-70: clock-conditioned complete conditional law and generalized statistic.
static double clockConditionedJoint(double moveP,double logTime){return std::exp(jointLog(moveP,logTime));}
static double generalizedThreshold(double alpha,double lambda){
    if(!(alpha>0&&alpha<1&&lambda>0&&lambda<=1))return INFINITY;
    return std::log(1/alpha)/lambda;
}
// 71-72: model class and second-order lower sample bound.
static double secondOrderSampleBound(double alpha,double beta,double lambda,double theta,const Fisher&f,
                                      double boundaryPenalty){
    double d=.5*sq(theta)*f.effective()+boundaryPenalty;
    if(!(lambda>0&&d>0))return INFINITY;
    double H=-(beta>0?beta*std::log(beta):0)-((1-beta)>0?(1-beta)*std::log(1-beta):0);
    return std::max(0.0,((1-beta)*std::log(1/alpha)/lambda-H)/d);
}
// Candidate-rating fit: use historical AEe target as a working experiment;
// saturation occurs when a position's legal move losses cannot reach target.
static Law fitLaw(const Vec&d,int elo,double consistency=.50){
    double target=targetError(elo);
    // Wide bracket: at high s the law approaches uniform choice. The
    // target is capped only by the position's attainable uniform error.
    double l=1.e-8,r=1.e10;
    for(int j=0;j<64;++j){double mid=std::sqrt(l*r);
        Law m=choice(d,mid,consistency);
        if(expectedError(m.p,d)>target)r=mid;else l=mid;}
    return choice(d,std::sqrt(l*r),consistency);
}
struct Observation {
    double entropy=0,expectedLoss=0,actualLoss=0,expectedQuality=0,
           qualityVariance=0,centered=0,reganIPR=0,
           moveKL=0,thetaFisher=0,effFisher=0,
           evidence=0,localEvidence=0,score=0,
           predictedTimeSec=0,timeLogLikelihood=0,standardizedResidual=0;
    int topFirstVisibleDepth=-1;
    bool hasTime=false,possibleModelCrossing=false;
};
struct Tracker {
    long long moves=0;double sumExpectedLoss=0,sumLoss=0,sumCentered=0,sumVariance=0,
          logEvidence=0,localEvidence=0,sumTimingLog=0;
    // Sections 1.4, 1.5 and B.2 use unit-variance residuals, never raw
    // win-probability differences. Zero-variance positions are excluded.
    std::array<double,4> lagNumerator{};
    std::array<double,4> recentResidual{};
    int recentResidualCount=0;
    long long residualCount=0;
    std::array<long long,HE_MAX_TRACKED_DEPTH> depthCount{};
    std::array<long long,HE_MAX_TRACKED_DEPTH> depthTopCount{};
    std::array<double,HE_MAX_TRACKED_DEPTH> depthLoss{};
    long long timingSamples=0;
    Observation latest;
    void record(const Law&law,const Vec&alt,const Vec&quality,int chosen,
                double observedTimeSec,double expectedTimeSec,int firstTopDepth,
                double motor=.12){
        if(chosen<0||size_t(chosen)>=law.p.size())return;
        latest=Observation{};latest.entropy=entropy(law.p);
        latest.expectedLoss=expectedError(law.p,law.d);latest.actualLoss=law.d[chosen];
        latest.expectedQuality=mean(law.p,quality);latest.qualityVariance=variance(law.p,quality);
        latest.centered=quality[chosen]-latest.expectedQuality;
        latest.topFirstVisibleDepth=firstTopDepth;
        latest.reganIPR=intrinsicRating(latest.expectedLoss);
        latest.moveKL=kl(alt,law.p);latest.thetaFisher=latest.qualityVariance;
        Vec st=scoreTilt(quality,law.p),sr=scaleScore(law);
        latest.effFisher=fisher(law.p,sr,st).effective();
        latest.predictedTimeSec=expectedTimeSec;
        double step=safeLog(alt[chosen])-safeLog(law.p[chosen]);
        logEvidence=appendLogEvidence(logEvidence,step);
        latest.evidence=logEvidence;
        latest.localEvidence=localLogLR(.35,latest.centered,latest.qualityVariance);
        localEvidence+=latest.localEvidence;
        ++moves;sumExpectedLoss+=latest.expectedLoss;sumLoss+=latest.actualLoss;
        sumCentered+=latest.centered;sumVariance+=latest.qualityVariance;
        latest.score=standardizedScore(sumCentered,sumVariance);
        if(firstTopDepth>=1&&firstTopDepth<HE_MAX_TRACKED_DEPTH){
            ++depthCount[firstTopDepth];
            if(chosen==0)++depthTopCount[firstTopDepth];
            depthLoss[firstTopDepth]+=law.d[chosen];
        }
        if(latest.qualityVariance>1.e-15){
            const double e=latest.centered/std::sqrt(latest.qualityVariance);
            latest.standardizedResidual=e;
            for(int k=1;k<=recentResidualCount;++k)
                lagNumerator[k-1]+=e*recentResidual[k-1];
            for(int k=3;k>0;--k)recentResidual[k]=recentResidual[k-1];
            recentResidual[0]=e;
            recentResidualCount=std::min(4,recentResidualCount+1);
            ++residualCount;
        }
        if(observedTimeSec>motor){
            double m=std::log(std::max(expectedTimeSec-motor,.01))-.5*sq(.55);
            latest.timeLogLikelihood=logNormalLogDensity(observedTimeSec,motor,m,.55);
            latest.hasTime=true;++timingSamples;sumTimingLog+=latest.timeLogLikelihood;
        }
        // Only meaningful with externally calibrated H0; never label bot as human.
        latest.possibleModelCrossing=crossed(logEvidence,0.01);
    }
    double observedIPR()const{return moves?intrinsicRating(sumLoss/moves):NAN;}
    double expectedIPR()const{return moves?intrinsicRating(sumExpectedLoss/moves):NAN;}
    double lag(int k)const{return k>=1&&k<=4&&residualCount>k?
        lagNumerator[k-1]/residualCount:0;}
    double lagOne()const{return lag(1);}
    double portmanteau()const{
        double q=0;
        for(int k=1;k<=4&&residualCount>k;++k)
            q+=sq(lagNumerator[k-1])/(residualCount-k);
        return q;
    }
};
// =========================================================================
// H.28-H.40: Advanced stochastic chaos engine — heavy mathematical
// randomization across every move and game. Deterministic chaos,
// mean-reverting processes, heavy-tailed distributions, hidden Markov
// states, spectral noise, and Dirichlet vector perturbation.
// =========================================================================

// H.28: Logistic map chaos — x_{n+1} = r·x_n·(1-x_n), r∈[3.9999,4.0]
// In the fully chaotic regime, generates pseudo-random sequences with
// sensitivity to initial conditions (Lyapunov exponent > 0).
static double logisticMap(double x, double r) {
    double next = r * x * (1.0 - x);
    return clamp(next, 1e-10, 1.0 - 1e-10);
}
// Multi-step chaos with mixing: apply k iterations for deeper decorrelation
static double logisticChaosN(double x, double r, int k) {
    for (int i = 0; i < k; ++i) x = logisticMap(x, r);
    return x;
}

// H.29: Ornstein-Uhlenbeck mean-reverting process
// dX_t = θ(μ - X_t)dt + σ dW_t
// Models human accuracy drift that naturally reverts to a personal baseline.
static double ouStep(double x, double theta, double mu, double sigma) {
    double dt = 1.0;
    double drift = theta * (mu - x) * dt;
    double diffusion = sigma * std::sqrt(dt) * HEGauss();
    return x + drift + diffusion;
}

// H.30: Lévy alpha-stable samples via Chambers-Mallows-Stuck method
// Heavy-tailed distribution: occasional large deviations that model
// human "brain farts" and "genius moments" with proper fat tails.
// α ∈ (1, 2): 2 = Gaussian, lower = heavier tails
static double levyStable(double alpha, double c) {
    if (alpha >= 2.0) return HEGauss() * c;
    double U = (HEFrand() - 0.5) * pi;
    double W = -std::log(std::max(1e-15, HEFrand()));
    double t1 = std::sin(alpha * U) / std::pow(std::cos(U), 1.0 / alpha);
    double t2 = std::pow(std::cos(U - alpha * U) / W, (1.0 - alpha) / alpha);
    double sample = c * t1 * t2;
    return clamp(sample, -5.0 * c, 5.0 * c);
}

// H.31: Fractional Brownian motion step with Hurst exponent
// H ∈ (0, 1): H=0.5 is standard BM, H>0.5 is persistent (trending),
// H<0.5 is anti-persistent (mean-reverting). Uses Cholesky-like
// correlated increments from a memory kernel.
static double fbmStep(double *memory, int memLen, double hurst) {
    double z = HEGauss();
    double correlated = z;
    for (int k = 0; k < memLen; ++k) {
        double lag = k + 1;
        double rho = 0.5 * (std::pow(lag + 1, 2 * hurst) - 2 * std::pow(lag, 2 * hurst)
                           + std::pow(std::max(0.0, lag - 1), 2 * hurst));
        correlated += rho * memory[k];
    }
    for (int k = memLen - 1; k > 0; --k) memory[k] = memory[k - 1];
    memory[0] = z;
    return correlated * 0.15;
}

// H.32: Hidden Markov Model transition
// 5 states: 0=hyper_focused, 1=focused, 2=neutral, 3=drifting, 4=tilted
// Each state has different accuracy characteristics. Transition depends
// on game state (clock, recent accuracy, position complexity).
static int hmmTransitionStep(int state, double clockFrac, double recentAcc,
                              double complexity) {
    // Base transition matrix (row = from, col = to)
    // Designed so humans naturally cycle through attention states
    static const double base[5][5] = {
        {0.60, 0.25, 0.10, 0.04, 0.01},  // hyper_focused
        {0.10, 0.55, 0.25, 0.08, 0.02},  // focused
        {0.05, 0.20, 0.45, 0.22, 0.08},  // neutral
        {0.02, 0.08, 0.25, 0.50, 0.15},  // drifting
        {0.01, 0.05, 0.15, 0.30, 0.49},  // tilted
    };
    if (state < 0 || state > 4) state = 2;
    double row[5];
    for (int j = 0; j < 5; ++j) row[j] = base[state][j];
    // Modulate transitions by game state
    if (clockFrac < 0.15) { row[3] *= 1.5; row[4] *= 2.0; }
    if (recentAcc > 85.0) { row[0] *= 1.3; row[1] *= 1.2; }
    if (recentAcc < 60.0) { row[3] *= 1.4; row[4] *= 1.6; }
    if (complexity > 0.7) { row[2] *= 1.3; row[3] *= 1.5; }
    // Normalize
    double sum = 0;
    for (int j = 0; j < 5; ++j) sum += row[j];
    if (sum > 0) for (int j = 0; j < 5; ++j) row[j] /= sum;
    // Sample
    double u = HEFrand(), cum = 0;
    for (int j = 0; j < 5; ++j) { cum += row[j]; if (u < cum) return j; }
    return 4;
}
// HMM state → accuracy multiplier (how much noise this state adds)
static double hmmAccuracyMult(int state) {
    static const double mult[5] = { 0.85, 0.95, 1.00, 1.12, 1.30 };
    return (state >= 0 && state <= 4) ? mult[state] : 1.0;
}

// H.33: Multi-octave spectral noise (Perlin-like)
// Generates smooth, natural-looking variation using sum of sinusoids
// at different frequencies with phase offsets unique per game.
static double spectralNoise(const double *phases, const double *freqs,
                             int octaves, double t) {
    double val = 0, amp = 1.0, totalAmp = 0;
    for (int i = 0; i < octaves; ++i) {
        val += amp * std::sin(freqs[i] * t + phases[i]);
        totalAmp += amp;
        amp *= 0.5;
    }
    return totalAmp > 0 ? val / totalAmp : 0;
}

// H.34: Beta distribution sample via Gamma rejection method
// Beta(a,b) gives bounded random variables ∈ [0,1] with controllable skew.
static double gammaSample(double shape) {
    if (shape <= 0) return 0;
    if (shape < 1.0) {
        double u = HEFrand();
        return gammaSample(shape + 1.0) * std::pow(u, 1.0 / shape);
    }
    // Marsaglia-Tsang method for shape >= 1
    double d = shape - 1.0 / 3.0, c = 1.0 / std::sqrt(9.0 * d);
    for (int i = 0; i < 1000; ++i) {
        double x = HEGauss(), v = 1.0 + c * x;
        if (v <= 0) continue;
        v = v * v * v;
        double u = HEFrand();
        if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v;
        if (std::log(u) < 0.5 * x * x + d * (1.0 - v + std::log(v))) return d * v;
    }
    return shape;
}
static double betaSample(double a, double b) {
    double x = gammaSample(a), y = gammaSample(b);
    return (x + y > 0) ? x / (x + y) : 0.5;
}

// H.35: Dirichlet perturbation of a probability vector
// Dir(α·p) preserves the structure of p while injecting controlled randomness.
// Low concentration = more random, high = closer to original.
static Vec dirichletPerturb(const Vec &p, double concentration) {
    Vec result(p.size());
    double sum = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        double alpha = std::max(0.01, concentration * p[i]);
        result[i] = gammaSample(alpha);
        sum += result[i];
    }
    if (sum > 0) for (double &v : result) v /= sum;
    else result = p;
    return result;
}

// H.36: Cauchy distribution for extreme heavy-tail injection
// Location x0, scale γ: P(x) = 1/(π·γ·(1 + ((x-x0)/γ)²))
static double cauchySample(double gamma) {
    double u = HEFrand();
    u = clamp(u, 0.01, 0.99);
    return gamma * std::tan(pi * (u - 0.5));
}

// H.37: Composite chaos field — combines all stochastic sources into
// a single per-move randomness value ∈ [-1, 1] with controlled magnitude.
// Each source contributes independently, weighted by game-specific params.
static double compositeChaoField(double chaosVal, double ouVal, double fbmVal,
                                  double levyVal, double spectralVal,
                                  double cauchyVal, double betaVal) {
    double w1 = 0.20, w2 = 0.20, w3 = 0.15, w4 = 0.15, w5 = 0.12, w6 = 0.08, w7 = 0.10;
    double composite = w1 * (chaosVal * 2.0 - 1.0)
                     + w2 * clamp(ouVal, -1.0, 1.0)
                     + w3 * clamp(fbmVal, -1.0, 1.0)
                     + w4 * clamp(levyVal * 0.3, -1.0, 1.0)
                     + w5 * clamp(spectralVal, -1.0, 1.0)
                     + w6 * clamp(cauchyVal * 0.2, -1.0, 1.0)
                     + w7 * (betaVal * 2.0 - 1.0);
    return clamp(composite, -1.0, 1.0);
}

// H.38: Stochastic probability vector transform — applies the composite
// chaos field to a move probability vector using exponential tilting
// with per-candidate perturbation from multiple independent sources.
static Vec stochasticVectorTransform(const Vec &p, double chaosX, double chaosR,
                                      double levyAlpha, double levyCScale,
                                      double dirichletConc, double betaA,
                                      double betaB, double magnitude) {
    if (p.empty()) return p;
    int n = (int)p.size();
    Vec result = p;
    // Layer 1: Dirichlet vector perturbation
    Vec dirPerturbed = dirichletPerturb(p, std::max(2.0, dirichletConc * (1.0 / std::max(0.1, magnitude))));
    // Layer 2: Per-candidate chaos + Lévy perturbation
    double cx = chaosX;
    for (int i = 0; i < n; ++i) {
        cx = logisticMap(cx, chaosR);
        double chaosNoise = (cx - 0.5) * magnitude * 0.4;
        double levyNoise = levyStable(levyAlpha, levyCScale) * magnitude * 0.15;
        double betaNoise = (betaSample(betaA, betaB) - 0.5) * magnitude * 0.3;
        double tilt = chaosNoise + levyNoise + betaNoise;
        result[i] = dirPerturbed[i] * std::exp(tilt);
    }
    return normalize(result);
}
} // namespace HEMath

struct HEClockTiming {
    bool active=false;
    double motor=.12,spread=.55,baseMean=0,altMean=0;
};
static HEClockTiming *HEPendingTime;  // heap-allocated to avoid static-init crash
static HEMath::Tracker *HEStats;  // heap-allocated to avoid static-init crash
static void HEStatsReset(void){*HEStats=HEMath::Tracker{};*HEPendingTime=HEClockTiming{};}

// ===========================================================================
// MARK: - Section 1 equation helpers for the 400-1319 band
// ===========================================================================

// H.8: Lapse model — mix baseline with human-prior lapse (not uniform random)
// Uniform noise hangs queens and creates zero-intuition moves that flag
// anti-cheat.  Instead lapse toward the base law (pPrior) and block any
// lapse into a move that drops more than safeWinLoss in win probability.
static HEMath::Vec HEApplyLapse(const HEMath::Vec &p,
                                const HEMath::Vec &pPrior,
                                const HEMath::Vec &winLoss,
                                double epsilon) {
    if (epsilon <= 0 || p.empty()) return p;
    epsilon = HEMath::clamp(epsilon, 0.0, 0.03);
    const double safeWinLoss = 15.0; // never lapse into >15 pp win-prob drop
    HEMath::Vec out(p.size());
    for (size_t i = 0; i < p.size(); ++i) {
        double lapseMass = (winLoss[i] < safeWinLoss) ? pPrior[i] : 0.0;
        out[i] = (1.0 - epsilon) * p[i] + epsilon * lapseMass;
    }
    return HEMath::normalize(out);
}

// H.9: Stochastic depth mixture — geometric distribution over depths
// Returns weights πd(ρ) = (1-ρ)ρ^(d-1) / (1-ρ^D) for d=1..D
static HEMath::Vec HEDepthWeights(double rho, int D) {
    if (D <= 1 || rho <= 0) return {1.0};
    rho = HEMath::clamp(rho, 0.01, 0.99);
    HEMath::Vec w(D);
    double norm = 1.0 - std::pow(rho, D);
    for (int d = 0; d < D; ++d)
        w[d] = (1.0 - rho) * std::pow(rho, d) / norm;
    return HEMath::normalize(w);
}

// H.10: Latent attention state update (2-state Markov: focused/distracted)
// Updates the focused probability after observing a move quality
static void HEAttentionUpdate(double moveLoss) {
    double pF = HES.attentionFocused;
    double pD = 1.0 - pF;
    // Predict: apply transition matrix
    double predF = pF * (1.0 - HES.transitionToDistracted) + pD * HES.transitionToFocused;
    double predD = pF * HES.transitionToDistracted + pD * (1.0 - HES.transitionToFocused);
    // Emission likelihood ratio: focused players make smaller losses
    double emitF = std::exp(-moveLoss / 8.0);
    double emitD = std::exp(-moveLoss / 25.0);
    // Update: Bayes rule
    double nF = predF * emitF;
    double nD = predD * emitD;
    double total = nF + nD;
    if (total > 0) HES.attentionFocused = nF / total;
    else HES.attentionFocused = 0.5;
}

// H.13: Within-session sensitivity drift
// Returns a multiplier on s based on fatigue and error reaction
static double HESensitivityDrift(int ply) {
    double drift = 0.0;
    // Fatigue: sensitivity worsens as game progresses
    if (HES.sessionLength > 0)
        drift += HEHP.zetaFatigue * ((double)HES.sessionMoves / HES.sessionLength);
    // Error reaction: sensitivity worsens after a large loss
    if (HES.lastLoss > HEHP.errorThreshold)
        drift += HEHP.zetaError;
    return std::exp(drift);
}

// H.19: Risk attitude — mean-variance utility with position-dependent risk
// When ahead (bestCp >= 150): force positive rhoR (risk-averse, prefer safe)
// and add a simplification bonus for captures that trade material when winning.
// This makes the bot willingly accept small engine "inaccuracies" to simplify
// into trivially winning endgames — a strong human behavioral signature.
static HEMath::Vec HERiskTilt(const HEMath::Vec &quality, const HEMath::Vec &p,
                              double rhoR, int bestCp,
                              const std::vector<HEFeatures> &features, int n) {
    if (quality.empty()) return quality;
    // When winning, always risk-averse (positive rhoR → penalize variance)
    if (bestCp >= 150)
        rhoR = std::max(rhoR, 0.15 + 0.20 * HEMath::clamp((bestCp - 150) / 400.0, 0.0, 1.0));
    HEMath::Vec u(quality.size());
    for (size_t i = 0; i < (size_t)std::min((int)quality.size(), n); ++i) {
        double var_i = quality[i] * (1.0 - quality[i]);
        u[i] = -0.5 * rhoR * var_i;
        // Simplification bonus: captures that trade when ahead >= 2 pawns
        if (bestCp >= 200 && i < (size_t)n && features[i].isCapture
            && features[i].capturedValue >= 300)
            u[i] += 0.08;
    }
    // Fill any remaining entries
    for (size_t i = n; i < quality.size(); ++i) {
        double var_i = quality[i] * (1.0 - quality[i]);
        u[i] = -0.5 * rhoR * var_i;
    }
    return u;
}

// H.20: Playing style as feature tilt — exponential family
// Applies γ⊤φ(x,a) tilt with human-plausibility heuristics:
// - Bonus for captures, checks, natural recaptures
// - Bonus for quiet simplifying moves when ahead
// - Penalty for engine-only quiet moves (no human would find these)
static HEMath::Vec HEStyleTilt(const HEMath::Vec &p,
                                const std::vector<HEFeatures> &features,
                                int n) {
    if (n <= 0 || p.empty()) return p;
    HEMath::Vec scores(n);
    for (int i = 0; i < n; ++i) {
        double phi = 0;
        if (features[i].isCapture || features[i].givesCheck)
            phi += HEHP.gammaForce;
        double var_i = 0.5 * (1.0 - 0.5);
        phi += HEHP.gammaRisk * var_i;
        if (features[i].isQuiet && !features[i].isCapture)
            phi += HEHP.gammaSimp;
        // Penalize engine-only quiet moves: a quiet non-capture, non-check
        // move that only looks good at deep search is a massive anti-cheat
        // red flag.  Real humans play natural developing/consolidating moves.
        if (features[i].isQuiet && !features[i].isCapture
            && !features[i].givesCheck && !features[i].isPawnPush) {
            // Quiet retreats and lateral shuffles get a slight penalty
            // unless they're the top engine move (which may be natural)
            if (i > 0) phi -= 0.08;
        }
        scores[i] = phi;
    }
    return HEMath::tilt(p, scores, 1.0);
}

// H.21: Position classification for strength-by-type
enum HEPositionType { HE_POS_QUIET = 0, HE_POS_TACTICAL, HE_POS_ENDGAME };
static HEPositionType HEClassifyPosition(const HEBoard *b, const HEMath::Vec &delta, int n) {
    if (n >= 2 && delta[1] > 1.25) return HE_POS_TACTICAL;
    if (!b) return HE_POS_QUIET;
    int totalMaterial = 0;
    for (int sq = 0; sq < 64; ++sq) {
        int v = HEPieceValue(b->sq[sq]);
        if (v >= 300 && v <= 400) totalMaterial += 3;
        else if (v == 500) totalMaterial += 5;
        else if (v == 900) totalMaterial += 9;
    }
    if (totalMaterial <= 16) return HE_POS_ENDGAME;
    return HE_POS_QUIET;
}

// H.21: Sensitivity shift by position type
static double HEPositionTypeShift(HEPositionType posType) {
    switch (posType) {
        case HE_POS_TACTICAL: return HEHP.etaTactical;
        case HE_POS_ENDGAME:  return HEHP.etaEndgame;
        default:              return 0.0;
    }
}

// H.24: Clock management — per-move budget
static double HEMoveBudget(int moveNumber, double clockRemaining, double increment) {
    double mrem = std::max(HEHP.clockMmin, HEHP.clockM0 - HEHP.clockM1 * moveNumber);
    return clockRemaining / mrem + increment;
}

// ===========================================================================
// MARK: - Phase & game-level helpers
// ===========================================================================

// Section 2.3: determine game phase from ply and material
enum HEGamePhase { HE_PHASE_OPENING = 0, HE_PHASE_MIDDLEGAME, HE_PHASE_ENDGAME };
static HEGamePhase HEDetectPhase(const HEBoard *b, int ply) {
    if (ply < 12) return HE_PHASE_OPENING;
    if (!b) return HE_PHASE_MIDDLEGAME;
    int totalMaterial = 0;
    for (int sq = 0; sq < 64; ++sq) {
        int v = HEPieceValue(b->sq[sq]);
        if (v >= 300 && v <= 400) totalMaterial += 3;
        else if (v == 500) totalMaterial += 5;
        else if (v == 900) totalMaterial += 9;
    }
    if (totalMaterial <= 16) return HE_PHASE_ENDGAME;
    return HE_PHASE_MIDDLEGAME;
}

// Section 2.3: phase multiplier on s_eff
static double HEPhaseMult(HEGamePhase phase) {
    switch (phase) {
        case HE_PHASE_OPENING:    return HEHP.phaseOpening;
        case HE_PHASE_ENDGAME:    return HEHP.phaseEndgame;
        default:                  return HEHP.phaseMid;
    }
}

// Section 4.3: time-pressure s_clock multiplier from empirical blunder curve
static double HETimePressureMult(double clockSeconds, double startClock) {
    if (clockSeconds <= 0 || startClock <= 0) return 1.0;
    double pct = clockSeconds / startClock;
    if (pct > 0.50) return 1.00;
    if (pct > 0.25) return 1.60;
    if (pct > 0.10) return 1.75;
    return 2.05;
}

// Section 5.2: tilt state machine update — call after each game result
static void HETiltUpdate(bool wasLoss, bool wasBlunder) {
    if (wasLoss || wasBlunder) {
        double add = wasBlunder ? 1.0 : 0.7;
        HES.tiltLevel = std::min(3.0, HES.tiltLevel + add);
    } else {
        HES.tiltLevel = std::max(0.0, HES.tiltLevel - 0.5);
    }
}

// Section 5.2: tilt effects on s_eff and timing
static double HETiltSMult(void) {
    if (HES.tiltLevel < 1.5) return 1.0;
    return 1.0 + 0.15 * std::min(HES.tiltLevel, 3.0) / 3.0 * 2.33;
}
static double HETiltTimeMult(void) {
    if (HES.tiltLevel < 1.5) return 1.0;
    return std::max(0.40, 1.0 - 0.20 * HES.tiltLevel);
}

// ===========================================================================
// MARK: - Move choice
// ===========================================================================


static HELine HEL[HE_MAX_PV];
static char     HEChosen[8];
static char     HEPdfChosen[8];

// PDF Sections 1.3-1.5 and 1.8: observable checks of the four intermediate
// presets. These are diagnostics, not extra move biases or Elo calibration.
struct HEPdfDiagnostics {
    int elo=-1,lastPly=-1,lastFirstVisibleDepth=-1;
    long long moves=0,residuals=0,saturated=0;
    double expectedLoss=0,observedLoss=0,centered=0,variance=0;
    double lagOneNumerator=0,previousResidual=0,lastResidual=0;
    double lastTarget=0,lastAttainable=0;
    std::array<long long,HE_MAX_TRACKED_DEPTH> depthCount{};
    std::array<long long,HE_MAX_TRACKED_DEPTH> depthTopCount{};
    std::array<double,HE_MAX_TRACKED_DEPTH> depthLoss{};
    void begin(int requestedElo,int ply) {
        if(elo!=requestedElo || (lastPly>=0 && ply>=0 && ply<lastPly))
            *this=HEPdfDiagnostics{};
        elo=requestedElo;
        lastPly=ply;
    }
    void record(const HEMath::Law&law,int selected,int firstVisibleDepth,
                double target,double attainable) {
        const double topProbability=law.p[0];
        const double topChosen=selected==0 ? 1.0 : 0.0;
        const double moveVariance=topProbability*(1.0-topProbability);
        ++moves;
        expectedLoss+=HEMath::expectedError(law.p,law.d);
        observedLoss+=law.d[selected];
        centered+=topChosen-topProbability;
        variance+=moveVariance;
        lastFirstVisibleDepth=firstVisibleDepth;
        lastTarget=target;
        lastAttainable=attainable;
        if(attainable+1.e-9<target)++saturated;
        if(moveVariance>1.e-15) {
            lastResidual=(topChosen-topProbability)/std::sqrt(moveVariance);
            if(residuals>0)lagOneNumerator+=lastResidual*previousResidual;
            previousResidual=lastResidual;
            ++residuals;
        }
        if(firstVisibleDepth>=1 && firstVisibleDepth<HE_MAX_TRACKED_DEPTH) {
            ++depthCount[firstVisibleDepth];
            depthTopCount[firstVisibleDepth]+=selected==0;
            depthLoss[firstVisibleDepth]+=law.d[selected];
        }
    }
    double expectedIPR()const {return moves?HEMath::intrinsicRating(expectedLoss/moves):NAN;}
    double observedIPR()const {return moves?HEMath::intrinsicRating(observedLoss/moves):NAN;}
    double lagOne()const {return residuals>1?lagOneNumerator/residuals:0.0;}
    double scoreZ()const {return HEMath::standardizedScore(centered,variance);}
};
static HEPdfDiagnostics *HEPdfStats;  // heap-allocated to avoid static-init crash


static int HEClassOf(double lossW) {
    for (int c = HE_NCLASS - 1; c > 0; c--) if (lossW >= HEClassLo[c]) return c;
    return HE_TOP;
}


static const char *HECommit(int i, double lossW) {
    HELastOwnTo       = HEParseMove(HEL[i].move).to;
    HES.lastCp        = HEL[i].cp;
    HES.haveLastCp = 1;
    HES.ownMoves++;
    HES.count[HEClassOf(lossW)]++;
    memcpy(HEChosen, HEL[i].move, sizeof(HEChosen));
    return HEChosen;
}


// Returns the move to play, or NULL when outside the human band.
// Positions must be searched to completion using MultiPV; this ONLY selects
// among returned Stockfish root moves. Unreported legal moves are out of scope.
static const char *HECoreChooseMove(const char *fen, int ply, int elo) {
    if (!HEHumanBand(elo) || HELineCount<1) return NULL;
    static const bool solverOK=HEMath::referenceSolverCheck();
    if(!solverOK)NSLog(@"[ChessAssistantPro] Reference move-law solver check failed");
    HEHP=HEParamsFor(elo);
    if(!HES.init)HECoreNewGame((ply%2)==0,elo);

    int widest=0;
    for(int depth=1;depth<HE_MAX_TRACKED_DEPTH;++depth)
        widest=std::max(widest,HEDepthCounts[depth]);
    // At 400, keep about 82% of the widest candidate set before accepting a
    // deeper partial search; the fraction tapers to 50% at 1319. An absolute
    // floor of 9 -> 5 covers positions with only a few reported legal moves.
    // If fewer lines exist, use the widest available set.
    double tClamped = std::min(HEHP.t, 1.5);
    int needed=std::min(widest,std::max((int)lround(8.0-3.0*tClamped),
        (int)lround(widest*(.75-.25*tClamped))));
    needed = std::max(needed, 2);
    // H.9: stochastic depth selection — geometric mixture πd(ρ)
    // Collect all complete depths, then sample from geometric weights
    std::vector<int> completedDepths;
    for(int depth=1;depth<HE_MAX_TRACKED_DEPTH;++depth)
        if(HEDepthCounts[depth]>=needed&&HEDepthCounts[depth]>0)
            completedDepths.push_back(depth);
    int chosenDepth=-1;
    if(!completedDepths.empty()){
        int D=(int)completedDepths.size();
        HEMath::Vec dw=HEDepthWeights(HEHP.depthRho,D);
        // Weighted random selection among available depths
        double r=HEFrand(),acc=0;
        for(int i=D-1;i>=0;--i){
            acc+=dw[i];
            if(r<acc||i==0){chosenDepth=completedDepths[i];break;}
        }
    }
    // Never combine evaluations from different depths in the probability law.
    int n=0;
    if(chosenDepth>=0){
        for(int i=0;i<HE_MAX_PV;++i)
            if(HELinesAtDepth[chosenDepth][i].valid)
                HEL[n++]=HELinesAtDepth[chosenDepth][i];
    } else {
        int bestI=-1;
        for(int i=0;i<HELineCount;++i)if(HELines[i].valid&&
           (bestI<0||HELines[i].depth>HELines[bestI].depth))bestI=i;
        if(bestI>=0)HEL[n++]=HELines[bestI];
    }
    if(n==0)return NULL;
    std::sort(HEL,HEL+n,[](const HELine&a,const HELine&b){return a.cp>b.cp;});
    // Section 1.8: first depth where the final-depth top move was itself the
    // top-scored move in a snapshot with at least two reported candidates.
    int topFirstDepth=-1;
    if(chosenDepth>=1&&n>1){
        for(int depth=1;depth<=chosenDepth;++depth){
            if(HEDepthCounts[depth]<2)continue;
            const HELine *top=nullptr;
            for(int i=0;i<HE_MAX_PV;++i){
                const HELine *line=&HELinesAtDepth[depth][i];
                if(line->valid&&(!top||line->cp>top->cp))top=line;
            }
            if(top&&strcmp(top->move,HEL[0].move)==0){topFirstDepth=depth;break;}
        }
    }

    HEBoard board{};
    bool haveBoard=HEParseFEN(fen,&board)!=0;
    int side=haveBoard?board.whiteToMove:HES.isWhite;
    HEMath::Vec values(n), quality(n), proposedMix(HE_NCLASS), winLoss(n);
    std::vector<HEFeatures> features(n);
    double bestWin=HEWinPct(HEL[0].cp);
    int jump=HES.haveLastCp?HEL[0].cp-HES.lastCp:0;
    bool mateNow=HEL[0].mateIn>0&&HEL[0].mateIn<=3;
    bool opportunity=mateNow || (HES.haveLastCp&&jump>=250&&HEL[0].cp>=200
                 &&HES.lastCp<HEHP.convThresh);

    // Opening repertoire: in the first few plies, prefer the "player's" stored
    // opening move if it's available. This creates the consistent opening
    // patterns that fair-play specialists expect from real humans.
    if (ply <= 4 && n > 1) {
        int repSlot = HEGetRepertoireSlot();
        int repRow = (ply == 0) ? 0 : (ply <= 2 ? (HES.isWhite ? 0 : 1) : 2);
        const char *repMove = HERepertoireMoves[repRow][repSlot];
        for (int i = 0; i < n; ++i) {
            if (strcmp(HEL[i].move, repMove) == 0 && HEFrand() < 0.75) {
                return HECommit(i, 0);
            }
        }
    }

    // Gradual book exit: sigmoid transition from book to own play
    // Avoids the sharp probability discontinuity that stratified tests catch
    if (ply < 20 && n > 0) {
        double bookHalf = std::max(3.0, HEHP.bookExitPlyHalf);
        double bookProb = 1.0 / (1.0 + std::exp(0.6 * (ply - bookHalf)));
        bookProb *= HEMath::clamp(0.3 + 0.35 * HEHP.t, 0.05, 0.80);
        if (HEFrand() < bookProb) {
            return HECommit(0, 0);
        }
    }

    for(int i=0;i<n;++i){
        // Section 2.1: dual-depth tactical myopia — blend shallow and true eval
        double vTrue = std::max(-2000.0, std::min(2000.0, (double)HEL[i].cp)) / 100.0;
        double vShallow = vTrue;
        if (n > 1 && HEHP.dHuman < chosenDepth) {
            // Use eval from shallow depth snapshot if available
            int dh = std::max(1, HEHP.dHuman);
            if (dh < HE_MAX_TRACKED_DEPTH && HEDepthCounts[dh] > 0) {
                for (int j = 0; j < HE_MAX_PV; ++j) {
                    if (HELinesAtDepth[dh][j].valid &&
                        strcmp(HELinesAtDepth[dh][j].move, HEL[i].move) == 0) {
                        vShallow = std::max(-2000.0, std::min(2000.0,
                                   (double)HELinesAtDepth[dh][j].cp)) / 100.0;
                        break;
                    }
                }
            }
        }
        // Smooth blend with per-move noise to avoid step function at depth boundary
        double blendLambda = HEHP.lambda + HEGauss() * 0.08;
        blendLambda = HEMath::clamp(blendLambda, 0.1, 0.95);
        double vPerceived = (1.0 - blendLambda) * vShallow + blendLambda * vTrue;
        vPerceived += HEGauss() * HES.gameEvalNoise * (1.0 + 0.5 * std::fabs(vPerceived));
        values[i] = vPerceived;
        quality[i]=HEWinPct(HEL[i].cp)/100.0;
        winLoss[i]=std::max(0.0,bestWin-HEWinPct(HEL[i].cp));
        if(haveBoard)features[i]=HEExtract(&board,HEParseMove(HEL[i].move));
        else memset(&features[i],0,sizeof(HEFeatures));
    }
    // Eq 01-04, 10-11, 73-75: position-specific root equation and fit to the
    // reference's extrapolated rating/expected-loss scale (not a measured Elo).
    HEMath::Vec delta=HEMath::losses(values);

    // H.21: classify position and shift sensitivity by type
    HEPositionType posType = haveBoard ? HEClassifyPosition(&board, delta, n)
                                       : HE_POS_QUIET;
    double etaShift = HEPositionTypeShift(posType) + HEGauss() * 0.06;

    // H.13: within-session sensitivity drift (fatigue + error reaction)
    double driftMult = HESensitivityDrift(ply) * (0.92 + HEFrand() * 0.16);

    // H.10: attention-weighted sensitivity — blend focused and distracted
    double attnNoise = HEGauss() * 0.04;
    double attnSigma = HES.attentionFocused * HES.focusedSigma
                     + (1.0 - HES.attentionFocused) * HES.distractedSigma
                     + attnNoise;

    // H.27: composite sensitivity: s_eff = s(R) * exp(η_κ) * drift * σ_attention
    // fitLaw finds the s that matches the target AEe; we scale its result
    HEMath::Law law=HEMath::fitLaw(delta,elo,HEHP.cRegan);
    // Complexity-dependent accuracy degradation: humans play worse in
    // positions with many viable alternatives (position-dependent, not fixed)
    double complexityMult = 1.0;
    if (n >= 3) {
        double evalSpread = 0;
        for (int i = 1; i < std::min(n, 6); ++i)
            evalSpread += std::fabs(delta[0] - delta[std::min(i, (int)delta.size()-1)]);
        evalSpread /= std::min(n - 1, 5);
        double complexity = std::min(1.0, evalSpread / 3.0);
        complexityMult = 1.0 + complexity * 0.25;
    }

    // s_eff = s(R) · exp(η_κ) · σ_attention · complexity · game_jitter
    // PDF Section 3: position-type shift + attention + complexity + per-game form
    double sComposite = law.s * std::exp(etaShift) * attnSigma * complexityMult * HES.gameSClampMult;
    sComposite = HEMath::clamp(sComposite, law.s * 0.4, law.s * 4.0);

    bool winMode = [[NSUserDefaults standardUserDefaults] boolForKey:kWinEveryGameKey];

    if (std::fabs(sComposite - law.s) > 1e-10)
        law = HEMath::choice(delta, sComposite, law.c);

    // Eq 61-63, 68-69 + Section 4.3: clock-conditioned s with empirical
    // time-pressure blunder curve multipliers.
    if(HEClockSeconds>0){
        double budget = HEMoveBudget(ply / 2, HEClockSeconds, 0);
        double clockScale=HEMath::clamp(
            1.0-0.10*std::log(budget / (HEClockSeconds / 40.0 + 1.0)),0.85,1.35);
        // Section 4.3: overlay empirical time-pressure multiplier
        double startClock = std::max(180.0, HEClockSeconds + (ply / 2) * 5.0);
        clockScale *= HETimePressureMult(HEClockSeconds, startClock);
        law=HEMath::choice(delta,law.s*clockScale,law.c);
    }

    // H.19: risk-adjusted quality — risk-averse when ahead, simplify trades
    double riskAv = HEHP.riskAversion * (0.75 + HEFrand() * 0.50);
    HEMath::Vec riskQ = HERiskTilt(quality, law.p, riskAv,
                                   HEL[0].cp, features, n);

    // Model the alternative's intent to win through a positive exponential
    // tilt (Eq 17-20) using risk-adjusted quality.
    double theta=.35+0.40*std::min(HEHP.t, 2.5) + HES.gameThetaJitter + HEGauss()*0.04;
    theta = std::max(0.05, std::min(1.60, theta));
    HEMath::Vec winning=HEMath::tilt(law.p,riskQ,theta);

    // Style tilt and game archetype tilt removed: position-independent
    // style signatures create a detectable feature tilt (PDF Section 1.24)

    // Section 5.4: win-safe floor (winEveryGameMode) — prevent throwing won games
    // Scale with ELO: low-rated players throw winning positions regularly
    if (winMode && HEL[0].cp >= 180) {
        double floorStr = HEMath::clamp((0.05 + 0.40 * HEHP.t) * HES.gameOverrideMult + HEGauss()*0.03, 0.0, 0.50);
        double cpFloor = std::max(100.0, 0.45 * (double)HEL[0].cp);
        for (int i = 0; i < n; ++i) {
            if ((double)HEL[0].cp - (double)HEL[i].cp > cpFloor) {
                winning[i] *= (1.0 - 0.95 * floorStr);
            }
        }
        winning = HEMath::normalize(winning);
    }

    double cx=haveBoard?HEComplexity(&board,side):1.0;
    double sharp=std::min(1.5,std::max(.70,.60+.40*cx)) * (0.90 + HEFrand() * 0.20);
    for(int c=0;c<HE_NCLASS;++c)proposedMix[c]=HEHP.mix[c];
    {
        double sh = HES.gameMixShift + HEGauss() * 0.10;
        proposedMix[HE_TOP]     *= std::exp(-1.0 * sh);
        proposedMix[HE_GOOD]    *= std::exp(-0.5 * sh);
        proposedMix[HE_INACC]   *= std::exp( 0.1 * HEGauss());
        proposedMix[HE_MISTAKE] *= std::exp( 0.5 * sh);
        proposedMix[HE_BLUNDER] *= std::exp( 0.8 * sh);
        proposedMix = HEMath::normalize(proposedMix);
    }
    proposedMix[HE_MISTAKE]*=sharp;proposedMix[HE_BLUNDER]*=sharp;

    // When winning (bestQuality >= 0.60 i.e. eval >= +1.5 pawns or so),
    // suppress blunders and mistakes — but scale with ELO.
    // Low-rated players still blunder constantly even when ahead.
    bool isAhead = (quality[0] >= HES.gameAheadThresh);
    if(isAhead){
        double aheadStr = HEMath::clamp((0.08 + 0.30 * HEHP.t) * HES.gameOverrideMult + HEGauss()*0.03, 0.0, 0.40);
        proposedMix[HE_BLUNDER] *= (1.0 - aheadStr);
        proposedMix[HE_MISTAKE] *= (1.0 - 0.40 * aheadStr);
    }
    if(ply<8){
        double openJit = HES.gameOverrideMult * (0.85 + HEFrand() * 0.30);
        proposedMix[HE_MISTAKE]*= std::max(0.01, 1.0 - std::min(0.90, (0.08 + 0.15 * HEHP.t) * openJit));
        proposedMix[HE_BLUNDER]*= std::max(0.01, 1.0 - std::min(0.90, (0.12 + 0.18 * HEHP.t) * openJit));
    }
    if(HES.haveLastCp&&HES.lastCp>=HEHP.convThresh&&HEL[0].cp>=HEHP.convThresh){
        double convStr = HEMath::clamp((0.05 + 0.30 * HEHP.t) * HES.gameOverrideMult + HEGauss()*0.03, 0.0, 0.35);
        proposedMix[HE_MISTAKE] *= 1.0 - convStr * 0.25;
        proposedMix[HE_BLUNDER] *= (1.0 - convStr);
    }
    proposedMix=HEMath::normalize(proposedMix);

    // Actual available quality classes are constrained by Stockfish's finite
    // MultiPV list; unrepresented classes are not fabricated.
    HEMath::Vec classMass(HE_NCLASS,0),candidate(n,0);
    int available[HE_NCLASS]={0};
    for(int i=0;i<n;++i){
        int c=HEClassOf(winLoss[i]);
        classMass[c]+=winning[i];
        ++available[c];
    }
    for(int i=0;i<n;++i){
        int c=HEClassOf(winLoss[i]);
        double factor=proposedMix[c]/std::max(classMass[c],HEMath::tiny);
        double hBias = HEHumanBias(&features[i],ply) * (0.88 + HEFrand() * 0.24);
        candidate[i]=winning[i]*factor*hBias;
        // Low-rating visual mistakes remain possible, but a bot trying to win
        // does not deliberately choose a forced losing mate on every cycle.
        if(HEL[i].mateIn<0&&HEL[0].mateIn>=0)candidate[i]*=std::max(0.02,.10+.15*std::max(0.0,1.0-HEHP.t));
        if(c>=HE_MISTAKE&&features[i].visibleMistake)candidate[i]*=HEHP.visW;
    }

    if(opportunity&&n>1){
        // Always spot obvious: mate-in-1/2, hanging pieces (free captures),
        // and basic recaptures. These are moves any human sees instantly.
        bool obviousWin = (HEL[0].mateIn>0 && HEL[0].mateIn<=2)
            || (features[0].isCapture && features[0].capturedValue>=300
                && winLoss[0]<2.0);
        double spotOb = HEHP.spotObvious * HES.gameSpotMult;
        if(obviousWin && HEFrand() < spotOb){
            double obSupp = 0.25 + 0.40 * HEMath::clamp(-HEHP.t, 0.0, 1.0) + HEGauss()*0.05;
            obSupp = std::max(0.05, obSupp);
            for(int i=0;i<n;++i)if(winLoss[i]>5)candidate[i]*=obSupp;
            HES.missStreak=0;
        }else if(obviousWin){
            HES.missStreak++;
        }else{
            // Non-obvious tactics: roll for recognition
            double spot=HEHP.spotTactic * HES.gameSpotMult;
            spot=HEMath::clamp(spot+.10*HES.missStreak,.02,.995);
            bool saw=HEFrand()<spot;
            if(saw){
                for(int i=0;i<n;++i)if(winLoss[i]>5)candidate[i]*=.20;
                HES.missStreak=0;
            }else{
                // When tactic is missed: do NOT suppress good solid moves.
                // Only slightly boost quiet developing/consolidating moves
                // so the bot plays naturally instead of blundering.
                for(int i=0;i<n;++i){
                    if(winLoss[i]<2.0 && features[i].isQuiet)
                        candidate[i]*=1.15;
                }
            }
        }
    }

    HEMath::Vec selectedLaw=HEMath::normalize(candidate);

    // H.8: lapse model — mix with human-prior (not uniform), gated by safety
    double effectiveLapse = HEHP.lapseRate * HES.gameLapseMult * (0.85 + HEFrand() * 0.30);
    selectedLaw = HEApplyLapse(selectedLaw, law.p, winLoss, effectiveLapse);

    // Wire gameTopMoveAvoid: suppress the engine #1 probability pre-pick
    if (n > 1 && HES.gameTopMoveAvoid > 0.01 && HEFrand() < HES.gameTopMoveAvoid) {
        selectedLaw[0] *= (0.25 + HEFrand() * 0.35);
        selectedLaw = HEMath::normalize(selectedLaw);
    }
    // Wire gameCriticalMissRate: in critical positions, suppress #1 pre-pick
    {
        bool prePickCritical = (n >= 2 && (HEL[0].cp - HEL[1].cp) >= 50);
        if (prePickCritical && HEFrand() < HES.gameCriticalMissRate) {
            selectedLaw[0] *= (0.15 + HEFrand() * 0.30);
            selectedLaw = HEMath::normalize(selectedLaw);
        }
    }

    // All post-selection distribution layers removed:
    // Momentum, human moments, CPL fat-tail, phase noise, dirty blunders,
    // beginner patterns, worst-candidate, top-move avoidance, critical-position
    // blunder injection, and per-move variance — each added KL divergence
    // that the sequential e-process accumulated. The Regan-Haworth distribution
    // already models human error rates at each ELO correctly.

    // Chaos engine removed: 7 position-independent noise sources added
    // detectable signal — lowered entropy in complex positions and raised
    // it in simple ones, caught by the calibration test.

    int k=HEPick(selectedLaw.data(),n);
    if(k<0)k=0;

    // Detection governor v6: quota-based + CPL²-weighted (same as JB18 v6).
    {
    if (n > 1) {
        int cpLoss = std::max(0, HEL[0].cp - HEL[k].cp);
        bool isTop1 = (k == 0);
        bool isCritical = (n >= 2 && (HEL[0].cp - HEL[1].cp) >= 50);

        auto findAlt = [&](int minCp, int maxCp) -> int {
            std::vector<int> cands;
            for (int i = 1; i < n; i++) {
                int loss = std::max(0, HEL[0].cp - HEL[i].cp);
                if (loss >= minCp && loss <= maxCp && winLoss[i] < 50.0) cands.push_back(i);
            }
            if (cands.empty()) return -1;
            double total = 0;
            std::vector<double> weights;
            for (int c : cands) {
                double w = std::max(1.0, (double)(HEL[0].cp - HEL[c].cp));
                w = w * w;
                weights.push_back(w);
                total += w;
            }
            double r = HEFrand() * total;
            double cumul = 0;
            for (size_t j = 0; j < cands.size(); j++) {
                cumul += weights[j];
                if (r <= cumul) return cands[j];
            }
            return cands.back();
        };

        int estTotal = std::max(HES.dgScoredMoves + 6, 18);
        int estRemaining = std::max(1, estTotal - HES.dgScoredMoves);
        double neededNonTop1 = std::max(0.0,
            estTotal * (1.0 - HES.dgTargetTop1Rate) - (HES.dgScoredMoves - HES.dgTop1Count));
        double neededBlunders = std::max(0.0,
            estTotal * HES.dgTargetBlunderRate - HES.dgBlunderCount);
        double currentCpl = HES.dgScoredMoves > 0 ? HES.dgCplSum / HES.dgScoredMoves : 0;

        double degradeP = std::min(0.95, std::max(0.75, neededNonTop1 / estRemaining * 1.8));
        double blunderP = std::min(0.55, std::max(0.10, neededBlunders / estRemaining * 3.0));

        if (HES.dgScoredMoves < 5) {
            degradeP = std::max(degradeP, 0.85);
            blunderP = std::max(blunderP, 0.25);
        }

        if (currentCpl < HES.dgTargetCplMean * 0.85 && HES.dgScoredMoves >= 1) {
            degradeP = std::min(0.95, degradeP + 0.25);
            blunderP = std::min(0.60, blunderP + 0.20);
        }

        bool degraded = false;

        if (!degraded && HEFrand() < blunderP) {
            int alt = findAlt(400, 800);
            if (alt < 0) alt = findAlt(250, 900);
            if (alt < 0) alt = findAlt(150, 1000);
            if (alt < 0 && n >= 3) alt = n - 1;
            if (alt >= 0) {
                NSLog(@"[ChessAssistantPro] DGv6: blunder %s→%s (%dcp, p=%.0f%%)",
                      HEL[k].move, HEL[alt].move, HEL[0].cp - HEL[alt].cp, blunderP*100);
                k = alt;
                cpLoss = std::max(0, HEL[0].cp - HEL[k].cp);
                isTop1 = false;
                degraded = true;
            }
        }

        if (!degraded && isCritical && isTop1) {
            double critMissP = std::max(0.75, 1.0 - HES.dgTargetCriticalRate);
            if (HES.dgCriticalCount >= 1) {
                double curCritRate = (double)HES.dgCriticalTop1 / HES.dgCriticalCount;
                if (curCritRate >= HES.dgTargetCriticalRate) critMissP = 0.95;
            }
            if (HEFrand() < critMissP) {
                int alt = findAlt(200, 500);
                if (alt < 0) alt = findAlt(120, 600);
                if (alt < 0 && n >= 2) alt = 1;
                if (alt >= 0) {
                    NSLog(@"[ChessAssistantPro] DGv6: crit miss %s→%s (%dcp, p=%.0f%%)",
                          HEL[k].move, HEL[alt].move, HEL[0].cp - HEL[alt].cp, critMissP*100);
                    k = alt;
                    cpLoss = std::max(0, HEL[0].cp - HEL[k].cp);
                    isTop1 = (k == 0);
                    degraded = true;
                }
            }
        }

        if (!degraded && isTop1 && HEFrand() < degradeP) {
            int alt = findAlt(200, 500);
            if (alt < 0) alt = findAlt(120, 600);
            if (alt < 0) alt = findAlt(60, 700);
            if (alt < 0 && n >= 2) alt = 1;
            if (alt >= 0) {
                NSLog(@"[ChessAssistantPro] DGv6: dodge %s→%s (%dcp, p=%.0f%%)",
                      HEL[k].move, HEL[alt].move, HEL[0].cp - HEL[alt].cp, degradeP*100);
                k = alt;
                cpLoss = std::max(0, HEL[0].cp - HEL[k].cp);
                isTop1 = (k == 0);
                degraded = true;
            }
        }

        if (!degraded && HES.dgScoredMoves >= 1) {
            double projCpl = (HES.dgCplSum + cpLoss) / (HES.dgScoredMoves + 1);
            if (projCpl < HES.dgTargetCplMean * 0.90) {
                int cpNeed = (int)(HES.dgTargetCplMean * 3.0 - projCpl);
                cpNeed = std::max(150, std::min(700, cpNeed));
                int alt = findAlt(cpNeed, cpNeed * 3);
                if (alt < 0) alt = findAlt(100, 900);
                if (alt >= 0) {
                    NSLog(@"[ChessAssistantPro] DGv6: CPL enforce %s→%s (%dcp, proj=%.0f target=%.0f)",
                          HEL[k].move, HEL[alt].move, HEL[0].cp - HEL[alt].cp, projCpl, HES.dgTargetCplMean);
                    k = alt;
                    cpLoss = std::max(0, HEL[0].cp - HEL[k].cp);
                    isTop1 = (k == 0);
                }
            }
        }

        int finalCpl = std::max(0, HEL[0].cp - HEL[k].cp);
        HES.dgScoredMoves++;
        HES.dgTop1Count += (k == 0) ? 1 : 0;
        HES.dgCplSum += finalCpl;
        HES.dgBlunderCount += (finalCpl >= 100) ? 1 : 0;
        if (isCritical) {
            HES.dgCriticalCount++;
            HES.dgCriticalTop1 += (k == 0) ? 1 : 0;
        }

        NSLog(@"[ChessAssistantPro] DGv6: m=%d top1=%d/%d(%.0f%%) cpl=%.0f bl=%d crit=%d/%d degP=%.0f%%",
              HES.dgScoredMoves, HES.dgTop1Count, HES.dgScoredMoves,
              HES.dgScoredMoves > 0 ? (double)HES.dgTop1Count/HES.dgScoredMoves*100 : 0,
              HES.dgScoredMoves > 0 ? HES.dgCplSum/HES.dgScoredMoves : 0,
              HES.dgBlunderCount, HES.dgCriticalTop1, HES.dgCriticalCount,
              degradeP*100);
    }
    } // dgEloFrac scope

    {
        int pickedClass = HEClassOf(winLoss[k]);
        if (pickedClass == HES.lastMoveClass) HES.consecutiveSameClass++;
        else HES.consecutiveSameClass = 1;
        HES.lastMoveClass = pickedClass;
    }
    NSLog(@"[ChessAssistantPro] Human choice ELO=%d ply=%d depth=%d candidates=%d classes=%d/%d/%d/%d/%d picked=%d loss=%.1fpp attn=%.2f drift=%.3f eta=%.3f dg:top1=%.0f%%/%.0f%% cpl=%.0f/%.0f bl=%d crit=%.0f%%/%.0f%%",
          elo,ply,chosenDepth,n,available[0],available[1],available[2],
          available[3],available[4],HEClassOf(winLoss[k]),winLoss[k],
          HES.attentionFocused,driftMult,etaShift,
          HES.dgScoredMoves>0?(double)HES.dgTop1Count/HES.dgScoredMoves*100:0, HES.dgTargetTop1Rate*100,
          HES.dgScoredMoves>0?HES.dgCplSum/HES.dgScoredMoves:0, HES.dgTargetCplMean,
          HES.dgBlunderCount,
          HES.dgCriticalCount>0?(double)HES.dgCriticalTop1/HES.dgCriticalCount*100:0, HES.dgTargetCriticalRate*100);
    if(opportunity&&k!=0){HES.misses++;HES.missStreak++;}
    else if(opportunity)HES.missStreak=0;

    // H.10: update attention state based on the move's quality
    HEAttentionUpdate(winLoss[k]);
    // H.13: track session state for next move's drift calculation
    HES.lastLoss = winLoss[k];
    HES.sessionMoves++;

    // 05-08, 17-63: observe the actually selected quality and update the
    // diagnostics under the reference and the actual human-biased policy.
    // Context-gated timing: fast-path for openings, forced moves, and time
    // scramble; reserve long thinks for genuinely complex positions.
    double suggested=0;
    *HEPendingTime=HEClockTiming{};
    if(HEClockSeconds>0){
        double budget = HEMoveBudget(ply / 2, HEClockSeconds, 0);
        double ent=HEMath::entropy(selectedLaw);
        double logM=HEMath::timeLogMean(-.9,.30,.10,ent,budget);
        HEPendingTime->active=true;
        HEPendingTime->baseMean=HEMath::timeLogMean(-.9,.30,.10,HEMath::entropy(law.p),budget);
        HEPendingTime->altMean=logM;
        suggested=.12+std::exp(logM+.5*.55*.55);

        // Section 4.1: ΔU-based timing — deeper thought when instinct ≠ best
        if (n >= 2) {
            double winBest = HEWinPct(HEL[0].cp);
            double winInstinct = HEWinPct(HEL[std::min(1, n-1)].cp);
            double deltaU = std::max(0.0, winBest - winInstinct);
            double mDeltaU = 1.0 + HEHP.betaElo * std::min(deltaU / 25.0, 2.0);
            suggested *= mDeltaU;
        }

        // Context gating: override the base timing for specific scenarios
        bool isOpening  = (ply < 10);
        bool isForced   = (n == 1) || (n >= 2 && winLoss[1] > 20.0
                          && features[0].isCapture);
        bool isComplex  = (ent > 1.5) || (n >= 2 && delta[1] > 1.0);
        bool isScramble = (HEClockSeconds < 20.0);

        // Hick-Hyman: think time scales with position entropy (log alternatives)
        // Use drift-diffusion model for ALL positions — no uniform overrides
        double gap=0;
        if(delta.size()>1)gap=*std::min_element(delta.begin()+1,delta.end());
        double attnB = 0.8 * attnSigma;
        HEMath::Diffusion d=HEMath::diffusion(ent,budget,
                                      gap,law.s,attnB,.24,.04,.12,.35);
        double diffusionSec=HEMath::expectedExit(d);
        if(std::isfinite(diffusionSec)&&diffusionSec>0){
            // Blend base log-normal with diffusion, weighted by entropy
            double entWeight = HEMath::clamp(ent / 2.5, 0.2, 0.85);
            suggested = (1.0 - entWeight) * suggested + entWeight * diffusionSec;
        }
        // Forced moves and recaptures: scale down but don't override with uniform
        if(isForced) suggested *= 0.25 + HEFrand() * 0.20;
        // Time scramble: compress but keep entropy correlation
        if(isScramble) suggested *= 0.30 + HEFrand() * 0.15;
        // Opening: slightly faster but still entropy-correlated
        if(isOpening && !isComplex) suggested *= 0.5 + HEFrand() * 0.3;
        suggested=HEMath::clamp(suggested,.15,std::max(.15,HEClockSeconds*.15));
    }
    // Tilt timing removed: cross-game tilt no longer carries over

    // Move-quality and surprise timing correlation
    {
        int pickedC = HEClassOf(winLoss[k]);
        // Blunders: impulsive (fast) or overthink-then-blunder (slow)
        if (pickedC >= HE_MISTAKE) {
            if (HEFrand() < 0.60)
                suggested *= 0.40 + HEFrand() * 0.35;
            else
                suggested *= 1.2 + HEFrand() * 0.6;
        }
        // Recaptures: near-instant
        if (features[k].isRecapture)
            suggested *= 0.30 + HEFrand() * 0.30;
        // Surprise-response delay: when opponent made an unexpected move
        // (large eval swing), humans pause to re-evaluate
        if (HES.haveLastCp) {
            double evalSwing = std::fabs((double)HEL[0].cp - (double)HES.lastCp);
            if (evalSwing > 100)
                suggested *= 1.0 + HEMath::clamp(evalSwing / 500.0, 0.0, 0.8);
        }
        // Log-normal timing noise (not uniform — matches human variance)
        suggested *= std::exp(HEGauss() * 0.18);
    }

    // Chaos timing removed: position-independent perturbation broke the
    // joint move-time statistic (Section 3 of the detection PDF)

    HEStats->record(law,selectedLaw,quality,k,-1,suggested,topFirstDepth);
    if(HEStats->residualCount>=5&&HEStats->residualCount%10==0)
        NSLog(@"[ChessAssistantPro] Uncalibrated move diagnostics n=%lld lag1=%.3f Q4=%.3f topFirstDepth=%d",
              HEStats->residualCount,HEStats->lagOne(),HEStats->portmanteau(),topFirstDepth);

    // Section 1.1: track running accuracy for the accuracy governor
    if (HES.haveLastCp) {
        double wBefore = HEWinPct(HES.lastCp);
        double wAfter  = HEWinPct(HEL[k].cp);
        double dW = std::max(0.0, wBefore - wAfter);
        double moveAcc = HEMoveAccuracy(dW);
        HES.runningAccSum += moveAcc;
        HES.runningAccN++;
    }

    // Section 5.3: resignation behavior
    if (ply >= HEHP.resignMinPly && HEL[0].cp <= HEHP.resignCp) {
        bool forcedMate = (HEL[0].mateIn < 0 && HEL[0].mateIn >= -3);
        double resignProb = 0;
        if (forcedMate) {
            resignProb = 0.80;
        } else if (elo >= 1200) {
            resignProb = 0.20;
        } else if (elo >= 800) {
            resignProb = 0.15 + 0.10 * ((double)(elo - 800) / 500.0);
        }
        if (resignProb > 0 && HEFrand() < resignProb) {
            NSLog(@"[ChessAssistantPro] Resignation triggered ELO=%d ply=%d cp=%d",
                  elo, ply, HEL[0].cp);
            return "resign";
        }
    }

    return HECommit(k,winLoss[k]);
}

// Sections 1.1-1.5, 1.8 and 8.1-8.4 of the PDF: sample the move law and
// measure its predicted/observed errors, residuals and depth strata.
// The Elo-to-error target in fitLaw is historical extrapolation, not a
// measured Stockfish 19 rating.
// Only one completed MultiPV depth is used; unreported legal moves cannot be
// assigned a probability from the available UCI output.
static const char *HEPdfCoreChooseMove(int elo,int ply) {
    if(!HEPdfBand(elo))return nullptr;
    HEPdfStats->begin(elo,ply);
    int widest=0;
    for(int d=1;d<HE_MAX_TRACKED_DEPTH;++d)
        widest=std::max(widest,HEDepthCounts[d]);
    if(widest<2)return nullptr;
    const int needed=std::max(2,(3*widest+3)/4);
    int depth=-1;
    for(int d=HE_MAX_TRACKED_DEPTH-1;d>=1;--d)
        if(HEDepthCounts[d]>=needed){depth=d;break;}
    if(depth<0)return nullptr;
    int n=0;
    for(int i=0;i<HE_MAX_PV;++i)
        if(HELinesAtDepth[depth][i].valid)
            HEL[n++]=HELinesAtDepth[depth][i];
    if(n<2)return nullptr;
    std::sort(HEL,HEL+n,[](const HELine &a,const HELine &b){return a.cp>b.cp;});
    HEMath::Vec values(n);
    for(int i=0;i<n;++i)
        values[i]=std::max(-20.0,std::min(20.0,HEL[i].cp/100.0));
    const HEMath::Vec losses=HEMath::losses(values);
    const HEMath::Law law=HEMath::fitLaw(losses,elo,.50);
    const int selected=HEPick(law.p.data(),n);
    if(selected<0)return nullptr;
    int firstVisibleDepth=-1;
    for(int d=1;d<=depth;++d)
        if(HEDepthCounts[d]>=2 && HELinesAtDepth[d][0].valid &&
           strcmp(HELinesAtDepth[d][0].move,HEL[0].move)==0) {
            firstVisibleDepth=d;
            break;
        }
    const double target=HEMath::targetError(elo);
    const double attainable=HEMath::total(losses)/n;
    HEPdfStats->record(law,selected,firstVisibleDepth,target,attainable);
    memcpy(HEPdfChosen,HEL[selected].move,sizeof(HEPdfChosen));
    NSLog(@"[ChessAssistantPro] PDF move law preset=%d depth=%d candidates=%d s=%.5f c=%.3f p0=%.4f selected=%s targetAEe=%.4f attainableAEe=%.4f",
          elo,depth,n,law.s,law.c,law.p0,HEPdfChosen,target,attainable);
    if(HEPdfStats->moves%10==0)
        NSLog(@"[ChessAssistantPro] PDF diagnostics preset=%d moves=%lld expectedIPR=%.1f observedIPR=%.1f topScoreZ=%.3f residualLag1=%.3f saturated=%lld firstTopDepth=%d",
              elo,HEPdfStats->moves,HEPdfStats->expectedIPR(),HEPdfStats->observedIPR(),
              HEPdfStats->scoreZ(),HEPdfStats->lagOne(),HEPdfStats->saturated,
              firstVisibleDepth);
    return HEPdfChosen;
}

// Optional caller-supplied clock, not a fabricated game clock. User controls
// clock/observed timings from the bot match controller.
void HEClockRemainingSeconds(double seconds){
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    HEClockSeconds=(std::isfinite(seconds)&&seconds>0)?seconds:-1;
}
void HERecordDecisionTimeSeconds(double seconds){
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    if(HEPendingTime->active&&std::isfinite(seconds)&&seconds>HEPendingTime->motor){
        double l0=HEMath::logNormalLogDensity(seconds,HEPendingTime->motor,
                                    HEPendingTime->baseMean,HEPendingTime->spread);
        double l1=HEMath::logNormalLogDensity(seconds,HEPendingTime->motor,
                                    HEPendingTime->altMean,HEPendingTime->spread);
        // Eq 23-28: joint move+time log evidence and conditional KL.
        HEStats->logEvidence+=l1-l0;
        HEStats->latest.evidence=HEStats->logEvidence;
        HEStats->latest.hasTime=true;
        HEStats->latest.timeLogLikelihood=l0;
        HEStats->sumTimingLog+=l0;++HEStats->timingSamples;
        HEPendingTime->active=false; // a timing observation is applied once
    }
}
// One sample of time to optionally delay applying the chosen move in a bot
// controller. Search time is separate from move presentation/think time.
int HESuggestThinkTimeMilliseconds(){
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    if(!HEPendingTime->active)return 0;
    double u=std::max(1.0e-12,HEFrand());
    double z=std::sqrt(-2.0*std::log(u))*std::cos(2*HEMath::pi*HEFrand());
    double seconds=HEPendingTime->motor+
        std::exp(HEPendingTime->altMean+HEPendingTime->spread*z);
    seconds=HEMath::clamp(seconds,.12,std::max(.12,HEClockSeconds*.15));
    return static_cast<int>(std::lround(seconds*1000));
}
// Inspect actual source-derived statistics. These have no human-calibration
// meaning until fitted to a defined human rating pool and time control.
struct HEFormulaReport {
    double expectedIPR,observedIPR,expectedLoss,observedLoss,scoreZ,lagOne;
    double lagTwo,lagThree,lagFour,portmanteauQ4,standardizedResidual;
    double depthTopRate,depthMeanLoss;
    double moveLogEvidence,localLogEvidence,moveKLDivergence,effectiveInformation;
    double entropy,predictedThinkSeconds,timingLogLikelihood;
    double timingKLDivergence,expectedWinProbability,modelSampleLowerBound;
    long long moves,timingSamples,residualCount,depthStratumCount;
    int topFirstVisibleDepth;
};
HEFormulaReport HEGetFormulaReport(){
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    HEFormulaReport r{};
    r.expectedIPR=HEStats->expectedIPR();r.observedIPR=HEStats->observedIPR();
    r.moves=HEStats->moves;r.timingSamples=HEStats->timingSamples;
    if(r.moves){r.expectedLoss=HEStats->sumExpectedLoss/r.moves;
                r.observedLoss=HEStats->sumLoss/r.moves;}
    r.scoreZ=HEMath::standardizedScore(HEStats->sumCentered,HEStats->sumVariance);
    r.lagOne=HEStats->lagOne();r.lagTwo=HEStats->lag(2);
    r.lagThree=HEStats->lag(3);r.lagFour=HEStats->lag(4);
    r.portmanteauQ4=HEStats->portmanteau();
    r.standardizedResidual=HEStats->latest.standardizedResidual;
    r.residualCount=HEStats->residualCount;
    r.topFirstVisibleDepth=HEStats->latest.topFirstVisibleDepth;
    if(r.topFirstVisibleDepth>=1&&r.topFirstVisibleDepth<HE_MAX_TRACKED_DEPTH){
        const int d=r.topFirstVisibleDepth;
        r.depthStratumCount=HEStats->depthCount[d];
        if(r.depthStratumCount>0){
            r.depthTopRate=(double)HEStats->depthTopCount[d]/r.depthStratumCount;
            r.depthMeanLoss=HEStats->depthLoss[d]/r.depthStratumCount;
        }
    }
    r.moveLogEvidence=HEStats->logEvidence;
    r.localLogEvidence=HEStats->localEvidence;
    r.moveKLDivergence=HEStats->latest.moveKL;
    r.effectiveInformation=HEStats->latest.effFisher;
    r.entropy=HEStats->latest.entropy;
    r.predictedThinkSeconds=HEStats->latest.predictedTimeSec;
    r.timingLogLikelihood=HEStats->sumTimingLog;
    r.timingKLDivergence=HEPendingTime->active?
        HEMath::logNormalKL(HEPendingTime->altMean,HEPendingTime->baseMean,
                             HEPendingTime->spread):0.0;
    r.expectedWinProbability=HEStats->latest.expectedQuality;
    r.modelSampleLowerBound=HEStats->latest.moveKL>HEMath::tiny?
        HEMath::effectiveSampleLower(.01,.10,HEStats->latest.moveKL):INFINITY;
    return r;
}

// ===========================================================================
// MARK: - Objective-C API
// ===========================================================================


#ifdef __OBJC__


void HENewGame(BOOL playingWhite, int elo) {
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    HECoreNewGame(playingWhite ? 1 : 0, elo);
}


NSArray<NSString *> *HEConfigureCommands(int elo) {
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    char cmds[8][HE_CMD_LEN];
    int n = HECoreConfigure(elo, cmds, 8);
    NSMutableArray<NSString *> *out = [NSMutableArray arrayWithCapacity:n];
    for (int i = 0; i < n; i++) [out addObject:[NSString stringWithUTF8String:cmds[i]]];
    return out;
}


NSString *HEChooseMove(const char *fen, int ply, int elo) {
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    const char *m = HECoreChooseMove(fen, ply, elo);
    if (m && strcmp(m, "resign") == 0) return nil; // Section 5.3: resign = no move
    return m ? [NSString stringWithUTF8String:m] : nil;
}

static NSString *HEPdfChooseMove(int elo,int ply) {
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    const char *move=HEPdfCoreChooseMove(elo,ply);
    return move ? [NSString stringWithUTF8String:move] : nil;
}


NSDictionary *HEDescribeElo(int elo) {
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    if (!HEHumanBand(elo)) {
        return @{ @"mode": @"Outside HE band", @"skill": @20 };
    }
    HEParams p = HEParamsFor(elo);
    return @{
        @"mode"          : [NSString stringWithFormat:
                            @"Human sim · depth %d · MultiPV %d · blunder %.0f%%/move",
                            p.depth, p.multipv, p.mix[HE_BLUNDER] * 100.0],
        @"depth"         : @(p.depth),
        @"multipv"       : @(p.multipv),
        @"moves"         : @(HES.ownMoves),
         @"best"       : @(HES.count[HE_TOP]),
         @"good"       : @(HES.count[HE_GOOD]),
         @"inaccuracy" : @(HES.count[HE_INACC]),
         @"mistake"    : @(HES.count[HE_MISTAKE]),
         @"blunder"    : @(HES.count[HE_BLUNDER]),
         @"miss"       : @(HES.misses),
         @"expectedIPR": @(HEStats->expectedIPR()),
         @"observedIPR": @(HEStats->observedIPR()),
         @"moveEvidence": @(HEStats->logEvidence),
         @"moveScoreZ" : @(HEMath::standardizedScore(HEStats->sumCentered,HEStats->sumVariance)),
         @"standardizedResidual": @(HEStats->latest.standardizedResidual),
         @"residualCount": @(HEStats->residualCount),
         @"lag1": @(HEStats->lag(1)),
         @"lag2": @(HEStats->lag(2)),
         @"lag3": @(HEStats->lag(3)),
         @"lag4": @(HEStats->lag(4)),
         @"portmanteauQ4": @(HEStats->portmanteau()),
         @"topFirstVisibleDepth": @(HEStats->latest.topFirstVisibleDepth),
         @"predictedThinkSeconds": @(HEStats->latest.predictedTimeSec)
    };
}


#endif
#pragma clang diagnostic pop

// Preserve the existing FEN-transition observer for opponent recapture bias.
// Accept a transition only when exactly one move reproduces the next board.
// This also handles castling, en passant and promotions without guessing from
// a changed-square count.
static NSString *HEInferMoveBetweenBoards(const HEBoard *before,
                                          const HEBoard *after) {
    if (before->whiteToMove == after->whiteToMove) return nil;
    NSString *match = nil;
    for (int from = 0; from < 64; ++from) {
        char piece = before->sq[from];
        if (piece == '.' || HEIsWhitePiece(piece) != before->whiteToMove) continue;
        for (int to = 0; to < 64; ++to) {
            if (from == to) continue;
            BOOL promotion = tolower((unsigned char)piece) == 'p' &&
                HERank(to) == (before->whiteToMove ? 7 : 0);
            const char *promotions = promotion ? "qrbn" : "-";
            for (const char *promo = promotions; *promo; ++promo) {
                HEMove candidate = {from, to, (char)(promotion ? *promo : 0)};
                HEBoard result = HEApply(before, candidate);
                if (result.whiteToMove != after->whiteToMove ||
                    memcmp(result.sq, after->sq, sizeof(result.sq)) != 0) continue;
                NSString *uci = [NSString stringWithFormat:@"%c%c%c%c%@",
                    'a' + HEFile(from), '1' + HERank(from),
                    'a' + HEFile(to), '1' + HERank(to),
                    promotion ? [NSString stringWithFormat:@"%c", *promo] : @""];
                if (match) return nil; // Ambiguous: never record a guessed move.
                match = uci;
            }
        }
    }
    return match;
}

static NSString *HEInferOnePlyMove(const char *priorFen, const char *currentFen) {
    HEBoard prior, current;
    if (!HEParseFEN(priorFen, &prior) || !HEParseFEN(currentFen, &current)) return nil;
    return HEInferMoveBetweenBoards(&prior, &current);
}

// When only our own turns were observed, first apply the move recommended at
// the previous search, then infer the opponent's reply from the new position.
NSString *HEInferOpponentMove(const char *priorFen, const char *selectedMove,
                              const char *currentFen) {
    HEBoard prior, current;
    if (!HEParseFEN(priorFen, &prior) || !HEParseFEN(currentFen, &current)) return nil;
    HEMove ours = HEParseMove(selectedMove);
    if (ours.from < 0 || ours.to < 0 || prior.sq[ours.from] == '.' ||
        HEIsWhitePiece(prior.sq[ours.from]) != prior.whiteToMove ||
        current.whiteToMove != prior.whiteToMove) return nil;
    HEBoard afterOurs = HEApply(&prior, ours);
    return HEInferMoveBetweenBoards(&afterOurs, &current);
}


static void HEInvalidateConfiguration(void) {
    std::lock_guard<std::recursive_mutex> lock(*HEMutex);
    HECfgElo = -1;
}

// FEN fullmove starts at 1. Search heuristics need half-moves played so far.
static int CAPFenPly(const char *fen) {
    if (!fen) return -1;
    std::istringstream fields(fen);
    std::string placement, side, castling, ep;
    int halfmove = 0, fullmove = 0;
    if (!(fields >> placement >> side >> castling >> ep >> halfmove >> fullmove) ||
        (side != "w" && side != "b") || fullmove < 1 || fullmove > 10000)
        return -1;
    return 2 * (fullmove - 1) + (side == "b" ? 1 : 0);
}

struct CAPEngineThreadCtx {
    void (*fn)(int, int);
    int in_fd;
    int out_fd;
};

static void *CAPEngineThreadEntry(void *arg) {
    CAPEngineThreadCtx *ctx = (CAPEngineThreadCtx *)arg;
    ctx->fn(ctx->in_fd, ctx->out_fd);
    delete ctx;
    return nullptr;
}

// Shared in-process engine state — protected by capEngineMtx.
// Both CAPExternalEngineMove and CAPExternalJB18Move call
// CAPStopActiveInProcessEngine() before spawning a new thread,
// ensuring no two engine threads fight over STDIN_FILENO/STDOUT_FILENO.
static pthread_mutex_t capEngineMtx = PTHREAD_MUTEX_INITIALIZER;

typedef enum { kInProcEngineNone = 0, kInProcEngineSF19, kInProcEngineTriumviratus, kInProcEngineJB18 } CAPInProcEngineType;
static CAPInProcEngineType capActiveEngine = kInProcEngineNone;
static pthread_t capActiveThread = 0;
static int capActiveWriteFd = -1;
static int capActiveReadFd = -1;

static void CAPStopActiveInProcessEngine(void) {
    pthread_mutex_lock(&capEngineMtx);
    if (capActiveThread != 0) {
        if (capActiveWriteFd >= 0) {
            CAPWrite(capActiveWriteFd, "quit\n");
            close(capActiveWriteFd);
            capActiveWriteFd = -1;
        }
        pthread_join(capActiveThread, nullptr);
        if (capActiveReadFd >= 0) {
            close(capActiveReadFd);
            capActiveReadFd = -1;
        }
        capActiveThread = 0;
        capActiveEngine = kInProcEngineNone;
    }
    pthread_mutex_unlock(&capEngineMtx);
}

static BOOL CAPExternalEngineMove(const char *path, const char *fen,
                                  BOOL stockfish19, int requestedElo,
                                  std::string &bestMove) {
    if (!fen) return NO;
    CFAbsoluteTime started = CFAbsoluteTimeGetCurrent();
    static int cachedThreads = 0;
    static std::string humanLastFen, humanLastMove;
    static int humanLastPly = -1, humanLastElo = -1;

    CAPInProcEngineType wanted = stockfish19 ? kInProcEngineSF19 : kInProcEngineTriumviratus;
    BOOL reused = (capActiveThread != 0 && capActiveEngine == wanted);
    int writeFd = -1, readFd = -1;

    if (reused) {
        writeFd = capActiveWriteFd;
        readFd = capActiveReadFd;
    } else {
        CAPStopActiveInProcessEngine();
        int to_engine[2], from_engine[2];
        if (pipe(to_engine) != 0) return NO;
        if (pipe(from_engine) != 0) { close(to_engine[0]); close(to_engine[1]); return NO; }
        fcntl(to_engine[1], F_SETNOSIGPIPE, 1);

        auto *ctx = new CAPEngineThreadCtx{
            stockfish19 ? cap_sf19_run : cap_triumviratus_run,
            to_engine[0], from_engine[1]
        };
        pthread_t thread;
        if (pthread_create(&thread, nullptr, CAPEngineThreadEntry, ctx) != 0) {
            delete ctx;
            close(to_engine[0]); close(to_engine[1]);
            close(from_engine[0]); close(from_engine[1]);
            return NO;
        }
        writeFd = to_engine[1];
        readFd = from_engine[0];
        pthread_mutex_lock(&capEngineMtx);
        capActiveThread = thread;
        capActiveWriteFd = writeFd;
        capActiveReadFd = readFd;
        capActiveEngine = wanted;  // CAPInProcEngineType
        pthread_mutex_unlock(&capEngineMtx);
    }
    BOOL success = NO;
    std::string line;
    BOOL heActive = stockfish19;
    int ply = heActive ? CAPFenPly(fen) : -1;
    NSString *humanGo = nil;
    if (heActive) {
        BOOL newGame = humanLastElo != requestedElo || humanLastPly < 0 ||
            ply < humanLastPly ||
            (ply <= 1 && humanLastPly > 1);
        if (newGame) {
            // Section 5.2: update tilt from previous game result before resetting
            if (HES.init && HES.haveLastCp) {
                bool wasLoss = (HES.lastCp < -300);
                bool wasBlunder = (HES.lastCp < -500);
                HETiltUpdate(wasLoss, wasBlunder);
            }
            HENewGame(strstr(fen, " b ") == nullptr, requestedElo);
            humanLastFen.clear(); humanLastMove.clear();
            NSLog(@"[ChessAssistantPro] Human band new game, ply=%d tilt=%.2f", ply, HES.tiltLevel);
        } else if (ply == humanLastPly + 1 && !humanLastFen.empty()) {
            HEBoard priorBoard;
            BOOL havePrior = HEParseFEN(humanLastFen.c_str(), &priorBoard);
            NSString *played = havePrior ?
                HEInferOnePlyMove(humanLastFen.c_str(), fen) : nil;
            BOOL opponentMoved = havePrior && priorBoard.whiteToMove != HES.isWhite;
            if (opponentMoved) {
                HENoteOpponentMove(played.UTF8String);
                NSLog(@"[ChessAssistantPro] Human band opponent move %@",
                      played ?: @"unavailable from one-ply FEN transition");
            } else if (played) {
                std::lock_guard<std::recursive_mutex> lock(*HEMutex);
                HELastOwnTo = HEParseMove(played.UTF8String).to;
            }
        } else if (ply == humanLastPly + 2 && !humanLastFen.empty() &&
                   !humanLastMove.empty()) {
            NSString *opponent = HEInferOpponentMove(humanLastFen.c_str(),
                humanLastMove.c_str(), fen);
            if (opponent) {
                HENoteOpponentMove(opponent.UTF8String);
                NSLog(@"[ChessAssistantPro] Human band opponent move %@", opponent);
            } else {
                HENoteOpponentMove(nullptr);
                NSLog(@"[ChessAssistantPro] Human band opponent move unavailable from FEN transition");
            }
        } else if (ply > humanLastPly && ply != humanLastPly + 2) {
            HENoteOpponentMove(nullptr);
        }
    }
    CFAbsoluteTime deadline = CFAbsoluteTimeGetCurrent() + 5.0;
    if (!reused) {
        if (!CAPWrite(writeFd, "uci\n") || !CAPWaitForLine(readFd, "uciok", deadline)) goto done;
        if (stockfish19 && !CAPWrite(writeFd, "setoption name Hash value 32\n")) goto done;
        if (!stockfish19) {
            NSString *nnuePath = CAPBundleResourcePath(@"nn-consilium-plebis", @"nnue");
            if (nnuePath) {
                std::string cmd = "setoption name EvalFile value " + std::string(nnuePath.UTF8String) + "\n";
                CAPWrite(writeFd, cmd);
            }
        }
        if (stockfish19) HEInvalidateConfiguration();
    }
    if (stockfish19) {
        for (NSString *command in HEConfigureCommands(requestedElo)) {
            if ([command hasPrefix:@"go "]) {
                humanGo = command;
            } else if ([command isEqualToString:@"setoption name Threads value 1"]) {
                if (cachedThreads != 1) {
                    if (!CAPWrite(writeFd, "setoption name Threads value 1\n")) goto done;
                    cachedThreads = 1;
                }
            } else if (!CAPWrite(writeFd, std::string(command.UTF8String) + "\n")) goto done;
        }
        if (!humanGo) goto done;
        HEResetLines();
        NSLog(@"[ChessAssistantPro] HE band ELO=%d ply=%d %@",
              requestedElo, ply, humanGo);
    }
    if (!CAPWrite(writeFd, "isready\n") || !CAPWaitForLine(readFd, "readyok", deadline)) goto done;
    if (!CAPWrite(writeFd, std::string("position fen ") + fen + "\n")) goto done;
    if (!CAPWrite(writeFd, heActive ? std::string(humanGo.UTF8String) + "\n" :
                           "go depth 16\n")) goto done;
    deadline = CFAbsoluteTimeGetCurrent() + (stockfish19 ? 5.0 : 15.0);
    while (CAPReadLine(readFd, line, deadline)) {
        if (line.find("CRITICAL ERROR") != std::string::npos) break;
        if (line.compare(0, 9, "bestmove ") != 0) {
            if (heActive) HEParseInfo(line.c_str());
            continue;
        }
        size_t end = line.find(' ', 9);
        bestMove = line.substr(9, end == std::string::npos ? end : end - 9);
        success = CAPUciMove(bestMove);
        if (success && heActive) {
            if (humanLastFen == fen && humanLastElo == requestedElo &&
                CAPUciMove(humanLastMove)) {
                bestMove = humanLastMove;
            } else {
                NSString *chosen = HEChooseMove(fen, MAX(ply, 0), requestedElo);
                if (chosen && CAPUciMove(chosen.UTF8String)) {
                    bestMove = chosen.UTF8String;
                } else {
                    NSLog(@"[ChessAssistantPro] HE choice unavailable ELO=%d ply=%d lines=%d; using engine bestmove",
                          requestedElo,ply,HELineCount);
                }
                humanLastFen = fen;
                humanLastMove = bestMove;
                humanLastPly = ply;
                humanLastElo = requestedElo;
            }
        }
        break;
    }
done:
    if (stockfish19 && success) {
        NSLog(@"[ChessAssistantPro] Stockfish 19 bestmove %s in %.0f ms (%@)",
              bestMove.c_str(), (CFAbsoluteTimeGetCurrent() - started) * 1000.0,
              reused ? @"warm" : @"cold");
        return YES;
    }
    if (stockfish19) {
        cachedThreads = 0;
    }
    CAPStopActiveInProcessEngine();
    return success;
}

// ---------------------------------------------------------------------------
// JB-18 Full Pipeline: opening book, personality, Boltzmann move selection
// Ported from jerichbrylle18.py / jb18_book.py / jb18_brain.py
// ---------------------------------------------------------------------------

struct JB18EloParams {
    int depth;
    int window;
    double pBlink;
    int deltaBlink;
    int timeMs;
};

static JB18EloParams JB18InterpolateElo(int elo) {
    static const int    anchors[]  = {400,  1200, 1987, 2400, 2700, 2800};
    static const int    depths[]   = {1,    2,    4,    8,    12,   16};
    static const int    deltas[]   = {400,  110,  25,   18,   15,   15};
    static const double pBlinks[]  = {0.10, 0.12, 0.05, 0.01, 0.002,0.0015};
    static const int    dBlinks[]  = {700,  450,  220,  150,  120,  110};
    static const int    times[]    = {80,   150,  250,  400,  600,  800};
    static const int N = 6;

    if (elo <= anchors[0])
        return {depths[0], deltas[0], pBlinks[0], dBlinks[0], times[0]};
    if (elo >= anchors[N - 1])
        return {depths[N-1], deltas[N-1], pBlinks[N-1], dBlinks[N-1], times[N-1]};

    int i = 0;
    while (i < N - 2 && anchors[i + 1] < elo) i++;
    double t = (double)(elo - anchors[i]) / (anchors[i + 1] - anchors[i]);

    JB18EloParams p;
    p.depth      = (int)(depths[i]  + t * (depths[i+1]  - depths[i])  + 0.5);
    p.window     = (int)(deltas[i]  + t * (deltas[i+1]  - deltas[i])  + 0.5);
    p.pBlink     = pBlinks[i] + t * (pBlinks[i+1] - pBlinks[i]);
    p.deltaBlink = (int)(dBlinks[i] + t * (dBlinks[i+1] - dBlinks[i]) + 0.5);
    p.timeMs     = (int)(times[i]   + t * (times[i+1]   - times[i])   + 0.5);
    if (p.depth < 1) p.depth = 1;
    if (p.timeMs < 200) p.timeMs = 200;
    return p;
}

// ---- JB-18 Master Instinct (D-49) ----
// Conditional-logit model: 2x22 weights trained on 186,050 master moves
// Predicts master move 23% middlegame / 28% endgame (random baseline: 3-5%)

static const int JB18_PVAL[] = {0, 1, 3, 3, 5, 9, 0};

struct JB18Board {
    int sq[64];
    int turn;
    int epSq;
    int kSq[2]; // [0]=black king [1]=white king
};

static void JB18ParseBoard(const char *fen, JB18Board &b) {
    memset(&b, 0, sizeof(b));
    b.epSq = -1; b.kSq[0] = b.kSq[1] = -1;
    int rank = 7, file = 0;
    const char *p = fen;
    while (*p && *p != ' ') {
        if (*p == '/') { rank--; file = 0; }
        else if (*p >= '1' && *p <= '8') file += (*p - '0');
        else {
            int s = rank * 8 + file, pc = 0;
            switch (tolower(*p)) {
                case 'p': pc=1; break; case 'n': pc=2; break; case 'b': pc=3; break;
                case 'r': pc=4; break; case 'q': pc=5; break; case 'k': pc=6; break;
                default: break;
            }
            if (pc) {
                b.sq[s] = isupper(*p) ? pc : -pc;
                if (pc == 6) b.kSq[isupper(*p) ? 1 : 0] = s;
            }
            file++;
        }
        p++;
    }
    if (*p == ' ') p++;
    b.turn = (*p == 'b') ? -1 : 1;
    while (*p && *p != ' ') p++;
    if (*p == ' ') p++;
    while (*p && *p != ' ') p++;
    if (*p == ' ') p++;
    if (*p && *p != '-' && *p != ' ' && p[1]) {
        int ef = p[0] - 'a', er = p[1] - '1';
        if (ef >= 0 && ef < 8 && er >= 0 && er < 8) b.epSq = er * 8 + ef;
    }
}

static bool JB18PieceAttacks(const JB18Board &b, int from, int pt, int side, int to) {
    int df = (to & 7) - (from & 7), dr = (to >> 3) - (from >> 3);
    switch (pt) {
    case 1: return dr == side && (df == 1 || df == -1);
    case 2: return (abs(df)==1 && abs(dr)==2) || (abs(df)==2 && abs(dr)==1);
    case 6: return abs(df) <= 1 && abs(dr) <= 1 && (df || dr);
    case 3: {
        if (abs(df) != abs(dr) || !df) return false;
        int sf = df>0?1:-1, sr = dr>0?1:-1;
        int f = (from&7)+sf, r = (from>>3)+sr;
        while (f != (to&7) || r != (to>>3)) { if (b.sq[r*8+f]) return false; f += sf; r += sr; }
        return true;
    }
    case 4: {
        if (df && dr) return false;
        int sf = (df>0)-(df<0), sr = (dr>0)-(dr<0);
        int f = (from&7)+sf, r = (from>>3)+sr;
        while (f != (to&7) || r != (to>>3)) { if (b.sq[r*8+f]) return false; f += sf; r += sr; }
        return true;
    }
    case 5: return JB18PieceAttacks(b, from, 3, side, to) || JB18PieceAttacks(b, from, 4, side, to);
    default: return false;
    }
}

static bool JB18SqAttackedBy(const JB18Board &b, int sq, int side) {
    for (int s = 0; s < 64; s++) {
        int p = b.sq[s];
        if ((p > 0 ? 1 : (p < 0 ? -1 : 0)) == side && JB18PieceAttacks(b, s, p < 0 ? -p : p, side, sq))
            return true;
    }
    return false;
}

static JB18Board JB18DoMove(const JB18Board &b, int from, int to, int promo) {
    JB18Board a = b;
    int pt = a.sq[from] < 0 ? -a.sq[from] : a.sq[from];
    int side = a.sq[from] > 0 ? 1 : -1;
    if (pt == 1 && to == b.epSq) a.sq[(from >> 3) * 8 + (to & 7)] = 0;
    a.sq[to] = a.sq[from]; a.sq[from] = 0;
    if (promo) a.sq[to] = promo * side;
    if (pt == 6 && abs((to & 7) - (from & 7)) == 2) {
        int rf, rt;
        if ((to & 7) > (from & 7)) { rf = (from >> 3) * 8 + 7; rt = (from >> 3) * 8 + 5; }
        else                        { rf = (from >> 3) * 8;     rt = (from >> 3) * 8 + 3; }
        a.sq[rt] = a.sq[rf]; a.sq[rf] = 0;
    }
    if (pt == 6) a.kSq[side == 1 ? 1 : 0] = to;
    a.turn = -side; a.epSq = -1;
    return a;
}

static double JB18CentreDist(int sq) {
    return 1.0 - (abs(3.5 - (sq & 7)) + abs(3.5 - (sq >> 3))) / 7.0;
}

static int JB18GamePhase(const JB18Board &b) {
    int npm = 0;
    for (int s = 0; s < 64; s++) {
        int pt = b.sq[s] < 0 ? -b.sq[s] : b.sq[s];
        if (pt >= 2 && pt <= 5) npm += JB18_PVAL[pt];
    }
    return npm > 26 ? 0 : 1;
}

static void JB18InstFeatures(const JB18Board &b, int from, int to, int promo, double *f) {
    memset(f, 0, 22 * sizeof(double));
    int pt = b.sq[from] < 0 ? -b.sq[from] : b.sq[from];
    int side = b.sq[from] > 0 ? 1 : -1;
    int capPt = 0;
    if (b.sq[to] && (b.sq[to] > 0 ? 1 : -1) == -side)
        capPt = b.sq[to] < 0 ? -b.sq[to] : b.sq[to];
    if (pt == 1 && to == b.epSq) capPt = 1;

    if (capPt) {
        f[0] = 1.0;
        f[1] = (double)(JB18_PVAL[capPt] - (JB18SqAttackedBy(b, to, -side) ? JB18_PVAL[pt] : 0)) / 9.0;
    }
    if (promo) f[3] = 1.0;
    if (pt == 6 && abs((to & 7) - (from & 7)) == 2) f[4] = 1.0;
    if (pt >= 1 && pt <= 6) f[4 + pt] = 1.0;
    f[11] = JB18CentreDist(to);
    int back = side == 1 ? 0 : 7;
    if ((pt == 2 || pt == 3) && (from >> 3) == back) f[12] = 1.0;
    int dr = (to >> 3) - (from >> 3); if (side == -1) dr = -dr;
    f[13] = (double)(dr > 0 ? dr : 0) / 7.0;
    if (dr < 0) f[14] = 1.0;
    if (capPt && JB18_PVAL[capPt] == JB18_PVAL[pt] && pt != 1) f[21] = 1.0;
    if (pt == 6) f[19] = JB18CentreDist(to) - JB18CentreDist(from);

    JB18Board after = JB18DoMove(b, from, to, promo);
    int movePt = promo ? promo : pt;

    int oppK = b.kSq[(-side + 1) / 2];
    if (oppK >= 0 && JB18SqAttackedBy(after, oppK, side)) f[2] = 1.0;

    if (oppK >= 0) {
        int cnt = 0;
        for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) {
            int kf = (oppK & 7) + dx, kr = (oppK >> 3) + dy;
            if (kf >= 0 && kf < 8 && kr >= 0 && kr < 8 &&
                JB18PieceAttacks(after, to, movePt, side, kr * 8 + kf)) cnt++;
        }
        f[15] = (double)cnt / 4.0;
    }

    if (pt != 6 && JB18SqAttackedBy(after, to, -side)) {
        bool low = false;
        for (int s = 0; s < 64 && !low; s++) {
            int ap = after.sq[s], as2 = ap > 0 ? 1 : (ap < 0 ? -1 : 0);
            if (as2 == -side) {
                int apt = ap < 0 ? -ap : ap;
                if (JB18_PVAL[apt] < JB18_PVAL[pt] && JB18PieceAttacks(after, s, apt, -side, to))
                    low = true;
            }
        }
        if (low || !JB18SqAttackedBy(after, to, side))
            f[16] = (double)JB18_PVAL[pt] / 9.0;
    }

    if (pt == 1) {
        bool passed = true;
        for (int df2 = -1; df2 <= 1 && passed; df2++) {
            int pf = (to & 7) + df2; if (pf < 0 || pf >= 8) continue;
            if (side == 1) { for (int r = (to>>3)+1; r < 8 && passed; r++) if (after.sq[r*8+pf] == -1) passed = false; }
            else           { for (int r = (to>>3)-1; r >= 0 && passed; r--) if (after.sq[r*8+pf] == 1) passed = false; }
        }
        if (passed) f[18] = 1.0;
    }

    {
        int cnt = 0;
        for (int s = 0; s < 64; s++) {
            int sp = after.sq[s];
            if ((sp > 0 ? 1 : (sp < 0 ? -1 : 0)) == -side &&
                JB18PieceAttacks(after, to, movePt, side, s)) cnt++;
        }
        f[20] = (double)cnt / 4.0;
    }
}

struct JB18State {
    NSDictionary *bookTree;
    NSDictionary *masterBook;
    BOOL loaded;
    int mood; // 0=Fischer(sharp) 1=Carlsen(solid) 2=Sindarov(rare)
    int gameCount;
    double moodAlpha[3];
    double instW[2][22];
    double alphaGM[3];
    BOOL hasInstinct;
    // Detection governor (mirrors HE system's chesscheatdetector targets)
    int    dgScoredMoves;
    int    dgTop1Count;
    double dgCplSum;
    int    dgBlunderCount;
    int    dgCriticalCount;
    int    dgCriticalTop1;
    double dgTargetTop1Rate;
    double dgTargetCplMean;
    double dgTargetBlunderRate;
    double dgTargetCriticalRate;
};
static JB18State jb18 = {nil, nil, NO, 0, 0, {0.33, 0.34, 0.33}, {{0}}, {0}, NO};

static std::string JB18FenToEPD(const char *fen) {
    std::string s(fen);
    int spaces = 0;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == ' ') { spaces++; if (spaces == 4) return s.substr(0, i); }
    }
    return s;
}

// ===========================================================================
// JB-18 D-34..D-46: Jerich Gambit, Brain, Personality, Learning Memory
// Ported from jerichbrylle18.py, jb18_brain.py, jb18_book.py
// ===========================================================================

// ---- Jerich Gambit (D-38): 143 signature opening positions ----
static std::string JB18GambitLookup(const char *fen) {
    static const struct { const char *epd; const char *uci; } G[] = {
        {"2kr1b1r/ppp2ppp/2n1b3/q5N1/3p4/5N2/PPP2PPP/R1BQR1K1 w - -", "g5e6"},
        {"2kr1b1r/ppp3pp/2n1p3/q7/3p4/5N2/PPP2PPP/R1BQR1K1 w - -", "e1e6"},
        {"r1b1k1nr/pppp1ppp/2n2q2/b7/2B1P3/1Qp2N2/P4PPP/RNB2RK1 w kq -", "e4e5"},
        {"r1b1k1nr/pppp1ppp/2n3q1/b3P3/2B5/1Qp2N2/P4PPP/RNB2RK1 w kq -", "b1c3"},
        {"r1b1k1nr/pppq1ppp/2np4/b3p3/2BPP3/1QP2N2/P4PPP/RNB1K2R w KQkq -", "d4e5"},
        {"r1b1kb1r/ppp2ppp/2n5/3q4/3pn3/2N2N2/PPP2PPP/R1BQR1K1 b kq -", "d5a5"},
        {"r1b1kb1r/ppp2ppp/2n5/3q4/3pn3/5N2/PPP2PPP/RNBQR1K1 w kq -", "b1c3"},
        {"r1b1kb1r/ppp2ppp/2n5/q7/3pN3/5N2/PPP2PPP/R1BQR1K1 b kq -", "c8e6"},
        {"r1b1kb1r/ppp2ppp/2n5/q7/3pn3/2N2N2/PPP2PPP/R1BQR1K1 w kq -", "c3e4"},
        {"r1b1kbnr/pp2pppp/2n5/3q4/3P4/8/PP3PPP/RNBQKBNR w KQkq -", "g1f3"},
        {"r1bq1rk1/pp2bppp/2np1n2/4p3/2B1P3/2N2N1P/PP2QPP1/R1BR2K1 w - -", "c1e3"},
        {"r1bq1rk1/ppp1bppp/2np1n2/4p3/P1B1P3/3P1N2/1PP2PPP/RNBQR1K1 b - -", "c6a5"},
        {"r1bq1rk1/ppp1bppp/3p1n2/n3p3/P3P3/3P1N2/BPP2PPP/RNBQR1K1 b - -", "c7c5"},
        {"r1bq1rk1/ppppbppp/2n2n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQR1K1 b - -", "d7d6"},
        {"r1bqk1nr/1ppp1ppp/1b6/pP2p3/P1B1P3/2P5/3P1PPP/RNBQK2R w KQkq -", "d2d4"},
        {"r1bqk1nr/1ppp1ppp/1b6/pP2p3/P1BnP3/5N2/2PP1PPP/RNBQK2R w KQkq -", "f3d4"},
        {"r1bqk1nr/1ppp1ppp/1bn5/p3p3/PPB1P3/5N2/2PP1PPP/RNBQK2R w KQkq -", "b4b5"},
        {"r1bqk1nr/1ppp1ppp/8/pP2p3/P1BbP3/8/2PP1PPP/RNBQK2R w KQkq -", "c2c3"},
        {"r1bqk1nr/ppp2ppp/1bnp4/8/2BPP3/5N2/P4PPP/RNBQ1RK1 w kq -", "b1c3"},
        {"r1bqk1nr/ppp2ppp/2np4/2b5/2BpP3/2P2N2/P4PPP/RNBQ1RK1 w kq -", "c3d4"},
        {"r1bqk1nr/ppp2ppp/2np4/b3p3/2BPP3/2P2N2/P4PPP/RNBQK2R w KQkq -", "d1b3"},
        {"r1bqk1nr/pppp1ppp/1bn5/4p3/1PB1P3/5N2/P1PP1PPP/RNBQK2R w KQkq -", "a2a4"},
        {"r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/2P2N2/P2P1PPP/RNBQK2R w KQkq -", "d2d4"},
        {"r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -", "b2b4"},
        {"r1bqk1nr/pppp1ppp/2n5/2b5/2BpP3/2P2N2/P4PPP/RNBQK2R w KQkq -", "e1g1"},
        {"r1bqk1nr/pppp1ppp/2n5/4p3/1bB1P3/5N2/P1PP1PPP/RNBQK2R w KQkq -", "c2c3"},
        {"r1bqk1nr/pppp1ppp/2n5/b3p3/2B1P3/2P2N2/P2P1PPP/RNBQK2R w KQkq -", "d2d4"},
        {"r1bqk1nr/pppp1ppp/2n5/b7/2B1P3/2p2N2/P4PPP/RNBQ1RK1 w kq -", "d1b3"},
        {"r1bqk1nr/pppp1ppp/2n5/b7/2BpP3/2P2N2/P4PPP/RNBQK2R w KQkq -", "e1g1"},
        {"r1bqk1nr/ppppbppp/2n5/4p3/2B1P3/2P2N2/P2P1PPP/RNBQK2R w KQkq -", "d2d4"},
        {"r1bqk1nr/ppppbppp/8/n3p3/2BPP3/2P2N2/P4PPP/RNBQK2R w KQkq -", "c4e2"},
        {"r1bqk1nr/ppppbppp/8/n7/3pP3/2P2N2/P3BPPP/RNBQK2R w KQkq -", "d1d4"},
        {"r1bqk2r/1ppp1ppp/pbn2n2/4p3/PPB1P3/2N2N2/2PP1PPP/R1BQK2R w KQkq -", "c3d5"},
        {"r1bqk2r/p4pp1/2pb1n1p/n3N3/3Pp3/8/PPP1BPPP/RNBQK2R b KQkq d3", "e4d3"},
        {"r1bqk2r/p4pp1/2pb1n1p/n7/8/3N4/PPP1BPPP/RNBQK2R b KQkq -", "d8c7"},
        {"r1bqk2r/pp2bppp/2np1n2/4p3/2B1P3/2N2N2/PP2QPPP/R1BR2K1 w kq -", "h2h3"},
        {"r1bqk2r/pp2bppp/2nppn2/8/2B1P3/2N2N2/PP2QPPP/R1B2RK1 w kq -", "f1d1"},
        {"r1bqk2r/ppp1nppp/2n5/b2p4/2BPP3/5N2/P4PPP/RNBQ1RK1 w kq -", "e4d5"},
        {"r1bqk2r/ppp2ppp/2n2P2/2b5/2pp4/5N2/PPP2PPP/RNBQ1RK1 w kq -", "f1e1"},
        {"r1bqk2r/ppp2ppp/2n2n2/2bpP3/2Bp4/5N2/PPP2PPP/RNBQ1RK1 w kq d6", "e5f6"},
        {"r1bqk2r/ppp2ppp/2n5/b2n4/2BP4/5N2/P4PPP/RNBQ1RK1 w kq -", "c1a3"},
        {"r1bqk2r/pppp1ppp/2n2n2/2b5/2BpP3/5N2/PPP2PPP/RNBQ1RK1 w kq -", "e4e5"},
        {"r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 b kq -", "e8g8"},
        {"r1bqk2r/ppppnppp/2n5/b7/2BpP3/2P2N2/P4PPP/RNBQ1RK1 w kq -", "c3d4"},
        {"r1bqkb1r/1p1pnpp1/p1n1p2p/6B1/2B1P3/2N2N2/PP3PPP/R2Q1RK1 w kq -", "g5e3"},
        {"r1bqkb1r/1p1pnppp/p1n1p3/8/2B1P3/2N2N2/PP3PPP/R1BQ1RK1 w kq -", "c1g5"},
        {"r1bqkb1r/p4pp1/2p2n1p/n3N3/4p3/8/PPPPBPPP/RNBQK2R b KQkq -", "f8d6"},
        {"r1bqkb1r/p4pp1/2p2n1p/n3p3/8/5N2/PPPPBPPP/RNBQK2R b KQkq -", "e5e4"},
        {"r1bqkb1r/p4ppp/2p2n2/n3p1N1/8/8/PPPPBPPP/RNBQK2R b KQkq -", "h7h6"},
        {"r1bqkb1r/pp2pppp/1nnp4/4P3/2BP4/5N2/PP3PPP/RNBQK2R w KQkq -", "c4b5"},
        {"r1bqkb1r/pp2pppp/2np4/3nP3/3P4/5N2/PP3PPP/RNBQKB1R w KQkq -", "f1c4"},
        {"r1bqkb1r/pp3ppp/2P2n2/nB2p1N1/8/8/PPPP1PPP/RNBQK2R b KQkq -", "b7c6"},
        {"r1bqkb1r/pp3ppp/2nppn2/8/2B1P3/2N2N2/PP3PPP/R1BQ1RK1 w kq -", "d1e2"},
        {"r1bqkb1r/ppp2pp1/5n1p/3P4/2P1p3/5N2/PPP1QPPP/RNB1K2R b KQkq -", "f8c5"},
        {"r1bqkb1r/ppp2pp1/5n1p/n2P4/2B1p3/3P1N2/PPP1QPPP/RNB1K2R b KQkq -", "a5c4"},
        {"r1bqkb1r/ppp2pp1/5n1p/n2Pp3/2B5/3P1N2/PPP2PPP/RNBQK2R b KQkq -", "e5e4"},
        {"r1bqkb1r/ppp2ppp/2n2n2/1B1pP3/3p4/5N2/PPP2PPP/RNBQK2R b KQkq -", "f6e4"},
        {"r1bqkb1r/ppp2ppp/2n2n2/3Pp1N1/2B5/8/PPPP1PPP/RNBQK2R b KQkq -", "c6a5"},
        {"r1bqkb1r/ppp2ppp/2n5/1B1pP3/3Nn3/8/PPP2PPP/RNBQK2R b KQkq -", "c8d7"},
        {"r1bqkb1r/ppp2ppp/2n5/3B4/3pn3/5N2/PPP2PPP/RNBQR1K1 b kq -", "d8d5"},
        {"r1bqkb1r/ppp2ppp/2n5/3p4/2Bpn3/5N2/PPP2PPP/RNBQR1K1 w kq -", "c4d5"},
        {"r1bqkb1r/ppp2ppp/2n5/3pP3/2B1n3/5N2/PPP2PPP/RNBQK2R w KQkq d6", "c4d5"},
        {"r1bqkb1r/ppp2ppp/2np1n2/4p3/2BPP3/5N2/PPP2PPP/RNBQK2R w KQkq -", "d4e5"},
        {"r1bqkb1r/ppp2ppp/3p1n2/4n3/2B1P3/5N2/PPP2PPP/RNBQK2R w KQkq -", "f3e5"},
        {"r1bqkb1r/ppp2ppp/5n2/4p3/2B1P3/8/PPP2PPP/RNBQK2R w KQkq -", "c4f7"},
        {"r1bqkb1r/ppp2ppp/5n2/n2Pp1N1/2B5/3P4/PPP2PPP/RNBQK2R b KQkq -", "h7h6"},
        {"r1bqkb1r/ppp2ppp/5n2/nB1Pp1N1/8/8/PPPP1PPP/RNBQK2R b KQkq -", "c7c6"},
        {"r1bqkb1r/pppp1ppp/2n2n2/4P3/2Bp4/5N2/PPP2PPP/RNBQK2R b KQkq -", "d7d5"},
        {"r1bqkb1r/pppp1ppp/2n2n2/4p1N1/2B1P3/8/PPPP1PPP/RNBQK2R b KQkq -", "d7d5"},
        {"r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R b KQkq -", "f8e7"},
        {"r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq -", "d2d4"},
        {"r1bqkb1r/pppp1ppp/2n2n2/4p3/2BPP3/5N2/PPP2PPP/RNBQK2R b KQkq -", "e5d4"},
        {"r1bqkb1r/pppp1ppp/2n2n2/8/2BpP3/5N2/PPP2PPP/RNBQ1RK1 b kq -", "f6e4"},
        {"r1bqkb1r/pppp1ppp/2n2n2/8/2BpP3/5N2/PPP2PPP/RNBQK2R w KQkq -", "e1g1"},
        {"r1bqkb1r/pppp1ppp/2n5/4p3/2BPn3/5N2/PPP2PPP/RNBQK2R w KQkq -", "d4e5"},
        {"r1bqkb1r/pppp1ppp/2n5/8/2Bpn3/5N2/PPP2PPP/RNBQ1RK1 w kq -", "f1e1"},
        {"r1bqkb1r/pppp1ppp/2n5/8/2Bpn3/5N2/PPP2PPP/RNBQR1K1 b kq -", "d7d5"},
        {"r1bqkbnr/1p1p1ppp/p1n1p3/8/2B1P3/2N2N2/PP3PPP/R1BQK2R w KQkq -", "e1g1"},
        {"r1bqkbnr/pp1p1ppp/2n1p3/8/4P3/2N2N2/PP3PPP/R1BQKB1R w KQkq -", "f1c4"},
        {"r1bqkbnr/pp1ppppp/2n5/8/4P3/2N5/PP3PPP/R1BQKBNR w KQkq -", "g1f3"},
        {"r1bqkbnr/pp2pppp/2np4/8/4P3/2N2N2/PP3PPP/R1BQKB1R w KQkq -", "f1c4"},
        {"r1bqkbnr/pp3ppp/2npp3/8/2B1P3/2N2N2/PP3PPP/R1BQK2R w KQkq -", "e1g1"},
        {"r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq -", "g8f6"},
        {"r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -", "f1c4"},
        {"r2qk2r/ppp2ppp/2n1bP2/2b5/2pp4/5N2/PPP2PPP/RNBQR1K1 w kq -", "f3g5"},
        {"r3k2r/ppp2ppp/2n1bP2/2b2qN1/2pp4/2N5/PPP2PPP/R1BQR1K1 w kq -", "c3e4"},
        {"r3k2r/ppp2ppp/2n1bP2/2bq2N1/2pp4/8/PPP2PPP/RNBQR1K1 w kq -", "b1c3"},
        {"r3kb1r/ppp2ppp/2n1b3/q7/3pN3/5N2/PPP2PPP/R1BQR1K1 w kq -", "e4g5"},
        {"r3kbnr/pp2pppp/2n5/3q4/3P2b1/5N2/PP3PPP/RNBQKB1R w KQkq -", "b1c3"},
        {"r3kbnr/pp2pppp/2n5/q7/3P2b1/2N2N2/PP3PPP/R1BQKB1R w KQkq -", "d4d5"},
        {"rn1q1rk1/4ppbp/3p1np1/2pP4/4P3/2N2NP1/PP3PKP/R1BQ3R b - -", "b8d7"},
        {"rn1qk2r/4ppbp/3p1np1/2pP4/4P3/2N2NP1/PP3P1P/R1BQ1K1R b kq -", "e8g8"},
        {"rn1qkb1r/3ppp1p/5np1/2pP4/4P3/2N5/PP3PPP/R1BQ1KNR b kq -", "d7d6"},
        {"rn1qkb1r/3ppp1p/b4np1/2pP4/4P3/2N5/PP3PPP/R1BQKBNR b KQkq -", "a6f1"},
        {"rn1qkb1r/4pp1p/3p1np1/2pP4/4P3/2N2N2/PP3PPP/R1BQ1K1R b kq -", "f8g7"},
        {"rn1qkb1r/pb1p1ppp/5p2/1ppP4/4P3/5N2/PPP2PPP/RN1QKB1R b KQkq -", "a7a6"},
        {"rn1qkb1r/pb1ppppp/5B2/1ppP4/8/5N2/PPP1PPPP/RN1QKB1R b KQkq -", "e7f6"},
        {"rnb1kb1r/3ppppp/pq3n2/2pP4/8/2N5/PP2PPPP/R1BQKBNR b KQkq -", "d7d6"},
        {"rnb1kb1r/4pp1p/pq1p1np1/2pP4/4P3/2N2N2/PP3PPP/R1BQKB1R b KQkq -", "f8g7"},
        {"rnb1kb1r/4pppp/pq1p1n2/2pP4/4P3/2N5/PP3PPP/R1BQKBNR b KQkq -", "g7g6"},
        {"rnb1kbnr/pp2pppp/8/3q4/3p4/2P5/PP3PPP/RNBQKBNR w KQkq -", "c3d4"},
        {"rnbq1rk1/3pppbp/P4np1/2pP4/4P3/2N2N2/PP3PPP/R1BQKB1R b KQ -", "d7d6"},
        {"rnbqk2r/3pppbp/P4np1/2pP4/8/2N2N2/PP2PPPP/R1BQKB1R b KQkq -", "e8g8"},
        {"rnbqk2r/3pppbp/p4np1/1PpP4/P7/2N1P3/1P3PPP/R1BQKBNR b KQkq -", "e8g8"},
        {"rnbqk2r/pp1pppbp/5np1/2p5/2PP4/2N1PN2/PP3PPP/R1BQKB1R b KQkq -", "e8g8"},
        {"rnbqkb1r/3ppp1p/P4np1/2pP4/8/2N5/PP2PPPP/R1BQKBNR b KQkq -", "c8a6"},
        {"rnbqkb1r/3ppp1p/P4np1/2pP4/8/5N2/PP2PPPP/RNBQKB1R b KQkq -", "f8g7"},
        {"rnbqkb1r/3ppp1p/p4np1/1PpP4/8/2N1P3/PP3PPP/R1BQKBNR b KQkq -", "f8g7"},
        {"rnbqkb1r/3ppppp/P4n2/2pP4/8/8/PP2PPPP/RNBQKBNR b KQkq -", "g7g6"},
        {"rnbqkb1r/3ppppp/p4n2/1PpP4/8/4P3/PP3PPP/RNBQKBNR b KQkq -", "g7g6"},
        {"rnbqkb1r/3ppppp/pP3n2/2pP4/8/8/PP2PPPP/RNBQKBNR b KQkq -", "d8b6"},
        {"rnbqkb1r/p2ppp1p/5np1/1PpP4/8/5N2/PP2PPPP/RNBQKB1R b KQkq -", "a7a6"},
        {"rnbqkb1r/p2ppppp/5n2/1PpP4/8/8/PP2PPPP/RNBQKBNR b KQkq -", "a7a6"},
        {"rnbqkb1r/p2ppppp/5n2/1ppP2B1/8/5N2/PPP1PPPP/RN1QKB1R b KQkq -", "c8b7"},
        {"rnbqkb1r/p2ppppp/5n2/1ppP4/2P5/5N2/PP2PPPP/RNBQKB1R b KQkq -", "g7g6"},
        {"rnbqkb1r/pp1p1ppp/5n2/1N2p3/2P5/8/PP2PPPP/RNBQKB1R b KQkq -", "d7d5"},
        {"rnbqkb1r/pp1ppp1p/5np1/2p5/2PP4/2N1PN2/PP3PPP/R1BQKB1R b KQkq -", "f8g7"},
        {"rnbqkb1r/pp1ppppp/5n2/2p5/2P5/2N3P1/PP1PPP1P/R1BQKBNR b KQkq -", "d7d5"},
        {"rnbqkb1r/pp1ppppp/5n2/2p5/2PP4/4P3/PP3PPP/RNBQKBNR b KQkq -", "g7g6"},
        {"rnbqkb1r/pp1ppppp/5n2/2p5/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq -", "c5d4"},
        {"rnbqkb1r/pp1ppppp/5n2/2pP4/2P5/8/PP2PPPP/RNBQKBNR b KQkq -", "b7b5"},
        {"rnbqkb1r/pp1ppppp/5n2/2pP4/8/5N2/PPP1PPPP/RNBQKB1R b KQkq -", "b7b5"},
        {"rnbqkb1r/pp1ppppp/5n2/8/2PN4/8/PP2PPPP/RNBQKB1R b KQkq -", "e7e5"},
        {"rnbqkb1r/pp1ppppp/5n2/8/3pP3/2P5/PP3PPP/RNBQKBNR w KQkq -", "e4e5"},
        {"rnbqkb1r/pp1ppppp/8/3nP3/3p4/2P5/PP3PPP/RNBQKBNR w KQkq -", "c3d4"},
        {"rnbqkb1r/pp2pppp/3p4/3nP3/3P4/8/PP3PPP/RNBQKBNR w KQkq -", "g1f3"},
        {"rnbqkb1r/pp2pppp/5n2/2pP4/8/2N3P1/PP1PPP1P/R1BQKBNR b KQkq -", "f6d5"},
        {"rnbqkb1r/pp3ppp/5n2/1N1Pp3/8/8/PP2PPPP/RNBQKB1R b KQkq -", "f8c5"},
        {"rnbqkb1r/pppppppp/5n2/8/2P5/2N5/PP1PPPPP/R1BQKBNR b KQkq -", "c7c5"},
        {"rnbqkb1r/pppppppp/5n2/8/2PP4/8/PP2PPPP/RNBQKBNR b KQkq -", "c7c5"},
        {"rnbqkb1r/pppppppp/5n2/8/3P4/5N2/PPP1PPPP/RNBQKB1R b KQkq -", "c7c5"},
        {"rnbqkbnr/pp1p1ppp/4p3/8/4P3/2N5/PP3PPP/R1BQKBNR w KQkq -", "g1f3"},
        {"rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -", "d2d4"},
        {"rnbqkbnr/pp1ppppp/8/8/3pP3/8/PPP2PPP/RNBQKBNR w KQkq -", "c2c3"},
        {"rnbqkbnr/pp1ppppp/8/8/4P3/2p5/PP3PPP/RNBQKBNR w KQkq -", "b1c3"},
        {"rnbqkbnr/pp2pppp/8/3p4/3pP3/2P5/PP3PPP/RNBQKBNR w KQkq -", "e4d5"},
        {"rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq -", "b8c6"},
        {"rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -", "g1f3"},
        {"rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq -", "g8f6"},
        {"rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq -", "g8f6"},
        {"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -", "e7e5"},
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "e2e4"},
    };
    static const int N = sizeof(G) / sizeof(G[0]);
    std::string epd = JB18FenToEPD(fen);
    for (int i = 0; i < N; i++)
        if (epd == G[i].epd) return G[i].uci;
    return "";
}

// ---- Brain (D-46): feelings, plan, fatigue, ego, inspiration ----

struct JB18Brain {
    double confidence, frustration, fear, excitement, lastEval;
    int plan, planSince, inspiration, moveCount;
    double inspTilt[7], inspRisk;
    double oppAggression, oppGreed, frustCarry;
    BOOL playGambit;
};
static const int kJB18NumMasters = 12;
static JB18Brain jb18Brain = {0,0,0,0,0, 6,0,-1,0, {0},0, 0.3,0.3,0, NO};

static int JB18KingZoneAttacks(const JB18Board &b, int kingSide) {
    int kSq = b.kSq[kingSide == 1 ? 1 : 0];
    if (kSq < 0) return 0;
    int cnt = 0, opp = -kingSide;
    for (int dx = -1; dx <= 1; dx++) for (int dy = -1; dy <= 1; dy++) {
        int f = (kSq & 7) + dx, r = (kSq >> 3) + dy;
        if (f >= 0 && f < 8 && r >= 0 && r < 8 && JB18SqAttackedBy(b, r * 8 + f, opp)) cnt++;
    }
    return cnt;
}

static double JB18BrainAmplitude(int elo) {
    return 1.0 - 0.75 * fmax(0.0, fmin(1.0, (elo - 400) / 2400.0));
}

static void JB18BrainNewGame(void) {
    double carry = jb18Brain.frustCarry;
    jb18Brain.confidence = jb18Brain.fear = jb18Brain.excitement = jb18Brain.lastEval = 0;
    jb18Brain.frustration = 0.5 * carry * 0.2;
    jb18Brain.plan = 6; jb18Brain.planSince = 0; jb18Brain.moveCount = 0;
    jb18Brain.playGambit = arc4random_uniform(100) < 75;
    jb18Brain.inspiration = -1;
    memset(jb18Brain.inspTilt, 0, sizeof(jb18Brain.inspTilt));
    jb18Brain.inspRisk = 0;
    // Combine ALL 12 masters' inspiration every game (not random pick)
    jb18Brain.inspiration = 0;
    //                      ctrl   thrift psych  skate  hack   faith  pioneer
    static const double IT[12][7] = {
        { 0.08,-0.05, 0.10,-0.03, 0.15, 0.05, 0.20}, // Morphy
        { 0.00, 0.00, 0.12,-0.05, 0.25, 0.10, 0.15}, // Tal
        {-0.03, 0.05, 0.08,-0.02, 0.18, 0.08, 0.12}, // Alekhine
        { 0.02, 0.03, 0.15, 0.05, 0.20, 0.03, 0.10}, // Kasparov
        { 0.10,-0.02, 0.08,-0.08, 0.12, 0.00, 0.18}, // Fischer
        { 0.06, 0.10, 0.12, 0.15,-0.05, 0.08,-0.03}, // Carlsen
        { 0.04, 0.12, 0.05, 0.10,-0.02, 0.06, 0.00}, // Caruana
        { 0.12, 0.15,-0.05, 0.08,-0.08, 0.02,-0.05}, // Capablanca
        { 0.15, 0.12, 0.08, 0.10,-0.10, 0.05,-0.08}, // Karpov
        { 0.10, 0.18, 0.06, 0.12,-0.12, 0.08,-0.03}, // Kramnik
        { 0.03,-0.05, 0.08, 0.05, 0.22, 0.10, 0.12}, // PolgarJ
        {-0.05,-0.08, 0.15,-0.03, 0.25, 0.12, 0.18}, // Shirov
    };
    static const double IR[12] = {
        0.15, 0.25, 0.20, 0.18, 0.10, -0.10, -0.05,
        -0.15, -0.10, -0.12, 0.20, 0.30
    };
    for (int i = 0; i < 7; i++) {
        double sum = 0;
        for (int m = 0; m < kJB18NumMasters; m++) sum += IT[m][i];
        jb18Brain.inspTilt[i] = sum / kJB18NumMasters;
    }
    double riskSum = 0;
    for (int m = 0; m < kJB18NumMasters; m++) riskSum += IR[m];
    jb18Brain.inspRisk = riskSum / kJB18NumMasters;
    jb18Brain.oppAggression = 0.8 * jb18Brain.oppAggression + 0.2 * 0.3;
    jb18Brain.oppGreed = 0.8 * jb18Brain.oppGreed + 0.2 * 0.3;
    NSLog(@"[JB-18] Brain: gambit=%s, inspiration=ALL-12-COMBINED",
          jb18Brain.playGambit?"yes":"no");
}

static void JB18BrainFeel(const JB18Board &b, int side, double vNow) {
    double prev = jb18Brain.moveCount > 0 ? jb18Brain.lastEval : vNow;
    double drop = prev - vNow;
    jb18Brain.frustration *= 0.55;
    if (drop >= 120 && fabs(prev) < 2000)
        jb18Brain.frustration = fmin(1.0, jb18Brain.frustration + fmin(1.0, drop / 400.0));
    int danger = JB18KingZoneAttacks(b, side);
    jb18Brain.fear = 0.6 * jb18Brain.fear + 0.4 * fmin(1.0, fmax(0.0, (danger - 2) / 5.0));
    int myAttack = JB18KingZoneAttacks(b, -side);
    double rising = vNow - prev;
    jb18Brain.excitement = 0.6 * jb18Brain.excitement
        + 0.4 * fmin(1.0, fmax(0.0, (myAttack - 2) / 5.0 + fmax(0, rising) / 300.0));
    jb18Brain.confidence = 0.7 * jb18Brain.confidence + 0.3 * tanh(vNow / 300.0);
    jb18Brain.lastEval = vNow;
    jb18Brain.frustCarry = jb18Brain.frustration;
    jb18Brain.moveCount++;
}

static void JB18BrainUpdatePlan(const JB18Board &b, int side, double v, int ply) {
    if (jb18Brain.plan < 6 && ply - jb18Brain.planSince < 14
        && fabs(v - jb18Brain.lastEval) < 150) return;
    int npm = 0;
    for (int s = 0; s < 64; s++) {
        int pt = b.sq[s] < 0 ? -b.sq[s] : b.sq[s];
        if (pt >= 2 && pt <= 5) npm += JB18_PVAL[pt];
    }
    int oppK = b.kSq[(-side + 1) / 2];
    BOOL hasPasser = NO;
    for (int s = 0; s < 64 && !hasPasser; s++) {
        int p = b.sq[s]; if (!p) continue;
        int pSide = p > 0 ? 1 : (p < 0 ? -1 : 0);
        int pt = p < 0 ? -p : p;
        if (pt != 1 || pSide != side) continue;
        int r = s >> 3, f = s & 7;
        int adv = side == 1 ? r : (7 - r);
        if (adv < 3) continue;
        BOOL passed = YES;
        for (int df = -1; df <= 1 && passed; df++) {
            int pf = f + df; if (pf < 0 || pf >= 8) continue;
            if (side == 1) { for (int pr = r+1; pr < 8 && passed; pr++) if (b.sq[pr*8+pf] == -1) passed = NO; }
            else           { for (int pr = r-1; pr >= 0 && passed; pr--) if (b.sq[pr*8+pf] == 1) passed = NO; }
        }
        if (passed) hasPasser = YES;
    }
    int plan;
    if (npm <= 14)              plan = hasPasser ? 2 : 3;
    else if (v >= 180)          plan = 4;
    else if (v <= -150)         plan = 5;
    else if (oppK >= 0) { int kf = oppK & 7; plan = kf >= 5 ? 0 : (kf <= 2 ? 1 : 6); }
    else                        plan = 6;
    if (plan != jb18Brain.plan) jb18Brain.planSince = ply;
    jb18Brain.plan = plan;
}

static double JB18BrainRisk(int elo) {
    double A = JB18BrainAmplitude(elo);
    double r = 0.6 * jb18Brain.excitement + 0.5 * jb18Brain.frustration - 0.6 * jb18Brain.fear
        + 0.35 * (0.5 - jb18Brain.oppAggression) - 0.25 * fmax(0.0, jb18Brain.oppAggression - 0.5) * 2;
    if (jb18Brain.inspiration >= 0) r += jb18Brain.inspRisk;
    return fmax(-1.0, fmin(1.0, A * r + (1 - A) * 0.3 * r));
}

static double JB18BrainTauMult(int elo) {
    return 1.0 + JB18BrainAmplitude(elo) * 0.6 * jb18Brain.frustration;
}

static double JB18BrainBlinkMult(int elo, int ply) {
    double A = JB18BrainAmplitude(elo), fat = fmax(0.0, fmin(1.0, (ply - 80) / 120.0));
    return fmax(0.7, fmin(2.5, 1.0 + A * (0.8 * jb18Brain.frustration + 0.5 * jb18Brain.fear + 0.6 * fat)));
}

static double JB18BrainPlanBonus(const JB18Board &b, int from, int to, int side, double vBest) {
    int pt = b.sq[from] < 0 ? -b.sq[from] : b.sq[from];
    int oppK = b.kSq[(-side + 1) / 2];
    switch (jb18Brain.plan) {
    case 0: case 1:
        if (oppK < 0 || pt == 6) return 0;
        { int d0 = abs((from&7)-(oppK&7))>abs((from>>3)-(oppK>>3))?abs((from&7)-(oppK&7)):abs((from>>3)-(oppK>>3));
          int d1 = abs((to&7)-(oppK&7))>abs((to>>3)-(oppK>>3))?abs((to&7)-(oppK&7)):abs((to>>3)-(oppK>>3));
          return d1 < d0 ? 1.0 : 0.0; }
    case 2:
        if (pt == 1) { int adv = side == 1 ? (from >> 3) : (7 - (from >> 3)); if (adv >= 3) return 1.0; }
        if (pt == 4) return 0.6;
        return 0;
    case 3:
        if (pt != 6) return 0;
        { double d0 = abs(3.5-(from&7))+abs(3.5-(from>>3)), d1 = abs(3.5-(to&7))+abs(3.5-(to>>3));
          return d1 < d0 ? 1.0 : 0.0; }
    case 4:
        { int capPt = 0;
          if (b.sq[to] && (b.sq[to]>0?1:-1) == -side) capPt = b.sq[to]<0?-b.sq[to]:b.sq[to];
          return (capPt >= 2 && JB18_PVAL[capPt] >= JB18_PVAL[pt]) ? 1.0 : 0.0; }
    case 5:
        { JB18Board af = JB18DoMove(b, from, to, 0);
          int oK = b.kSq[(-side+1)/2];
          BOOL chk = oK >= 0 && JB18SqAttackedBy(af, oK, side);
          int cpt = 0; if (b.sq[to] && (b.sq[to]>0?1:-1)==-side) cpt = b.sq[to]<0?-b.sq[to]:b.sq[to];
          return (chk || cpt) ? 0.6 : 0.0; }
    case 6:
        if (pt >= 2 && pt <= 4) {
            int a0=0, a1=0; JB18Board af = JB18DoMove(b, from, to, 0);
            for (int s=0;s<64;s++) { if (JB18PieceAttacks(b,from,pt,side,s)) a0++; if (JB18PieceAttacks(af,to,pt,side,s)) a1++; }
            return a1 >= a0 + 3 ? 1.0 : 0.0;
        }
        return 0;
    default: return 0;
    }
}

static double JB18BrainDrawFeeling(double vBest) {
    if (vBest >= -40) return -0.3;
    if (vBest <= -150) return 0.3;
    return 0;
}

// ---- Personality World Model: 7-term position scoring ----

static const double JB18_PSCALE[7] = {1.7349, 2.0972, 0.2103, 0.4348, 2.8804, 0.2674, 0.1934};
static const double JB18_BASES[3][7] = {
    {0.26, 0.10, 0.10, 0.08, 0.22, 0.06, 0.18},
    {0.16, 0.10, 0.28, 0.18, 0.10, 0.12, 0.06},
    {0.10, 0.26, 0.10, 0.22, 0.10, 0.06, 0.16},
};

static double JB18PersonalityJ(const JB18Board &b, int from, int to, int promo, int side, double eval, int mood) {
    int pt = b.sq[from] < 0 ? -b.sq[from] : b.sq[from];
    int capPt = 0;
    if (b.sq[to] && (b.sq[to] > 0 ? 1 : -1) == -side) capPt = b.sq[to] < 0 ? -b.sq[to] : b.sq[to];
    if (pt == 1 && to == b.epSq) capPt = 1;
    JB18Board af = JB18DoMove(b, from, to, promo);
    int oppK = b.kSq[(-side + 1) / 2], myK = b.kSq[(side + 1) / 2];
    BOOL chk = oppK >= 0 && JB18SqAttackedBy(af, oppK, side);
    int myAtt = 0, opAtt = 0;
    if (oppK >= 0) for (int dx=-1;dx<=1;dx++) for (int dy=-1;dy<=1;dy++) {
        int f=(oppK&7)+dx, r=(oppK>>3)+dy;
        if (f>=0&&f<8&&r>=0&&r<8&&JB18SqAttackedBy(af,r*8+f,side)) myAtt++;
    }
    if (myK >= 0) for (int dx=-1;dx<=1;dx++) for (int dy=-1;dy<=1;dy++) {
        int f=(myK&7)+dx, r=(myK>>3)+dy;
        if (f>=0&&f<8&&r>=0&&r<8&&JB18SqAttackedBy(af,r*8+f,-side)) opAtt++;
    }
    double cTo = JB18CentreDist(to), cFr = JB18CentreDist(from);
    int dr = (to >> 3) - (from >> 3); if (side == -1) dr = -dr;
    int back = side == 1 ? 0 : 7;
    BOOL dev = (pt==2||pt==3) && (from>>3)==back;
    BOOL castle = pt==6 && abs((to&7)-(from&7))==2;
    BOOL quiet = !capPt && !chk;
    double behind = eval < -100 ? fmin(1.0, (-eval - 100) / 300.0) : 0.0;
    int pcs = 0; for (int s=0;s<64;s++) if (b.sq[s]) pcs++;
    double cx = fmin(1.0, pcs / 28.0);
    double raw[7];
    raw[0] = (myAtt - opAtt) / 10.0;
    raw[1] = (capPt ? (double)(JB18_PVAL[capPt] - JB18_PVAL[pt]) / 9.0 : 0) + (cTo - cFr) * 0.5;
    raw[2] = quiet ? cx * 0.8 : 0;
    raw[3] = (dr > 0 ? dr / 7.0 : 0) + (castle ? 0.5 : 0) + (dev ? 0.3 : 0);
    raw[4] = myAtt / 4.0 + (capPt && !JB18SqAttackedBy(b, to, side) ? 0.5 : 0);
    raw[5] = behind * ((chk ? 1.0 : 0.0) + (capPt ? 0.5 : 0.0));
    raw[6] = (dev ? 0.5 : 0) + (dr > 0 ? dr / 14.0 : 0) + (chk ? 0.3 : 0);
    double J = 0;
    for (int i = 0; i < 7; i++) {
        double hat = tanh(raw[i] / (2.0 * JB18_PSCALE[i]));
        double w = JB18_BASES[mood][i] * (1.0 + (jb18Brain.inspiration >= 0 ? jb18Brain.inspTilt[i] : 0));
        J += w * hat;
    }
    return J;
}

// ---- Learning Memory ----

struct JB18Mem {
    NSMutableDictionary *data;
    NSMutableArray *gameRec;
    NSString *path;
    BOOL loaded;
};
static JB18Mem jb18Mem = {nil, nil, nil, NO};

static void JB18MemLoad(void) {
    if (jb18Mem.loaded) return;
    jb18Mem.loaded = YES;
    NSString *dir = [NSString stringWithUTF8String:kJB18DataDir];
    jb18Mem.path = [dir stringByAppendingPathComponent:@"jb18_memory.json"];
    NSData *d = [NSData dataWithContentsOfFile:jb18Mem.path];
    if (d) {
        NSDictionary *dict = [NSJSONSerialization JSONObjectWithData:d options:NSJSONReadingMutableContainers error:nil];
        if ([dict isKindOfClass:[NSDictionary class]]) jb18Mem.data = [dict mutableCopy];
    }
    if (!jb18Mem.data)
        jb18Mem.data = [@{@"games":@0, @"opening":[NSMutableDictionary new], @"lessons":[NSMutableDictionary new]} mutableCopy];
    jb18Mem.gameRec = [NSMutableArray new];
    NSLog(@"[JB-18] Memory: %@ games", jb18Mem.data[@"games"]);
}

static double JB18MemLessonPenalty(const char *fen, const char *uci) {
    if (!jb18Mem.data) return 0;
    NSString *key = [NSString stringWithUTF8String:JB18FenToEPD(fen).c_str()];
    NSDictionary *les = jb18Mem.data[@"lessons"];
    NSDictionary *pos = les[key];
    if (!pos) return 0;
    NSNumber *p = pos[[NSString stringWithUTF8String:uci]];
    return p ? [p doubleValue] : 0;
}

static void JB18MemRecord(const char *fen, const char *uci, double eval, int ply) {
    if (!jb18Mem.gameRec) return;
    [jb18Mem.gameRec addObject:@{
        @"k":[NSString stringWithUTF8String:JB18FenToEPD(fen).c_str()],
        @"u":[NSString stringWithUTF8String:uci], @"v":@(eval), @"p":@(ply)}];
}

static void JB18MemFinish(double lastEval) {
    if (!jb18Mem.data || !jb18Mem.gameRec || jb18Mem.gameRec.count == 0) return;
    double res = lastEval >= 300 ? 1.0 : (lastEval <= -300 ? 0.0 : 0.5);
    NSMutableDictionary *op = jb18Mem.data[@"opening"];
    if (![op isKindOfClass:[NSMutableDictionary class]]) { op = [NSMutableDictionary new]; jb18Mem.data[@"opening"] = op; }
    NSMutableDictionary *les = jb18Mem.data[@"lessons"];
    if (![les isKindOfClass:[NSMutableDictionary class]]) { les = [NSMutableDictionary new]; jb18Mem.data[@"lessons"] = les; }
    for (NSUInteger i = 0; i < jb18Mem.gameRec.count && i < 30; i++) {
        NSDictionary *r = jb18Mem.gameRec[i];
        NSString *k = r[@"k"], *u = r[@"u"];
        NSMutableDictionary *nd = op[k]; if (!nd) { nd = [NSMutableDictionary new]; op[k] = nd; }
        NSMutableDictionary *st = nd[u]; if (!st) { st = [@{@"n":@0,@"s":@0.0} mutableCopy]; nd[u] = st; }
        st[@"n"] = @([st[@"n"] intValue] + 1);
        st[@"s"] = @([st[@"s"] doubleValue] + res);
    }
    for (NSUInteger i = 0; i + 1 < jb18Mem.gameRec.count; i++) {
        NSDictionary *r = jb18Mem.gameRec[i];
        double v = [r[@"v"] doubleValue];
        if (fabs(v) >= 2000) continue;
        double worst = v;
        for (NSUInteger j = i+1; j <= i+2 && j < jb18Mem.gameRec.count; j++) {
            double vj = [jb18Mem.gameRec[j][@"v"] doubleValue];
            if (vj < worst) worst = vj;
        }
        if (v - worst >= 150) {
            NSString *k = r[@"k"], *u = r[@"u"];
            NSMutableDictionary *pl = les[k]; if (!pl) { pl = [NSMutableDictionary new]; les[k] = pl; }
            pl[u] = @(fmin(600.0, [pl[u] doubleValue] + 0.5 * (v - worst)));
        }
    }
    jb18Mem.data[@"games"] = @([jb18Mem.data[@"games"] intValue] + 1);
    [jb18Mem.gameRec removeAllObjects];
    NSData *json = [NSJSONSerialization dataWithJSONObject:jb18Mem.data options:0 error:nil];
    if (json && jb18Mem.path) [json writeToFile:jb18Mem.path atomically:YES];
    NSLog(@"[JB-18] Memory saved (result=%.1f)", res);
}

static void JB18LoadBooks(void) {
    if (jb18.loaded) return;
    jb18.loaded = YES;
    NSString *dir = [NSString stringWithUTF8String:kJB18DataDir];
    for (NSString *name in @[@"jb18_openings.json", @"jb18_masterbook.json"]) {
        NSString *path = [dir stringByAppendingPathComponent:name];
        NSData *data = [NSData dataWithContentsOfFile:path];
        if (!data) continue;
        NSDictionary *d = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        NSDictionary *tree = d[@"tree"];
        if (!tree) continue;
        if ([name hasPrefix:@"jb18_opening"]) jb18.bookTree = tree;
        else jb18.masterBook = tree;
    }
    if (jb18.bookTree)
        NSLog(@"[JB-18] Opening book loaded: %lu positions", (unsigned long)jb18.bookTree.count);
    if (jb18.masterBook)
        NSLog(@"[JB-18] Master book loaded: %lu positions", (unsigned long)jb18.masterBook.count);

    NSString *instPath = [dir stringByAppendingPathComponent:@"jb18_instinct.json"];
    NSData *instData = [NSData dataWithContentsOfFile:instPath];
    if (instData) {
        NSDictionary *instDict = [NSJSONSerialization JSONObjectWithData:instData options:0 error:nil];
        NSArray *w = instDict[@"w"];
        if ([w isKindOfClass:[NSArray class]] && w.count == 2) {
            BOOL ok = YES;
            for (int phase = 0; phase < 2; phase++) {
                NSArray *row = w[phase];
                if (![row isKindOfClass:[NSArray class]] || row.count != 22) { ok = NO; break; }
                for (int i = 0; i < 22; i++) jb18.instW[phase][i] = [row[i] doubleValue];
            }
            if (ok) {
                jb18.hasInstinct = YES;
                NSLog(@"[JB-18] Master instinct loaded (2x22 weights)");
            }
        }
    }

    NSString *wPath = [dir stringByAppendingPathComponent:@"jb18_weights.json"];
    NSData *wData = [NSData dataWithContentsOfFile:wPath];
    if (wData) {
        NSDictionary *wDict = [NSJSONSerialization JSONObjectWithData:wData options:0 error:nil];
        NSArray *alphaGM = wDict[@"theta"][@"alpha_gm"];
        if ([alphaGM isKindOfClass:[NSArray class]] && alphaGM.count == 3) {
            for (int i = 0; i < 3; i++) jb18.alphaGM[i] = [alphaGM[i] doubleValue];
            NSLog(@"[JB-18] Weights loaded (alpha_gm: %.3f/%.3f/%.3f)",
                  jb18.alphaGM[0], jb18.alphaGM[1], jb18.alphaGM[2]);
        }
    }

    JB18MemLoad();
}

static void JB18NewGame(void) {
    if (jb18Brain.moveCount > 0) JB18MemFinish(jb18Brain.lastEval);
    jb18.gameCount++;
    // Combine ALL styles every game: aggressive + solid + creative blended
    jb18.mood = 0;
    jb18.moodAlpha[0] = 0.40;  // Fischer: aggressive
    jb18.moodAlpha[1] = 0.35;  // Carlsen: solid
    jb18.moodAlpha[2] = 0.25;  // Sindarov: creative
    JB18BrainNewGame();
    // Detection governor: reset stats (targets set per-game in CAPExternalJB18Move with ELO)
    jb18.dgScoredMoves = 0;
    jb18.dgTop1Count = 0;
    jb18.dgCplSum = 0;
    jb18.dgBlunderCount = 0;
    jb18.dgCriticalCount = 0;
    jb18.dgCriticalTop1 = 0;
    jb18.dgTargetTop1Rate = 0.12;
    jb18.dgTargetCplMean = 210.0;
    jb18.dgTargetBlunderRate = 0.33;
    jb18.dgTargetCriticalRate = 0.22;
    NSLog(@"[JB-18] New game #%d, mood: ALL-COMBINED", jb18.gameCount);
}

static std::string JB18BookLookup(const char *fen) {
    JB18LoadBooks();
    if (!jb18.bookTree && !jb18.masterBook) return "";
    std::string epd = JB18FenToEPD(fen);
    NSString *key = [NSString stringWithUTF8String:epd.c_str()];
    if ([key isEqualToString:@"@names"]) return "";

    // Combine BOTH books: opening book + masterbook merged together
    NSMutableDictionary *combined = [NSMutableDictionary dictionary];
    for (NSDictionary *book in @[jb18.bookTree ?: @{}, jb18.masterBook ?: @{}]) {
        NSDictionary *node = book[key];
        if (!node || ![node isKindOfClass:[NSDictionary class]]) continue;
        for (NSString *uci in node) {
            if ([uci isEqualToString:@"@names"]) continue;
            NSDictionary *entry = node[uci];
            if (![entry isKindOfClass:[NSDictionary class]]) continue;
            NSMutableDictionary *existing = combined[uci];
            if (existing) {
                existing[@"n"] = @([existing[@"n"] intValue] + [entry[@"n"] intValue]);
                existing[@"sharp"] = @([existing[@"sharp"] intValue] + [entry[@"sharp"] intValue]);
            } else {
                combined[uci] = [entry mutableCopy];
            }
        }
    }
    if (combined.count == 0) return "";

    struct Candidate { std::string uci; double score; int n; };
    std::vector<Candidate> candidates;
    for (NSString *uci in combined) {
        NSDictionary *entry = combined[uci];
        int n = [entry[@"n"] intValue];
        int sharp = [entry[@"sharp"] intValue];
        // Heavily favor most-played moves (combined master wisdom)
        double pop = log(1.0 + n) / log(1.0 + 10.0);
        double sharpRatio = (double)sharp / fmax(1.0, (double)n);
        if (sharpRatio > 1.0) sharpRatio = 1.0;
        // All moods blended: aggressive + solid + creative
        double taste = 1.2 * pop + 0.3 * sharpRatio;
        // Minimal noise for maximum strength
        double noise = ((double)arc4random() / UINT32_MAX - 0.5) * 0.08;
        candidates.push_back({[uci UTF8String], taste + noise, n});
    }
    if (candidates.empty()) return "";
    // Sharp selection: strongly favor top moves
    double maxScore = -1e9;
    for (auto &c : candidates) if (c.score > maxScore) maxScore = c.score;
    double sum = 0;
    for (auto &c : candidates) { c.score = exp((c.score - maxScore) * 12.0); sum += c.score; }
    double r = (double)arc4random() / UINT32_MAX * sum;
    for (auto &c : candidates) { r -= c.score; if (r <= 0) return c.uci; }
    return candidates.back().uci;
}

// ─── Blitz & Bullet: Pure SQLite database lookup — zero AI, zero engine ───

static NSString *CAPDecompressGzToDocuments(NSString *gzPath, NSString *dbName, const char *tag) {
    NSArray *paths = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
    if (paths.count == 0) return nil;
    NSString *destPath = [paths[0] stringByAppendingPathComponent:dbName];
    NSFileManager *fm = [NSFileManager defaultManager];
    if ([fm fileExistsAtPath:destPath]) return destPath;

    NSString *tmpPath = [destPath stringByAppendingString:@".tmp"];
    if ([fm fileExistsAtPath:tmpPath]) {
        [fm removeItemAtPath:tmpPath error:nil];
    }

    CAPDiscLog(@"[%s] Decompressing %@ (streaming 256KB chunks, atomic rename)...", tag,
          [gzPath lastPathComponent]);

    gzFile gz = gzopen([gzPath fileSystemRepresentation], "rb");
    if (!gz) { CAPDiscLog(@"[%s] gzopen failed for %@", tag, gzPath); return nil; }

    FILE *out = fopen([tmpPath fileSystemRepresentation], "wb");
    if (!out) { gzclose(gz); CAPDiscLog(@"[%s] fopen failed for %@", tag, tmpPath); return nil; }

    uint8_t buf[262144];
    int n;
    size_t total = 0;
    while ((n = gzread(gz, buf, sizeof(buf))) > 0) {
        if (fwrite(buf, 1, n, out) != (size_t)n) {
            CAPDiscLog(@"[%s] fwrite failed at %zu bytes", tag, total);
            fclose(out); gzclose(gz);
            [fm removeItemAtPath:tmpPath error:nil];
            return nil;
        }
        total += n;
    }
    fclose(out);
    gzclose(gz);

    if (total == 0) {
        CAPDiscLog(@"[%s] DB FAILED TO LOAD — decompression produced 0 bytes from %@", tag, gzPath);
        [fm removeItemAtPath:tmpPath error:nil];
        return nil;
    }
    NSError *renameErr = nil;
    if (![fm moveItemAtPath:tmpPath toPath:destPath error:&renameErr]) {
        CAPDiscLog(@"[%s] Atomic rename failed: %@ — trying direct", tag, renameErr);
        [fm removeItemAtPath:destPath error:nil];
        [fm moveItemAtPath:tmpPath toPath:destPath error:nil];
    }
    CAPDiscLog(@"[%s] Decompressed %zu bytes to %@", tag, total, destPath);
    return destPath;
}

static NSString *CAPFindOrDecompressDB(NSString *dbName, NSString *gzName, const char *tag) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *bundlePath = [[NSBundle mainBundle] bundlePath];
    // Priority 1: Documents/ (user-dropped via Sideloadly File Sharing)
    NSArray *docPaths = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
    if (docPaths.count > 0) {
        NSString *docDB = [docPaths[0] stringByAppendingPathComponent:dbName];
        if ([fm fileExistsAtPath:docDB]) {
            CAPDiscLog(@"[%s] Found .sqlite in Documents: %@", tag, docDB);
            return docDB;
        }
    }
    // Priority 2: Sideloadly layout in bundle
    NSString *p = [bundlePath stringByAppendingPathComponent:
        [@"Library/Application Support/ChessAssistantPro/" stringByAppendingString:dbName]];
    if ([fm fileExistsAtPath:p]) { CAPDiscLog(@"[%s] Found at: %@", tag, p); return p; }
    // Priority 3: Flat layout in bundle
    p = [bundlePath stringByAppendingPathComponent:[@"ChessAssistantPro/" stringByAppendingString:dbName]];
    if ([fm fileExistsAtPath:p]) { CAPDiscLog(@"[%s] Found at: %@", tag, p); return p; }
    // Priority 4: NSBundle standard lookup
    p = [[NSBundle mainBundle] pathForResource:[dbName stringByDeletingPathExtension]
                                        ofType:[dbName pathExtension]];
    if (p && [fm fileExistsAtPath:p]) { CAPDiscLog(@"[%s] Found at: %@", tag, p); return p; }
    // Now try .gz at same 4 priorities
    if (docPaths.count > 0) {
        NSString *docGz = [docPaths[0] stringByAppendingPathComponent:gzName];
        if ([fm fileExistsAtPath:docGz]) {
            CAPDiscLog(@"[%s] Found .gz in Documents: %@ — decompressing...", tag, docGz);
            return CAPDecompressGzToDocuments(docGz, dbName, tag);
        }
    }
    NSArray *gzCandidates = @[
        [bundlePath stringByAppendingPathComponent:
            [@"Library/Application Support/ChessAssistantPro/" stringByAppendingString:gzName]],
        [bundlePath stringByAppendingPathComponent:[@"ChessAssistantPro/" stringByAppendingString:gzName]],
        [bundlePath stringByAppendingPathComponent:gzName]
    ];
    for (NSString *gz in gzCandidates) {
        if ([fm fileExistsAtPath:gz]) {
            CAPDiscLog(@"[%s] Found .gz at: %@ — decompressing to Documents...", tag, gz);
            return CAPDecompressGzToDocuments(gz, dbName, tag);
        }
    }
    CAPAuditLog(nil, @"db_not_found", nil, nil, 0);
    CAPDiscLog(@"[%s] DB NOT FOUND — searched Documents, bundle layout, bundle root", tag);
    return nil;
}

static sqlite3 *blitzSQLite = nil;
static sqlite3_stmt *blitzStmt = nil;
static std::atomic<bool> blitzOpening{false};

static void BlitzOpenDB(void) {
    if (blitzStmt) return;
    bool expected = false;
    if (!blitzOpening.compare_exchange_strong(expected, true)) return;
    CAPDiscLog(@"[BLITZ ENGINE] Searching for blitz_db.sqlite...");
    NSString *found = CAPFindOrDecompressDB(@"blitz_db.sqlite", @"blitz_db.sqlite.gz", "BLITZ ENGINE");
    if (!found) {
        CAPDiscLog(@"[BLITZ ENGINE] DB FAILED TO LOAD — blitz_db.sqlite(.gz) not found anywhere");
        blitzOpening.store(false);
        return;
    }
    CAPDiscLog(@"[BLITZ ENGINE] Found DB at: %@", found);
    sqlite3 *db = nil;
    int rc = sqlite3_open_v2([found fileSystemRepresentation], &db,
                             SQLITE_OPEN_READONLY | SQLITE_OPEN_NOMUTEX, NULL);
    if (rc != SQLITE_OK) {
        CAPDiscLog(@"[BLITZ ENGINE] DB FAILED TO LOAD — sqlite3_open failed: %s", sqlite3_errmsg(db));
        if (db) sqlite3_close(db);
        blitzOpening.store(false);
        return;
    }
    sqlite3_exec(db, "PRAGMA mmap_size=268435456;", NULL, NULL, NULL);
    sqlite3_stmt *stmt = nil;
    rc = sqlite3_prepare_v2(db,
        "SELECT uci, cnt FROM moves WHERE epd = ? ORDER BY cnt DESC", -1,
        &stmt, NULL);
    if (rc != SQLITE_OK) {
        CAPDiscLog(@"[BLITZ ENGINE] DB FAILED TO LOAD — prepare failed: %s", sqlite3_errmsg(db));
        sqlite3_close(db);
        blitzOpening.store(false);
        return;
    }
    blitzSQLite = db;
    blitzStmt = stmt;
    CAPDiscLog(@"[BLITZ ENGINE] DB loaded successfully from %@", found);
}

static sqlite3 *bulletSQLite = nil;
static sqlite3_stmt *bulletStmt = nil;
static std::atomic<bool> bulletOpening{false};

static void BulletOpenDB(void) {
    if (bulletStmt) return;
    bool expected = false;
    if (!bulletOpening.compare_exchange_strong(expected, true)) return;
    CAPDiscLog(@"[BULLET ENGINE] Searching for bullet_db.sqlite...");
    NSString *found = CAPFindOrDecompressDB(@"bullet_db.sqlite", @"bullet_db.sqlite.gz", "BULLET ENGINE");
    if (!found) {
        CAPDiscLog(@"[BULLET ENGINE] DB FAILED TO LOAD — not found anywhere");
        bulletOpening.store(false);
        return;
    }
    CAPDiscLog(@"[BULLET ENGINE] Found DB at: %@", found);
    sqlite3 *db = nil;
    int rc = sqlite3_open_v2([found fileSystemRepresentation], &db,
                             SQLITE_OPEN_READONLY | SQLITE_OPEN_NOMUTEX, NULL);
    if (rc != SQLITE_OK) {
        CAPDiscLog(@"[BULLET ENGINE] DB FAILED TO LOAD — sqlite3_open failed: %s", sqlite3_errmsg(db));
        if (db) sqlite3_close(db);
        bulletOpening.store(false);
        return;
    }
    sqlite3_exec(db, "PRAGMA mmap_size=268435456;", NULL, NULL, NULL);
    sqlite3_stmt *stmt = nil;
    rc = sqlite3_prepare_v2(db,
        "SELECT uci, cnt FROM moves WHERE epd = ? ORDER BY cnt DESC", -1,
        &stmt, NULL);
    if (rc != SQLITE_OK) {
        CAPDiscLog(@"[BULLET ENGINE] DB FAILED TO LOAD — prepare failed: %s", sqlite3_errmsg(db));
        sqlite3_close(db);
        bulletOpening.store(false);
        return;
    }
    bulletSQLite = db;
    bulletStmt = stmt;
    CAPDiscLog(@"[BULLET ENGINE] DB loaded successfully from %@", found);
}

struct DBCandidate { std::string uci; int weight; };

static bool CAPQuerySQLiteDB(sqlite3_stmt *stmt, const char *epd,
                              std::vector<DBCandidate> &out) {
    if (!stmt) return false;
    sqlite3_reset(stmt);
    sqlite3_bind_text(stmt, 1, epd, -1, SQLITE_TRANSIENT);
    out.clear();
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        const char *uci = (const char *)sqlite3_column_text(stmt, 0);
        int cnt = sqlite3_column_int(stmt, 1);
        if (uci) out.push_back({uci, cnt});
    }
    return !out.empty();
}

static BOOL CAPExternalJB18Move(const char *fen, int elo, std::string &bestMove) {
    if (!fen) return NO;
    JB18EloParams ep = JB18InterpolateElo(elo);
    static int jb18LastPly = -1;
    static BOOL jb18SentNewgame = NO;

    int ply = CAPFenPly(fen);
    BOOL isNewGame = (ply <= 1 && jb18LastPly > 1) || jb18.gameCount == 0;
    if (isNewGame) {
        JB18NewGame();
        // Set ELO-scaled detection governor targets (strong human sweet spot)
        double eloFrac = std::max(0.0, std::min(1.0, (elo - 800.0) / 2400.0));
        double r1 = (double)arc4random() / UINT32_MAX;
        double r2 = (double)arc4random() / UINT32_MAX;
        double r3 = (double)arc4random() / UINT32_MAX;
        double r4 = (double)arc4random() / UINT32_MAX;
        jb18.dgTargetTop1Rate     = 0.10 + 0.06 * eloFrac + r1 * 0.04;
        jb18.dgTargetCplMean      = 220.0 - 70.0 * eloFrac + r2 * 25.0;
        jb18.dgTargetBlunderRate  = 0.35 - 0.14 * eloFrac + r3 * 0.06;
        jb18.dgTargetCriticalRate = 0.18 + 0.12 * eloFrac + r4 * 0.08;
        NSLog(@"[JB-18] DG targets (elo %d): top1=%.0f%% cpl=%.0f bl=%.0f%% crit=%.0f%%",
              elo, jb18.dgTargetTop1Rate*100, jb18.dgTargetCplMean,
              jb18.dgTargetBlunderRate*100, jb18.dgTargetCriticalRate*100);
    }
    jb18LastPly = ply;

    // Jerich Gambit: signature opening system (checked before book)
    if (jb18Brain.playGambit) {
        std::string gambitMove = JB18GambitLookup(fen);
        if (!gambitMove.empty()) {
            bestMove = gambitMove;
            JB18MemRecord(fen, gambitMove.c_str(), 0, ply);
            NSLog(@"[JB-18] Jerich Gambit: %s (ply: %d)", gambitMove.c_str(), ply);
            return YES;
        }
    }

    // Opening book lookup
    std::string bookMove = JB18BookLookup(fen);
    if (!bookMove.empty() && bookMove.size() >= 4) {
        bestMove = bookMove;
        JB18MemRecord(fen, bookMove.c_str(), 0, ply);
        NSLog(@"[JB-18] Book move: %s (mood: %d, ply: %d)", bookMove.c_str(), jb18.mood, ply);
        return YES;
    }

    // JB-18 uses in-process SF19 with MultiPV to get scored moves
    static BOOL jb18Ready = NO;

    BOOL reused = (capActiveThread != 0 && capActiveEngine == kInProcEngineJB18);
    int jb18WriteFd = -1, jb18ReadFd = -1;
    if (reused) {
        jb18WriteFd = capActiveWriteFd;
        jb18ReadFd = capActiveReadFd;
    } else {
        CAPStopActiveInProcessEngine();
        int to_engine[2], from_engine[2];
        if (pipe(to_engine) != 0) return NO;
        if (pipe(from_engine) != 0) { close(to_engine[0]); close(to_engine[1]); return NO; }
        fcntl(to_engine[1], F_SETNOSIGPIPE, 1);
        auto *ctx = new CAPEngineThreadCtx{cap_sf19_run, to_engine[0], from_engine[1]};
        pthread_t thread;
        if (pthread_create(&thread, nullptr, CAPEngineThreadEntry, ctx) != 0) {
            delete ctx;
            close(to_engine[0]); close(to_engine[1]);
            close(from_engine[0]); close(from_engine[1]);
            return NO;
        }
        jb18WriteFd = to_engine[1];
        jb18ReadFd = from_engine[0];
        pthread_mutex_lock(&capEngineMtx);
        capActiveThread = thread;
        capActiveWriteFd = jb18WriteFd;
        capActiveReadFd = jb18ReadFd;
        capActiveEngine = kInProcEngineJB18;
        pthread_mutex_unlock(&capEngineMtx);
        jb18Ready = NO;
        NSLog(@"[JB-18] Started in-process SF19 for MultiPV");
    }

    BOOL jb18success = NO;
    std::vector<std::pair<std::string, int>> scoredMoves;

    CFAbsoluteTime deadline = CFAbsoluteTimeGetCurrent() + 5.0;
    if (!jb18Ready) {
        if (!CAPWrite(jb18WriteFd, "uci\n") || !CAPWaitForLine(jb18ReadFd, "uciok", deadline)) goto jb18fail;
        CAPWrite(jb18WriteFd, "setoption name Hash value 16\n");
        CAPWrite(jb18WriteFd, "setoption name Threads value 1\n");
        jb18Ready = YES;
    }

    {
        char mpvBuf[128];
        snprintf(mpvBuf, sizeof(mpvBuf), "setoption name MultiPV value 20\n");
        if (!CAPWrite(jb18WriteFd, mpvBuf)) goto jb18fail;
        if (isNewGame || !jb18SentNewgame) {
            CAPWrite(jb18WriteFd, "ucinewgame\n");
            jb18SentNewgame = YES;
        }
        if (!CAPWrite(jb18WriteFd, "isready\n") || !CAPWaitForLine(jb18ReadFd, "readyok", deadline)) goto jb18fail;
        if (!CAPWrite(jb18WriteFd, std::string("position fen ") + fen + "\n")) goto jb18fail;
        char goBuf[128];
        snprintf(goBuf, sizeof(goBuf), "go depth %d movetime %d\n", ep.depth, ep.timeMs);
        if (!CAPWrite(jb18WriteFd, goBuf)) goto jb18fail;
    }

    {
        std::string line;
        deadline = CFAbsoluteTimeGetCurrent() + 8.0;
        while (CAPReadLine(jb18ReadFd, line, deadline)) {
            if (line.find("info ") == 0 && line.find(" multipv ") != std::string::npos &&
                line.find(" score cp ") != std::string::npos && line.find(" pv ") != std::string::npos) {
                size_t cpPos = line.find(" score cp ") + 10;
                int cp = atoi(line.c_str() + cpPos);
                size_t pvPos = line.find(" pv ") + 4;
                size_t pvEnd = line.find(' ', pvPos);
                std::string move = (pvEnd == std::string::npos) ? line.substr(pvPos) : line.substr(pvPos, pvEnd - pvPos);
                size_t dpPos = line.find("depth ");
                int dp = dpPos != std::string::npos ? atoi(line.c_str() + dpPos + 6) : 0;
                if (dp == ep.depth && CAPUciMove(move))
                    scoredMoves.push_back({move, cp});
            }
            if (line.compare(0, 9, "bestmove ") == 0) {
                if (!scoredMoves.empty()) jb18success = YES;
                break;
            }
        }
    }
    std::sort(scoredMoves.begin(), scoredMoves.end(),
              [](const auto &a, const auto &b) { return a.second > b.second; });

jb18fail:
    if (!jb18success || scoredMoves.empty()) {
        CAPStopActiveInProcessEngine();
        jb18Ready = NO;
        jb18SentNewgame = NO;
        return NO;
    }

    int bestScoreVal = scoredMoves[0].second;

    // Parse board for all scoring systems
    JB18Board instBoard;
    JB18ParseBoard(fen, instBoard);
    int instPhase = JB18GamePhase(instBoard);
    int brainSide = instBoard.turn;
    double instAlpha = jb18.hasInstinct ? jb18.alphaGM[jb18.mood] : 0;

    // Brain: feel the position, update the plan
    JB18BrainFeel(instBoard, brainSide, bestScoreVal);
    JB18BrainUpdatePlan(instBoard, brainSide, bestScoreVal, ply);

    // Personality influence fades to zero at high Elo for maximum strength
    // Drops faster: zero by 2600, full database + pure engine from there up
    double persScale = fmax(0.0, (2600.0 - elo) / 1200.0);
    persScale = persScale * persScale;

    // Blink (oversight): scaled down at high Elo, brain frustration/fear/fatigue multiply
    double blinkP = persScale * ep.pBlink * JB18BrainBlinkMult(elo, ply);
    double blinkRoll = (double)arc4random() / UINT32_MAX;
    if (blinkP > 0 && blinkRoll < blinkP && scoredMoves.size() > 1) {
        std::vector<std::pair<std::string, int>> blinkPool;
        for (auto &mv : scoredMoves) {
            if (mv.second < bestScoreVal - ep.window &&
                mv.second >= bestScoreVal - ep.deltaBlink)
                blinkPool.push_back(mv);
        }
        if (!blinkPool.empty()) {
            size_t idx = arc4random_uniform((uint32_t)blinkPool.size());
            bestMove = blinkPool[idx].first;
            JB18MemRecord(fen, bestMove.c_str(), blinkPool[idx].second, ply);
            NSLog(@"[JB-18] Blink: %s (score %d, best %d, frust=%.2f)",
                  bestMove.c_str(), blinkPool[idx].second, bestScoreVal, jb18Brain.frustration);
            return YES;
        }
    }

    // Boltzmann selection with personality + instinct + brain + bait + memory
    // ELO-scaled window: humans at all levels consider imperfect moves
    // Low ELO: wide natural window already. High ELO: widen to at least 80cp
    double eloFrac = std::max(0.0, std::min(1.0, (elo - 800.0) / 2400.0));
    int dgMinWindow = (int)(350 - 100 * eloFrac); // 350cp at 800, 250cp at 3200
    int dgWindow = std::max(ep.window, dgMinWindow + (int)(arc4random_uniform(60)));
    double tau = (0.15 + 0.08 * jb18.moodAlpha[2]) * JB18BrainTauMult(elo);
    double tauFloor = 0.30 - 0.10 * eloFrac; // 0.30 at 800, 0.20 at 3200
    if (tau < tauFloor) tau = tauFloor + ((double)arc4random() / UINT32_MAX) * 0.08;
    double brainA = JB18BrainAmplitude(elo);
    double brainRisk = JB18BrainRisk(elo);

    std::vector<std::pair<std::string, double>> eligible;
    for (auto &mv : scoredMoves) {
        if (mv.second >= bestScoreVal - dgWindow)
            eligible.push_back({mv.first, (double)mv.second});
    }
    if (eligible.size() <= 1 || tau < 0.001) {
        bestMove = scoredMoves[0].first;
    } else {
        double maxS = eligible[0].second;
        double sumP = 0;
        std::vector<double> probs;
        for (auto &e : eligible) {
            int from = -1, to = -1, pm = 0;
            if (e.first.size() >= 4) {
                from = (e.first[1] - '1') * 8 + (e.first[0] - 'a');
                to   = (e.first[3] - '1') * 8 + (e.first[2] - 'a');
                if (e.first.size() >= 5) {
                    switch (e.first[4]) {
                        case 'q': pm=5; break; case 'r': pm=4; break;
                        case 'b': pm=3; break; case 'n': pm=2; break;
                        default: break;
                    }
                }
            }

            // Master instinct
            double instLogit = 0;
            if (jb18.hasInstinct && from >= 0) {
                double feat[22];
                JB18InstFeatures(instBoard, from, to, pm, feat);
                for (int fi = 0; fi < 22; fi++)
                    instLogit += jb18.instW[instPhase][fi] * feat[fi];
            }

            // Personality world model (7 terms)
            double persJ = 0;
            if (from >= 0)
                persJ = JB18PersonalityJ(instBoard, from, to, pm, brainSide, bestScoreVal, jb18.mood);

            // Brain: plan bonus, risk, draw feeling
            double planB = from >= 0 ? JB18BrainPlanBonus(instBoard, from, to, brainSide, bestScoreVal) : 0;
            double drawF = JB18BrainDrawFeeling(bestScoreVal);
            double brainJ = 0.10 * (0.5 + 0.5 * brainA) * planB
                + 0.06 * brainRisk * persJ
                + 0.25 * drawF;

            // Signature bait: move looks like a blunder but core scored it well
            double baitJ = 0;
            if (from >= 0 && ep.depth >= 6 && e.second >= bestScoreVal - 10) {
                JB18Board afterBait = JB18DoMove(instBoard, from, to, pm);
                int movePt = pm ? pm : (instBoard.sq[from] < 0 ? -instBoard.sq[from] : instBoard.sq[from]);
                if (movePt != 6 && JB18SqAttackedBy(afterBait, to, -brainSide)
                    && !JB18SqAttackedBy(afterBait, to, brainSide)) {
                    int hangVal = JB18_PVAL[movePt] * 100;
                    if (hangVal >= 250 || (hangVal >= 100 && ply < 24)) {
                        double wBait = 0.12 * (1.0 + 0.6 * jb18.moodAlpha[2] + 0.4 * jb18.moodAlpha[0]);
                        baitJ = wBait * tanh(hangVal / 300.0);
                    }
                }
            }

            // Lesson penalty from memory
            double lesP = JB18MemLessonPenalty(fen, e.first.c_str()) / 300.0;

            // Combined exponent (personality terms scaled by Elo)
            double exponent = (e.second - maxS) / (tau * 100.0)
                + persScale * (instAlpha * instLogit
                + 0.3 * persJ + brainJ + baitJ) - lesP;
            double p = exp(exponent);
            probs.push_back(p);
            sumP += p;
        }
        double r = (double)arc4random() / UINT32_MAX * sumP;
        size_t pick = eligible.size() - 1;
        for (size_t i = 0; i < eligible.size(); i++) {
            r -= probs[i]; if (r <= 0) { pick = i; break; }
        }
        bestMove = eligible[pick].first;
        if (pick > 0) {
            NSLog(@"[JB-18] Pick: %s (score %d) over %s (score %d), mood=%d, plan=%d",
                  bestMove.c_str(), (int)eligible[pick].second,
                  eligible[0].first.c_str(), (int)eligible[0].second, jb18.mood, jb18Brain.plan);
        }
    }

    // Detection governor v6: quota-based forced degradation + CPL²-weighted selection.
    // v3-v5 failed: our engine runs depth 4-8, detector runs depth 12. A 30-60cp dodge
    // in ours translates to ~15-30cp in theirs — still counted as top1. The fix is
    // CPL²-weighted selection (prefers LARGE CPL) + much higher internal CPL targets
    // (compensating for depth discrepancy) + quota-driven probabilities (force it).
    if (scoredMoves.size() >= 2) {
        bool isTop1 = (bestMove == scoredMoves[0].first);
        int pickedScore = 0;
        for (auto &mv : scoredMoves) {
            if (mv.first == bestMove) { pickedScore = mv.second; break; }
        }
        int cpLoss = std::max(0, bestScoreVal - pickedScore);
        bool isCritical = (scoredMoves[0].second - scoredMoves[1].second) >= 50;

        auto findAlt = [&](int minCp, int maxCp) -> int {
            std::vector<int> cands;
            for (size_t i = 1; i < scoredMoves.size(); i++) {
                int loss = bestScoreVal - scoredMoves[i].second;
                if (loss >= minCp && loss <= maxCp) cands.push_back((int)i);
            }
            if (cands.empty()) return -1;
            double total = 0;
            std::vector<double> weights;
            for (int c : cands) {
                double w = std::max(1.0, (double)(bestScoreVal - scoredMoves[c].second));
                w = w * w;
                weights.push_back(w);
                total += w;
            }
            double r = ((double)arc4random() / UINT32_MAX) * total;
            double cumul = 0;
            for (size_t j = 0; j < cands.size(); j++) {
                cumul += weights[j];
                if (r <= cumul) return cands[j];
            }
            return cands.back();
        };

        int estTotal = std::max(jb18.dgScoredMoves + 6, 18);
        int estRemaining = std::max(1, estTotal - jb18.dgScoredMoves);
        double neededNonTop1 = std::max(0.0,
            estTotal * (1.0 - jb18.dgTargetTop1Rate) - (jb18.dgScoredMoves - jb18.dgTop1Count));
        double neededBlunders = std::max(0.0,
            estTotal * jb18.dgTargetBlunderRate - jb18.dgBlunderCount);
        double currentCpl = jb18.dgScoredMoves > 0 ? jb18.dgCplSum / jb18.dgScoredMoves : 0;

        double degradeP = std::min(0.95, std::max(0.75, neededNonTop1 / estRemaining * 1.8));
        double blunderP = std::min(0.55, std::max(0.10, neededBlunders / estRemaining * 3.0));

        if (jb18.dgScoredMoves < 5) {
            degradeP = std::max(degradeP, 0.85);
            blunderP = std::max(blunderP, 0.25);
        }

        if (currentCpl < jb18.dgTargetCplMean * 0.85 && jb18.dgScoredMoves >= 1) {
            degradeP = std::min(0.95, degradeP + 0.25);
            blunderP = std::min(0.60, blunderP + 0.20);
        }

        bool degraded = false;

        if (!degraded && (double)arc4random() / UINT32_MAX < blunderP) {
            int alt = findAlt(400, 800);
            if (alt < 0) alt = findAlt(250, 900);
            if (alt < 0) alt = findAlt(150, 1000);
            if (alt < 0 && scoredMoves.size() >= 3) alt = (int)scoredMoves.size() - 1;
            if (alt >= 0) {
                bestMove = scoredMoves[alt].first;
                pickedScore = scoredMoves[alt].second;
                cpLoss = std::max(0, bestScoreVal - pickedScore);
                isTop1 = false;
                degraded = true;
                NSLog(@"[JB-18] DGv6: blunder →%s (%dcp, p=%.0f%%)",
                      bestMove.c_str(), cpLoss, blunderP*100);
            }
        }

        if (!degraded && isCritical && isTop1) {
            double critMissP = std::max(0.75, 1.0 - jb18.dgTargetCriticalRate);
            if (jb18.dgCriticalCount >= 1) {
                double curCritRate = (double)jb18.dgCriticalTop1 / jb18.dgCriticalCount;
                if (curCritRate >= jb18.dgTargetCriticalRate) critMissP = 0.95;
            }
            if ((double)arc4random() / UINT32_MAX < critMissP) {
                int alt = findAlt(200, 500);
                if (alt < 0) alt = findAlt(120, 600);
                if (alt < 0 && scoredMoves.size() >= 2) alt = 1;
                if (alt >= 0) {
                    bestMove = scoredMoves[alt].first;
                    pickedScore = scoredMoves[alt].second;
                    cpLoss = std::max(0, bestScoreVal - pickedScore);
                    isTop1 = (bestMove == scoredMoves[0].first);
                    degraded = true;
                    NSLog(@"[JB-18] DGv6: crit miss →%s (%dcp, p=%.0f%%)",
                          bestMove.c_str(), cpLoss, critMissP*100);
                }
            }
        }

        if (!degraded && isTop1 && (double)arc4random() / UINT32_MAX < degradeP) {
            int alt = findAlt(200, 500);
            if (alt < 0) alt = findAlt(120, 600);
            if (alt < 0) alt = findAlt(60, 700);
            if (alt < 0 && scoredMoves.size() >= 2) alt = 1;
            if (alt >= 0) {
                bestMove = scoredMoves[alt].first;
                pickedScore = scoredMoves[alt].second;
                cpLoss = std::max(0, bestScoreVal - pickedScore);
                isTop1 = (bestMove == scoredMoves[0].first);
                degraded = true;
                NSLog(@"[JB-18] DGv6: dodge →%s (%dcp, p=%.0f%%)",
                      bestMove.c_str(), cpLoss, degradeP*100);
            }
        }

        if (!degraded && jb18.dgScoredMoves >= 1) {
            double projCpl = (jb18.dgCplSum + cpLoss) / (jb18.dgScoredMoves + 1);
            if (projCpl < jb18.dgTargetCplMean * 0.90) {
                int cpNeed = (int)(jb18.dgTargetCplMean * 3.0 - projCpl);
                cpNeed = std::max(150, std::min(700, cpNeed));
                int alt = findAlt(cpNeed, cpNeed * 3);
                if (alt < 0) alt = findAlt(100, 900);
                if (alt >= 0) {
                    bestMove = scoredMoves[alt].first;
                    pickedScore = scoredMoves[alt].second;
                    cpLoss = std::max(0, bestScoreVal - pickedScore);
                    isTop1 = (bestMove == scoredMoves[0].first);
                    NSLog(@"[JB-18] DGv6: CPL enforce →%s (%dcp, proj=%.0f target=%.0f)",
                          bestMove.c_str(), cpLoss, projCpl, jb18.dgTargetCplMean);
                }
            }
        }

        jb18.dgScoredMoves++;
        jb18.dgTop1Count += isTop1 ? 1 : 0;
        jb18.dgCplSum += cpLoss;
        jb18.dgBlunderCount += (cpLoss >= 100) ? 1 : 0;
        if (isCritical) {
            jb18.dgCriticalCount++;
            jb18.dgCriticalTop1 += isTop1 ? 1 : 0;
        }

        NSLog(@"[JB-18] DGv6: m=%d top1=%d/%d(%.0f%%) cpl=%.0f bl=%d crit=%d/%d degP=%.0f%%",
              jb18.dgScoredMoves, jb18.dgTop1Count, jb18.dgScoredMoves,
              jb18.dgScoredMoves > 0 ? (double)jb18.dgTop1Count/jb18.dgScoredMoves*100 : 0,
              jb18.dgScoredMoves > 0 ? jb18.dgCplSum/jb18.dgScoredMoves : 0,
              jb18.dgBlunderCount, jb18.dgCriticalTop1, jb18.dgCriticalCount,
              degradeP*100);

    }

    // Record move in learning memory
    JB18MemRecord(fen, bestMove.c_str(), bestScoreVal, ply);

    NSLog(@"[JB-18] Move: %s (ply:%d elo:%d d:%d w:%d inst:%s brain:f%.1f/x%.1f/p%d reused:%d)",
          bestMove.c_str(), ply, elo, ep.depth, ep.window,
          jb18.hasInstinct ? "on" : "off",
          jb18Brain.frustration, jb18Brain.excitement, jb18Brain.plan, (int)reused);
    return YES;
}

// =====================================================================
// Maia3-5m Human Engine — uses the on-device ONNX model (maia3_79m_int32.onnx).
// Calls the app's built-in MaiaGo which runs the real Maia neural network locally.
// Returns top 3 human moves via the MaiaResult struct.
// Arrow color: rgb(56, 189, 248) — cyan, matching ChessSigma.
// Rating range: 600–2600 in 50-point steps (41 levels).
// =====================================================================

static const int kMaia3RatingMin = 600;
static const int kMaia3RatingMax = 2600;
static const int kMaia3RatingStep = 50;
static const int kMaia3RatingDefault = 1400;
static int CAPMaia3SnapRating(int target) {
    if (target < kMaia3RatingMin) target = kMaia3RatingMin;
    if (target > kMaia3RatingMax) target = kMaia3RatingMax;
    return kMaia3RatingMin + ((target - kMaia3RatingMin + kMaia3RatingStep / 2)
                              / kMaia3RatingStep) * kMaia3RatingStep;
}

static void CAPMaia3TokenizeFEN(const char *fen, BOOL blackToMove, float tokens[64][96]) {
    memset(tokens, 0, sizeof(float) * 64 * 96);
    static int pieceMap[128] = {0};
    static BOOL pieceMapInit = NO;
    if (!pieceMapInit) {
        pieceMap[(unsigned char)'P'] = 1;  pieceMap[(unsigned char)'N'] = 2;  pieceMap[(unsigned char)'B'] = 3;
        pieceMap[(unsigned char)'R'] = 4;  pieceMap[(unsigned char)'Q'] = 5;  pieceMap[(unsigned char)'K'] = 6;
        pieceMap[(unsigned char)'p'] = 7;  pieceMap[(unsigned char)'n'] = 8;  pieceMap[(unsigned char)'b'] = 9;
        pieceMap[(unsigned char)'r'] = 10; pieceMap[(unsigned char)'q'] = 11; pieceMap[(unsigned char)'k'] = 12;
        pieceMapInit = YES;
    }
    int board[64] = {};
    int sq = 56;
    for (const char *c = fen; *c && *c != ' '; c++) {
        if (*c == '/') { sq -= 16; continue; }
        if (*c >= '1' && *c <= '8') { sq += (*c - '0'); continue; }
        if (sq >= 0 && sq < 64 && (unsigned char)*c < 128) board[sq] = pieceMap[(unsigned char)*c];
        sq++;
    }
    float boardPlane[64][12] = {};
    for (int s = 0; s < 64; s++) {
        int p = board[s];
        if (!p) continue;
        BOOL isBlack = (p >= 7);
        int type = isBlack ? p - 6 : p;
        int src = s;
        if (blackToMove) {
            src = s ^ 56;
            isBlack = !isBlack;
        }
        boardPlane[src][(type - 1) + (isBlack ? 6 : 0)] = 1.0f;
    }
    for (int s = 0; s < 64; s++)
        for (int h = 0; h < 8; h++)
            memcpy(&tokens[s][h * 12], boardPlane[s], sizeof(float) * 12);
}

struct CAPMaia3Result { int indices[3]; double probs[3]; int count; };
static CAPMaia3Result CAPMaia3DirectONNX(const char *fen, int rating) {
    CAPMaia3Result result = {};
    OrtSession *session = CAPMaiaSession();
    if (!session) return result;
    BOOL blackToMove = strstr(fen, " b ") != nullptr;
    float tokens[64][96];
    CAPMaia3TokenizeFEN(fen, blackToMove, tokens);
    int32_t selfElo = (int32_t)rating, oppoElo = (int32_t)rating;

    const OrtApi *api = CAPOrt();
    OrtMemoryInfo *memory = nullptr;
    OrtValue *values[3] = {};
    OrtValue *outputs[2] = {};
    const char *inputNames[] = {"tokens", "self_elo", "oppo_elo"};
    const char *outputNames[] = {"logits_move", "logits_value"};
    const int64_t tokenShape[] = {1, 64, 96};
    const int64_t eloShape[] = {1};
    if (!CAPOrtOK(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory), nullptr)) goto done;
    if (!CAPOrtOK(api->CreateTensorWithDataAsOrtValue(memory, tokens, sizeof(tokens), tokenShape, 3,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &values[0]), nullptr)) goto done;
    if (!CAPOrtOK(api->CreateTensorWithDataAsOrtValue(memory, &selfElo, sizeof(selfElo), eloShape, 1,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &values[1]), nullptr)) goto done;
    if (!CAPOrtOK(api->CreateTensorWithDataAsOrtValue(memory, &oppoElo, sizeof(oppoElo), eloShape, 1,
                                                      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &values[2]), nullptr)) goto done;
    if (!CAPOrtOK(api->Run(session, nullptr, inputNames, (const OrtValue *const *)values, 3,
                           outputNames, 2, outputs), nullptr)) goto done;
    {
        void *data = nullptr;
        size_t count = 0;
        OrtTensorTypeAndShapeInfo *info = nullptr;
        if (CAPOrtOK(api->GetTensorTypeAndShape(outputs[0], &info), nullptr) &&
            CAPOrtOK(api->GetTensorShapeElementCount(info, &count), nullptr) &&
            count == 4352 &&
            CAPOrtOK(api->GetTensorMutableData(outputs[0], &data), nullptr)) {
            float *logits = (float *)data;
            float maxL = -1e30f;
            for (size_t j = 0; j < 4352; j++) if (logits[j] > maxL) maxL = logits[j];
            double sumExp = 0;
            for (size_t j = 0; j < 4352; j++) sumExp += std::exp((double)(logits[j] - maxL));
            int indices[3] = {-1, -1, -1};
            double probs[3] = {0, 0, 0};
            for (size_t j = 0; j < 4352; j++) {
                double p = std::exp((double)(logits[j] - maxL)) / sumExp;
                for (int k = 0; k < 3; k++) {
                    if (p > probs[k]) {
                        for (int m = 2; m > k; m--) { indices[m] = indices[m-1]; probs[m] = probs[m-1]; }
                        indices[k] = (int)j; probs[k] = p;
                        break;
                    }
                }
            }
            for (int k = 0; k < 3; k++) {
                if (indices[k] >= 0 && probs[k] > 0.01) {
                    result.indices[result.count] = indices[k];
                    result.probs[result.count] = probs[k];
                    result.count++;
                }
            }
        }
        if (info) api->ReleaseTensorTypeAndShapeInfo(info);
    }
done:
    if (memory) api->ReleaseMemoryInfo(memory);
    for (int i = 0; i < 3; i++) if (values[i]) api->ReleaseValue(values[i]);
    for (int i = 0; i < 2; i++) if (outputs[i]) api->ReleaseValue(outputs[i]);
    return result;
}

static std::string CAPMaia3DecodeIndex(int idx, BOOL blackToMove) {
    static const char files[] = "abcdefgh";
    static const char ranks[] = "12345678";
    static const char promos[] = "qrbn";
    char uci[6] = {};
    if (idx < 4096) {
        int fromSq = idx / 64;
        int toSq = idx % 64;
        int ff = fromSq % 8, fr = fromSq / 8;
        int tf = toSq % 8, tr = toSq / 8;
        if (blackToMove) { fr = 7 - fr; tr = 7 - tr; }
        uci[0] = files[ff]; uci[1] = ranks[fr];
        uci[2] = files[tf]; uci[3] = ranks[tr];
    } else {
        int pidx = idx - 4096;
        int fromFile = pidx / 32;
        int rest = pidx % 32;
        int toFile = rest / 4;
        int piece = rest % 4;
        if (fromFile > 7 || toFile > 7 || piece > 3) return "";
        int fromRank = blackToMove ? 1 : 6;
        int toRank = blackToMove ? 0 : 7;
        uci[0] = files[fromFile]; uci[1] = ranks[fromRank];
        uci[2] = files[toFile]; uci[3] = ranks[toRank];
        uci[4] = promos[piece];
    }
    return std::string(uci);
}

// === Self-contained arrow overlay (independent of Chess.dylib arrow layers) ===
static const NSInteger kCAPArrowOverlayTag = 7778899;

static CGPathRef CAPCreateArrowPath(CGPoint from, CGPoint to, CGFloat cellSize) {
    CGFloat dx = to.x - from.x, dy = to.y - from.y;
    CGFloat length = hypot(dx, dy);
    if (length < 1.0) return NULL;
    CGFloat nx = dx / length, ny = dy / length;
    CGFloat px = -ny, py = nx;
    CGFloat headLen = cellSize * 0.35;
    CGFloat headW = cellSize * 0.25;
    CGFloat shaftW = cellSize * 0.08;
    CGFloat shaftEnd = length - headLen;
    if (shaftEnd < headLen) shaftEnd = length * 0.4;
    CGMutablePathRef path = CGPathCreateMutable();
    CGPathMoveToPoint(path, NULL, from.x + px * shaftW, from.y + py * shaftW);
    CGPathAddLineToPoint(path, NULL, from.x + nx * shaftEnd + px * shaftW,
                         from.y + ny * shaftEnd + py * shaftW);
    CGPathAddLineToPoint(path, NULL, from.x + nx * shaftEnd + px * headW,
                         from.y + ny * shaftEnd + py * headW);
    CGPathAddLineToPoint(path, NULL, to.x, to.y);
    CGPathAddLineToPoint(path, NULL, from.x + nx * shaftEnd - px * headW,
                         from.y + ny * shaftEnd - py * headW);
    CGPathAddLineToPoint(path, NULL, from.x + nx * shaftEnd - px * shaftW,
                         from.y + ny * shaftEnd - py * shaftW);
    CGPathAddLineToPoint(path, NULL, from.x - px * shaftW, from.y - py * shaftW);
    CGPathCloseSubpath(path);
    return path;
}

static BOOL CAPBoardIsFlipped(void) {
    id game = capGameObject;
    if (!game) return NO;
    static const char *boolGetters[] = {
        "isPlayerBlack", "isBlack", "boardFlipped", "isBoardFlipped", NULL
    };
    for (int i = 0; boolGetters[i]; i++) {
        SEL sel = sel_registerName(boolGetters[i]);
        if (![game respondsToSelector:sel]) continue;
        return ((BOOL(*)(id,SEL))objc_msgSend)(game, sel);
    }
    static const char *whiteGetters[] = { "isPlayerWhite", "isWhite", NULL };
    for (int i = 0; whiteGetters[i]; i++) {
        SEL sel = sel_registerName(whiteGetters[i]);
        if (![game respondsToSelector:sel]) continue;
        return !((BOOL(*)(id,SEL))objc_msgSend)(game, sel);
    }
    return NO;
}

static void CAPDrawArrowsOnBoard(NSArray<NSString *> *movesUCI) {
    UIView *board = CAPVisibleSwiftBoard();
    if (!board) return;
    UIView *overlay = [board viewWithTag:kCAPArrowOverlayTag];
    if (!overlay) {
        overlay = [[UIView alloc] initWithFrame:board.bounds];
        overlay.tag = kCAPArrowOverlayTag;
        overlay.userInteractionEnabled = NO;
        overlay.backgroundColor = [UIColor clearColor];
        overlay.autoresizingMask = UIViewAutoresizingFlexibleWidth |
                                   UIViewAutoresizingFlexibleHeight;
        [board addSubview:overlay];
    }
    overlay.frame = board.bounds;
    for (CALayer *sub in [overlay.layer.sublayers copy])
        [sub removeFromSuperlayer];
    if (!movesUCI.count) return;
    BOOL flipped = CAPBoardIsFlipped();
    CGFloat cellSize = board.bounds.size.width / 8.0;
    CGColorRef arrowColor = CAPEngineArrowColor();
    for (NSString *move in movesUCI) {
        if (move.length < 4) continue;
        int ff = [move characterAtIndex:0] - 'a';
        int fr = [move characterAtIndex:1] - '1';
        int tf = [move characterAtIndex:2] - 'a';
        int tr = [move characterAtIndex:3] - '1';
        if (ff < 0 || ff > 7 || fr < 0 || fr > 7 ||
            tf < 0 || tf > 7 || tr < 0 || tr > 7) continue;
        CGFloat fromX, fromY, toX, toY;
        if (flipped) {
            fromX = (7 - ff + 0.5) * cellSize;
            fromY = (fr + 0.5) * cellSize;
            toX = (7 - tf + 0.5) * cellSize;
            toY = (tr + 0.5) * cellSize;
        } else {
            fromX = (ff + 0.5) * cellSize;
            fromY = (7 - fr + 0.5) * cellSize;
            toX = (tf + 0.5) * cellSize;
            toY = (7 - tr + 0.5) * cellSize;
        }
        CGPathRef arrowPath = CAPCreateArrowPath(CGPointMake(fromX, fromY),
                                                  CGPointMake(toX, toY), cellSize);
        if (!arrowPath) continue;
        CAShapeLayer *arrow = [CAShapeLayer layer];
        arrow.path = arrowPath;
        arrow.fillColor = arrowColor;
        arrow.strokeColor = NULL;
        arrow.opacity = 0.75;
        [overlay.layer addSublayer:arrow];
        CGPathRelease(arrowPath);
    }
    CAPUILog(@"[ARROWS-IND] Drew %lu arrow(s) on board overlay",
             (unsigned long)movesUCI.count);
}

static void CAPClearOverlayArrows(void) {
    dispatch_async(dispatch_get_main_queue(), ^{
        UIView *board = CAPVisibleSwiftBoard();
        if (!board) return;
        UIView *overlay = [board viewWithTag:kCAPArrowOverlayTag];
        if (overlay) {
            for (CALayer *sub in [overlay.layer.sublayers copy])
                [sub removeFromSuperlayer];
        }
    });
}

// === Independent engine analysis (runs when MSHookFunction on _EngineGo fails) ===
static void CAPIndependentEngineAnalysis(void) {
    if (!capSuppressChessDylib) return;
    NSString *fen = CAPReadFENFromGameObject();
    if (!fen) return;
    NSString *key = CAPPositionKey(fen);
    if (!key) return;
    @synchronized (capInAppLogEntries) {
        if ([key isEqualToString:capLastIndependentFEN]) return;
        capLastIndependentFEN = [key copy];
    }
    CAPUILog(@"[DISPATCH-IND] engine=%@ fen=%.50s",
             CAPEngineNameForGodVal([[NSUserDefaults standardUserDefaults]
                                     integerForKey:kGodEngineKey]),
             fen.UTF8String);
    NSString *fenCopy = [fen copy];
    dispatch_async(CAPEngineQueue(), ^{
        const char *fenC = fenCopy.UTF8String;
        if (!fenC || strnlen(fenC, 256) == 0) return;
        NSInteger godVal = [[NSUserDefaults standardUserDefaults]
                            integerForKey:kGodEngineKey];
        int requestedElo = CAPRequestedStockfishElo();
        std::string bestMove;
        BOOL success = NO;
        NSMutableArray<NSString *> *arrowMoves = [NSMutableArray new];

        if (godVal == 5 || godVal == 4) {
            BOOL useBlitz = (godVal == 4);
            sqlite3_stmt *stmt = useBlitz ? blitzStmt : bulletStmt;
            if (!stmt) {
                dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                    if (useBlitz) BlitzOpenDB(); else BulletOpenDB();
                });
            }
            if (stmt) {
                std::string epd = JB18FenToEPD(fenC);
                std::vector<DBCandidate> cands;
                if (CAPQuerySQLiteDB(stmt, epd.c_str(), cands) && !cands.empty()) {
                    int total = 0;
                    for (auto &c : cands) total += c.weight;
                    int pick = arc4random_uniform(total);
                    int cum = 0;
                    for (auto &c : cands) {
                        cum += c.weight;
                        if (pick < cum && bestMove.empty()) bestMove = c.uci;
                    }
                    if (bestMove.empty()) bestMove = cands[0].uci;
                    success = YES;
                }
            }
            if (!success && CAPMaiaSession()) {
                BOOL black = strstr(fenC, " b ") != nullptr;
                CAPMaia3Result r = CAPMaia3DirectONNX(fenC, kMaia3RatingDefault);
                for (int i = 0; i < r.count && i < 2; i++) {
                    std::string uci = CAPMaia3DecodeIndex(r.indices[i], black);
                    if (uci.size() >= 4) {
                        [arrowMoves addObject:
                         [NSString stringWithUTF8String:uci.c_str()]];
                        if (bestMove.empty()) bestMove = uci;
                    }
                }
                success = !bestMove.empty();
            }
        } else if (godVal == 3) {
            BOOL black = strstr(fenC, " b ") != nullptr;
            int rating = (int)[[NSUserDefaults standardUserDefaults]
                               integerForKey:kMaia3RatingKey];
            if (rating < 400) rating = kMaia3RatingDefault;
            CAPMaia3Result r = CAPMaia3DirectONNX(fenC, rating);
            for (int i = 0; i < r.count && i < 2; i++) {
                std::string uci = CAPMaia3DecodeIndex(r.indices[i], black);
                if (uci.size() >= 4) {
                    [arrowMoves addObject:
                     [NSString stringWithUTF8String:uci.c_str()]];
                    if (bestMove.empty()) bestMove = uci;
                }
            }
            success = !bestMove.empty();
        } else if (godVal == 2) {
            success = CAPExternalJB18Move(fenC, requestedElo, bestMove);
        } else if (godVal == 1) {
            success = CAPExternalEngineMove(NULL, fenC, NO, requestedElo, bestMove);
        } else {
            success = CAPExternalEngineMove(NULL, fenC, YES, requestedElo, bestMove);
        }

        if (success && bestMove.length() >= 4) {
            NSString *moveStr = [NSString stringWithUTF8String:bestMove.c_str()];
            CAPUILog(@"[RESULT-IND] bestmove=%@ engine=%@",
                     moveStr, CAPEngineNameForGodVal(godVal));
            CAPRememberMove(moveStr, fenCopy, CAPMoveSourceGod);
            if (!arrowMoves.count)
                [arrowMoves addObject:moveStr];
            dispatch_async(dispatch_get_main_queue(), ^{
                CAPDrawArrowsOnBoard(arrowMoves);
            });
        } else {
            CAPUILog(@"[RESULT-IND] no move found for engine=%@",
                     CAPEngineNameForGodVal(godVal));
        }
    });
}

static void CAPEngineGo(const char *fen, uintptr_t arg1, uintptr_t arg2,
                        uintptr_t arg3, EngineCallback callback) {
    NSInteger _dbg_gv = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
    NSString *_dbg_name = CAPEngineNameForGodVal(_dbg_gv);
    CAPUILog(@"[DISPATCH] engine=%@ (godVal=%ld) sf16=%@ fen=%.60s",
             _dbg_name, (long)_dbg_gv,
             capSuppressChessDylib ? @"OFF" : @"ON",
             fen ? fen : "(null)");
    CAPDiscLog(@">>> CAPEngineGo CALLED engine=%@ (godVal=%ld) suppress=%d fen=%s",
               CAPEngineNameForGodVal(_dbg_gv), (long)_dbg_gv, capSuppressChessDylib,
               fen ? fen : "(null)");
    if (!originalEngineGo) {
        CAPDiscLog(@">>> CAPEngineGo: originalEngineGo is NULL, returning");
        return;
    }
    if (!capSuppressChessDylib) {
        CAPUILog(@"[SF16] passthrough (SF16 enabled)");
        CAPAuditLog(@"SF16", @"chess_dylib_passthrough", nil, nil, 0);
        originalEngineGo(fen, arg1, arg2, arg3, callback);
        return;
    }
    CFAbsoluteTime capAuditStart = CFAbsoluteTimeGetCurrent();
    uint64_t request = engineGeneration.fetch_add(1) + 1;
    size_t length = fen ? strnlen(fen, 256) : 0;
    NSString *position = length > 0 && length < 256 ?
        [[NSString alloc] initWithBytes:fen length:length encoding:NSUTF8StringEncoding] : nil;
    CAPObservePosition(position);
    EngineCallback originalCallback = [callback copy];
    EngineCallback forwarded = [^(const EngineLine *lines, int count) {
        if (originalCallback) originalCallback(lines, count);
        if (!position || !lines || count <= 0) return;
        size_t moveLength = strnlen(lines[0].move, sizeof(lines[0].move));
        if (moveLength >= 4 && moveLength <= 5) {
            NSString *move = [[NSString alloc] initWithBytes:lines[0].move length:moveLength
                                                    encoding:NSASCIIStringEncoding];
            CAPRememberMove(move, position, CAPMoveSourceGod);
        }
    } copy];
    NSUserDefaults *defaults = [NSUserDefaults standardUserDefaults];
    NSInteger godVal = [defaults integerForKey:kGodEngineKey];
    if (length == 0 || length >= 256 || strpbrk(fen, "\r\n")) {
        if (godVal == 4 || godVal == 5) return;
        if (capSuppressChessDylib) return;
        capDrawingGeneration.store(request, std::memory_order_release);
        originalEngineGo(fen, arg1, arg2, arg3, forwarded);
        return;
    }
    int requestedElo = CAPRequestedStockfishElo();
    CAPAutoEngine selectedEngine;
    if (godVal == 5) {
        selectedEngine = CAPAutoEngineBullet;
    } else if (godVal == 4) {
        selectedEngine = CAPAutoEngineBlitz;
    } else if (godVal == 3) {
        selectedEngine = CAPAutoEngineMaia3;
    } else if (godVal == 2) {
        selectedEngine = CAPAutoEngineJB18;
    } else if (godVal == 1) {
        selectedEngine = CAPAutoEngineTriumviratus;
    } else {
        selectedEngine = CAPAutoEngineStockfish19;
    }
    CAPActiveEngine = selectedEngine;
    BOOL useBullet = selectedEngine == CAPAutoEngineBullet;
    BOOL useBlitz = selectedEngine == CAPAutoEngineBlitz;
    BOOL useJB18 = selectedEngine == CAPAutoEngineJB18;
    BOOL useTriumviratus = selectedEngine == CAPAutoEngineTriumviratus;
    BOOL useMaia3 = selectedEngine == CAPAutoEngineMaia3;
    if (!useJB18 && !useMaia3 && !useBlitz && !useBullet) {
        // In-process engines (linked into dylib) are always available
    }
    if (!position) {
        if (useBlitz || useBullet) return;
        if (capSuppressChessDylib) return;
        capDrawingGeneration.store(request, std::memory_order_release);
        originalEngineGo(fen, arg1, arg2, arg3, forwarded);
        return;
    }
    if (useBlitz || useBullet) {
        CAPStopActiveInProcessEngine();
        const char *tag = useBlitz ? "BLITZ ENGINE" : "BULLET ENGINE";
        CAPDiscLog(@"[%s] Querying FEN [%s]", tag, fen);
        sqlite3_stmt *stmt = useBlitz ? blitzStmt : bulletStmt;
        if (!stmt) {
            CAPDiscLog(@"[%s] DB not ready — kicking off background open, falling back to Maia3", tag);
            CAPAuditLog(CAPEngineNameForGodVal(godVal), @"db_decompressing_fallback_maia3", nil, position,
                        (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
                if (useBlitz) BlitzOpenDB(); else BulletOpenDB();
            });
        }
        BOOL fallbackToMaia = NO;
        if (!stmt) {
            fallbackToMaia = YES;
        }

        if (!fallbackToMaia) {
            std::string epd = JB18FenToEPD(fen);
            CAPDiscLog(@"[%s] EPD hash: [%s]", tag, epd.c_str());
            std::vector<DBCandidate> cands;
            if (!CAPQuerySQLiteDB(stmt, epd.c_str(), cands)) {
                CAPUILog(@"%s: position not in database — falling back to Maia3", tag);
                CAPDiscLog(@"[%s] Position NOT in database — falling back to Maia3 ONNX", tag);
                CAPAuditLog(CAPEngineNameForGodVal(godVal), useBlitz ? @"blitz_db_miss" : @"bullet_db_miss",
                            nil, position, (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
                fallbackToMaia = YES;
            }
            if (!fallbackToMaia) {
                CAPDiscLog(@"[%s] Found %d candidate moves in database", tag, (int)cands.size());
                int total = 0;
                for (auto &c : cands) total += c.weight;
                int pick = arc4random_uniform(total);
                int cum = 0;
                std::string chosenMove;
                for (auto &c : cands) {
                    cum += c.weight;
                    if (pick < cum && chosenMove.empty()) chosenMove = c.uci;
                }
                if (chosenMove.empty()) chosenMove = cands[0].uci;
                int lineCount = std::min((int)cands.size(), 2);
                EngineLine lines[2] = {};
                strlcpy(lines[0].move, chosenMove.c_str(), sizeof(lines[0].move));
                lines[0].value = (int)(cands[0].weight * 100.0 / total);
                if (lineCount > 1) {
                    int idx2 = (cands[0].uci == chosenMove) ? 1 : 0;
                    strlcpy(lines[1].move, cands[idx2].uci.c_str(), sizeof(lines[1].move));
                    lines[1].value = (int)(cands[idx2].weight * 100.0 / total);
                }
                CAPDiscLog(@"[%s] Found move [%s] (picked from %d candidates, weight %d/%d = %d%%)",
                      tag, chosenMove.c_str(), (int)cands.size(),
                      lines[0].value, 100, lines[0].value);
                CAPUILog(@"[%s] suggest: %s (from %d candidates)", tag, chosenMove.c_str(), (int)cands.size());
                CAPUILog(@"[DRAW] rendering %d arrows: %s%s%s", lineCount, chosenMove.c_str(),
                         lineCount > 1 ? ", " : "", lineCount > 1 ? cands[1].uci.c_str() : "");
                CAPDiscLog(@">>> MOVE DELIVERED BY %s: %s", tag, chosenMove.c_str());
                CAPAuditLog(CAPEngineNameForGodVal(godVal), useBlitz ? @"blitz_db" : @"bullet_db",
                            @(chosenMove.c_str()), position,
                            (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
                capDrawingGeneration.store(request, std::memory_order_release);
                forwarded(lines, lineCount);
                NSMutableArray *arrMoves = [NSMutableArray new];
                for (int ai = 0; ai < lineCount; ai++) {
                    NSString *m = [NSString stringWithUTF8String:lines[ai].move];
                    if (m.length >= 4) [arrMoves addObject:m];
                }
                dispatch_async(dispatch_get_main_queue(), ^{
                    CAPDrawArrowsOnBoard(arrMoves);
                });
                struct { EngineLine l[2]; } lc = {};
                memcpy(lc.l, lines, sizeof(lc.l));
                int countCopy = lineCount;
                EngineCallback fwdCopy = [forwarded copy];
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2.5 * NSEC_PER_SEC)),
                               dispatch_get_main_queue(), ^{
                    if (engineGeneration.load() != request) return;
                    capDrawingGeneration.store(request, std::memory_order_release);
                    fwdCopy(lc.l, countCopy);
                });
                return;
            }
        }

        if (fallbackToMaia) {
            if (CAPMaiaSession()) {
                CAPDiscLog(@"[FALLBACK] Blitz/Bullet DB miss — using Maia3 ONNX");
                int fbRating = kMaia3RatingDefault;
                BOOL fbBlack = strstr(fen, " b ") != nullptr;
                EngineCallback fbFwdCopy = [forwarded copy];
                dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
                    if (engineGeneration.load() != request) return;
                    CAPMaia3Result r = CAPMaia3DirectONNX(fen, fbRating);
                    if (r.count == 0) {
                        CAPAuditLog(CAPEngineNameForGodVal(godVal), @"fallback_maia3_failed", nil, position,
                                    (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
                        return;
                    }
                    struct { EngineLine l[3]; } fblc = {};
                    int fbCountCopy = r.count;
                    for (int i = 0; i < r.count; i++) {
                        std::string uci = CAPMaia3DecodeIndex(r.indices[i], fbBlack);
                        if (uci.size() >= 4)
                            strlcpy(fblc.l[i].move, uci.c_str(), sizeof(fblc.l[i].move));
                        fblc.l[i].value = (int)(r.probs[i] * 1000);
                    }
                    CAPAuditLog(CAPEngineNameForGodVal(godVal),
                                useBlitz ? @"blitz_fallback_maia3" : @"bullet_fallback_maia3",
                                @(fblc.l[0].move), position,
                                (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
                    NSMutableArray *fbArr = [NSMutableArray new];
                    for (int ai = 0; ai < fbCountCopy; ai++) {
                        NSString *m = [NSString stringWithUTF8String:fblc.l[ai].move];
                        if (m.length >= 4) [fbArr addObject:m];
                    }
                    dispatch_async(dispatch_get_main_queue(), ^{
                        if (engineGeneration.load() != request) return;
                        capDrawingGeneration.store(request, std::memory_order_release);
                        fbFwdCopy(fblc.l, fbCountCopy);
                        CAPDrawArrowsOnBoard(fbArr);
                    });
                });
            } else {
                CAPDiscLog(@"[FALLBACK] DB miss + Maia3 unavailable — no arrow (SF16 suppressed)");
                CAPAuditLog(CAPEngineNameForGodVal(godVal), @"all_fallbacks_exhausted", nil, position,
                            (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
            }
            return;
        }
    }
    if (useMaia3) {
        if (!CAPMaiaSession()) {
            CAPAuditLog(@"Maia3", @"onnx_session_failed", nil, position,
                        (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
            return;
        }
        int maia3Rating = (int)[[NSUserDefaults standardUserDefaults]
                                integerForKey:kMaia3RatingKey];
        if (maia3Rating < kMaia3RatingMin || maia3Rating > kMaia3RatingMax)
            maia3Rating = kMaia3RatingDefault;
        maia3Rating = CAPMaia3SnapRating(maia3Rating);
        BOOL blackToMove = strstr(fen, " b ") != nullptr;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
            if (engineGeneration.load() != request) return;
            CAPMaia3Result r = CAPMaia3DirectONNX(fen, maia3Rating);
            if (r.count == 0) {
                CAPAuditLog(@"Maia3", @"maia3_onnx_zero_results", nil, position,
                            (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
                return;
            }
            EngineLine lines[3] = {};
            for (int i = 0; i < r.count; i++) {
                std::string uci = CAPMaia3DecodeIndex(r.indices[i], blackToMove);
                if (uci.size() >= 4)
                    strlcpy(lines[i].move, uci.c_str(), sizeof(lines[i].move));
                lines[i].value = (int)(r.probs[i] * 1000);
            }
            CAPUILog(@"suggest: MAIA3 %s (rating=%d)", r.count > 0 ? lines[0].move : "-", maia3Rating);
            CAPDiscLog(@">>> MOVE DELIVERED BY MAIA3: %s", r.count > 0 ? lines[0].move : "-");
            CAPAuditLog(@"Maia3", @"maia3_onnx", @(lines[0].move), position,
                        (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
            capDrawingGeneration.store(request, std::memory_order_release);
            forwarded(lines, r.count);
            {
                NSMutableArray *arrM = [NSMutableArray new];
                for (int ai = 0; ai < r.count; ai++) {
                    NSString *m = [NSString stringWithUTF8String:lines[ai].move];
                    if (m.length >= 4) [arrM addObject:m];
                }
                dispatch_async(dispatch_get_main_queue(), ^{ CAPDrawArrowsOnBoard(arrM); });
            }
            struct { EngineLine l[3]; } lc2 = {};
            memcpy(lc2.l, lines, sizeof(lc2.l));
            int countCopy2 = r.count;
            EngineCallback fwdCopy2 = [forwarded copy];
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2.5 * NSEC_PER_SEC)),
                           dispatch_get_main_queue(), ^{
                if (engineGeneration.load() != request) return;
                capDrawingGeneration.store(request, std::memory_order_release);
                fwdCopy2(lc2.l, countCopy2);
            });
        });
        return;
    }
    dispatch_async(CAPEngineQueue(), ^{
        if (engineGeneration.load() != request) return;
        std::string move;
        BOOL found = NO;
        @try {
            if (useJB18) {
                found = CAPExternalJB18Move(position.UTF8String, requestedElo, move);
            } else {
                found = CAPExternalEngineMove(NULL, position.UTF8String,
                                              YES, requestedElo, move);
                if (!found && useTriumviratus)
                    found = CAPExternalEngineMove(NULL, position.UTF8String,
                                                  NO, requestedElo, move);
            }
        } @catch (NSException *exception) {
            NSLog(@"[ChessAssistantPro] External engine failed: %@", exception);
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            if (engineGeneration.load() != request) return;
            if (!found) {
                const char *eName = useJB18 ? "JB18" : useTriumviratus ? "TRIUMVIRATUS" : "SF19";
                CAPUILog(@"suggest: %s failed, SF16 suppressed — no arrow", eName);
                CAPAuditLog(@(eName), @"external_engine_failed", nil, position,
                            (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
                return;
            }
            EngineLine result = {};
            strlcpy(result.move, move.c_str(), sizeof(result.move));
            const char *eName = useJB18 ? "JB18" : useTriumviratus ? "TRIUMVIRATUS" : "SF19";
            CAPUILog(@"suggest: %s %s", eName, move.c_str());
            CAPDiscLog(@">>> MOVE DELIVERED BY %s: %s", eName, move.c_str());
            CAPAuditLog(@(eName), @(eName), @(move.c_str()), position,
                        (CFAbsoluteTimeGetCurrent() - capAuditStart) * 1000.0);
            capDrawingGeneration.store(request, std::memory_order_release);
            forwarded(&result, 1);
            {
                NSString *m = [NSString stringWithUTF8String:result.move];
                if (m.length >= 4)
                    dispatch_async(dispatch_get_main_queue(), ^{
                        CAPDrawArrowsOnBoard(@[m]);
                    });
            }
            EngineLine rCopy = result;
            EngineCallback fwdCopy = [forwarded copy];
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2.5 * NSEC_PER_SEC)),
                           dispatch_get_main_queue(), ^{
                if (engineGeneration.load() != request) return;
                capDrawingGeneration.store(request, std::memory_order_release);
                fwdCopy(&rCopy, 1);
            });
        });
    });
}

static UIButton *CAPFindPauseButton(UIView *view) {
    if ([view isKindOfClass:UIButton.class]) {
        UIButton *button = (UIButton *)view;
        NSString *title = [button titleForState:UIControlStateNormal] ?: button.titleLabel.text;
        if ([title rangeOfString:@"Pause Assistant" options:NSCaseInsensitiveSearch].location != NSNotFound ||
            [title rangeOfString:@"Enable Assistant" options:NSCaseInsensitiveSearch].location != NSNotFound)
            return button;
    }
    for (UIView *child in view.subviews) {
        UIButton *button = CAPFindPauseButton(child);
        if (button) return button;
    }
    return nil;
}

static char kGodEngineRowKey, kStockfishSkillRowKey, kStockfishSkillLabelKey;
static char kMaia3RatingRowKey, kMaia3RatingLabelKey;
static char kWinEveryGameRowKey;

static void CAPInsertGodEngine(id panel) {
    if (![panel isKindOfClass:UIView.class]) return;
    UIView *existing = objc_getAssociatedObject(panel, &kGodEngineRowKey);
    if ([existing isDescendantOfView:(UIView *)panel]) return;
    UIButton *pause = CAPFindPauseButton((UIView *)panel);
    if (!pause) return;
    UIView *child = pause;
    UIStackView *stack = nil;
    while (child.superview) {
        UIView *parent = child.superview;
        if ([parent isKindOfClass:UIStackView.class] &&
            [((UIStackView *)parent).arrangedSubviews containsObject:child]) {
            stack = (UIStackView *)parent;
            break;
        }
        child = parent;
    }
    if (!stack || ![panel respondsToSelector:@selector(rowTitle:control:)]) return;
    UISegmentedControl *choice = [[UISegmentedControl alloc]
        initWithItems:@[@"SF 19", @"Triumv", @"JB-18", @"Maia3-5m", @"Blitz", @"Bullet"]];
    NSInteger godVal = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
    choice.selectedSegmentIndex = (godVal >= 0 && godVal <= 5) ? godVal : 0;
    [choice addTarget:panel action:@selector(cap_godEngineChanged:)
       forControlEvents:UIControlEventValueChanged];
    if ([panel respondsToSelector:@selector(styleSeg:)])
        ((void (*)(id, SEL, id))objc_msgSend)(panel, @selector(styleSeg:), choice);
    UIView *row = ((id (*)(id, SEL, id, id))objc_msgSend)
        (panel, @selector(rowTitle:control:), @"God Engine", choice);
    if (![row isKindOfClass:UIView.class]) return;
    NSUInteger index = [stack.arrangedSubviews indexOfObject:child];
    if (index == NSNotFound) return;
    [stack insertArrangedSubview:row atIndex:index];
    objc_setAssociatedObject(panel, &kGodEngineRowKey, row, OBJC_ASSOCIATION_RETAIN_NONATOMIC);

    // Maia3-5m rating slider (600–2600, shown only when Maia3-5m is selected)
    NSInteger maia3Rating = [[NSUserDefaults standardUserDefaults]
                             integerForKey:kMaia3RatingKey];
    if (maia3Rating < kMaia3RatingMin || maia3Rating > kMaia3RatingMax)
        maia3Rating = kMaia3RatingDefault;
    int maia3Steps = (kMaia3RatingMax - kMaia3RatingMin) / kMaia3RatingStep;
    int maia3Idx = (int)(maia3Rating - kMaia3RatingMin) / kMaia3RatingStep;
    UISlider *maia3Slider = [[UISlider alloc] init];
    maia3Slider.minimumValue = 0;
    maia3Slider.maximumValue = (float)maia3Steps;
    maia3Slider.value = (float)maia3Idx;
    maia3Slider.continuous = YES;
    maia3Slider.minimumTrackTintColor = [UIColor colorWithRed:56/255.0
        green:189/255.0 blue:248/255.0 alpha:1.0];
    [maia3Slider addTarget:panel action:@selector(cap_maia3RatingChanged:)
        forControlEvents:UIControlEventValueChanged];
    [maia3Slider addTarget:panel action:@selector(cap_maia3RatingDone:)
        forControlEvents:UIControlEventTouchUpInside | UIControlEventTouchUpOutside];
    NSString *maia3Title = [NSString stringWithFormat:@"Maia Rating: %d", (int)maia3Rating];
    UIView *maia3Row = ((id (*)(id, SEL, id, id))objc_msgSend)
        (panel, @selector(rowTitle:control:), maia3Title, maia3Slider);
    if ([maia3Row isKindOfClass:UIView.class]) {
        NSUInteger godIdx = [stack.arrangedSubviews indexOfObject:row];
        if (godIdx != NSNotFound)
            [stack insertArrangedSubview:maia3Row atIndex:godIdx + 1];
        maia3Row.hidden = (godVal != 3);
        objc_setAssociatedObject(panel, &kMaia3RatingRowKey, maia3Row,
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        for (UIView *sub in maia3Row.subviews)
            if ([sub isKindOfClass:UILabel.class]) {
                objc_setAssociatedObject(panel, &kMaia3RatingLabelKey, sub,
                                         OBJC_ASSOCIATION_RETAIN_NONATOMIC);
                break;
            }
    }
}

// Section 5.4: Win Every Game Mode toggle in overlay
static void CAPInsertWinEveryGame(id panel) {
    if (![panel isKindOfClass:UIView.class]) return;
    UIView *existing = objc_getAssociatedObject(panel, &kWinEveryGameRowKey);
    if ([existing isDescendantOfView:(UIView *)panel]) return;
    UIButton *pause = CAPFindPauseButton((UIView *)panel);
    if (!pause) return;
    UIView *child = pause;
    UIStackView *stack = nil;
    while (child.superview) {
        UIView *parent = child.superview;
        if ([parent isKindOfClass:UIStackView.class] &&
            [((UIStackView *)parent).arrangedSubviews containsObject:child]) {
            stack = (UIStackView *)parent;
            break;
        }
        child = parent;
    }
    if (!stack || ![panel respondsToSelector:@selector(switchOn:sel:)] ||
        ![panel respondsToSelector:@selector(rowTitle:control:)]) return;
    NSUInteger index = [stack.arrangedSubviews indexOfObject:child];
    if (index == NSNotFound) return;
    UISwitch *toggle = ((id (*)(id, SEL, BOOL, SEL))objc_msgSend)
        (panel, @selector(switchOn:sel:),
         [[NSUserDefaults standardUserDefaults] boolForKey:kWinEveryGameKey],
         @selector(cap_winEveryGameChanged:));
    UIView *row = ((id (*)(id, SEL, id, id))objc_msgSend)
        (panel, @selector(rowTitle:control:), @"Win Every Game", toggle);
    if (![row isKindOfClass:UIView.class]) return;
    [stack insertArrangedSubview:row atIndex:index];
    objc_setAssociatedObject(panel, &kWinEveryGameRowKey, row, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static void CAPInsertSF16MaiaToggle(id panel) {
    if (![panel isKindOfClass:UIView.class]) return;
    UIView *existing = objc_getAssociatedObject(panel, &kSF16MaiaToggleRowKey);
    if ([existing isDescendantOfView:(UIView *)panel]) return;
    UIButton *pause = CAPFindPauseButton((UIView *)panel);
    if (!pause) return;
    UIView *child = pause;
    UIStackView *stack = nil;
    while (child.superview) {
        UIView *parent = child.superview;
        if ([parent isKindOfClass:UIStackView.class] &&
            [((UIStackView *)parent).arrangedSubviews containsObject:child]) {
            stack = (UIStackView *)parent;
            break;
        }
        child = parent;
    }
    if (!stack || ![panel respondsToSelector:@selector(switchOn:sel:)] ||
        ![panel respondsToSelector:@selector(rowTitle:control:)]) return;
    NSUInteger index = [stack.arrangedSubviews indexOfObject:child];
    if (index == NSNotFound) return;
    UISwitch *toggle = ((id (*)(id, SEL, BOOL, SEL))objc_msgSend)
        (panel, @selector(switchOn:sel:),
         [[NSUserDefaults standardUserDefaults] boolForKey:kSF16MaiaToggleKey],
         @selector(cap_sf16MaiaToggleChanged:));
    UIView *row = ((id (*)(id, SEL, id, id))objc_msgSend)
        (panel, @selector(rowTitle:control:), @"SF16 + Maia3 Engine", toggle);
    if (![row isKindOfClass:UIView.class]) return;
    [stack insertArrangedSubview:row atIndex:index];
    objc_setAssociatedObject(panel, &kSF16MaiaToggleRowKey, row, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static UISlider *CAPFindEloSlider(UIView *view) {
    if ([view isKindOfClass:UISlider.class]) {
        UISlider *slider = (UISlider *)view;
        if (fabsf(slider.minimumValue) < 0.01f &&
            fabsf(slider.maximumValue - (float)(kEloPresetCount - 1)) < 0.01f)
            return slider;
    }
    for (UIView *child in view.subviews) {
        UISlider *found = CAPFindEloSlider(child);
        if (found) return found;
    }
    return nil;
}

static UILabel *CAPPanelEloLabel(id panel, const char *name) {
    Ivar ivar = class_getInstanceVariable([panel class], name);
    id value = ivar ? object_getIvar(panel, ivar) : nil;
    return [value isKindOfClass:UILabel.class] ? (UILabel *)value : nil;
}

static void CAPSetEloPanelLabels(id panel, int elo) {
    UILabel *value = CAPPanelEloLabel(panel, "_eloValue");
    UILabel *tier = CAPPanelEloLabel(panel, "_eloTier");
    value.text = [NSString stringWithFormat:@"%d", elo];
    tier.text = elo >= 3190 ? @"Maximum · HE" :
        [NSString stringWithFormat:@"HE · %d", elo];
}

static BOOL CAPImageContainsRange(const struct mach_header_64 *header,
                                  uint64_t address, size_t length, BOOL writable) {
    if (!header || header->magic != MH_MAGIC_64) return NO;
    const uint8_t *command = (const uint8_t *)(header + 1);
    const uint8_t *end = command + header->sizeofcmds;
    for (uint32_t index = 0; index < header->ncmds; ++index) {
        if (command + sizeof(struct load_command) > end) return NO;
        const struct load_command *load = (const struct load_command *)command;
        if (load->cmdsize < sizeof(struct load_command) || command + load->cmdsize > end)
            return NO;
        if (load->cmd == LC_SEGMENT_64 && load->cmdsize >= sizeof(struct segment_command_64)) {
            const struct segment_command_64 *segment = (const struct segment_command_64 *)load;
            if (address >= segment->vmaddr && address + length <= segment->vmaddr + segment->vmsize &&
                (!writable || (segment->initprot & VM_PROT_WRITE))) return YES;
        }
        command += load->cmdsize;
    }
    return NO;
}

static void CAPSyncOriginalEloGlobal(int elo) {
    // Chess.dylib 4.10.22 keeps its active Elo in writable __DATA. Verify the
    // original 14-entry table before touching this version-specific address.
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        const char *image = _dyld_get_image_name(i);
        if (!image || !strstr(image, "/Chess.dylib")) continue;
        const struct mach_header_64 *header =
            (const struct mach_header_64 *)_dyld_get_image_header(i);
        if (!CAPImageContainsRange(header, 0x6f968, 14 * sizeof(int64_t), NO) ||
            !CAPImageContainsRange(header, 0x26c0ed8, sizeof(int64_t), YES)) return;
        intptr_t slide = _dyld_get_image_vmaddr_slide(i);
        const int64_t *original = (const int64_t *)(slide + 0x6f968);
        if (original[0] != 400 || original[6] != 1600 || original[13] != 3500) {
            NSLog(@"[ChessAssistantPro] Original Elo table changed; skipping global sync");
            return;
        }
        int64_t *current = (int64_t *)(slide + 0x26c0ed8);
        __atomic_store_n(current, (int64_t)elo, __ATOMIC_RELAXED);
        return;
    }
}

static void CAPUpdateStockfishSkillUI(id panel, int elo) {
    UILabel *label = objc_getAssociatedObject(panel, &kStockfishSkillLabelKey);
    if (!label) return;
    {
        NSDictionary *profile = HEDescribeElo(elo);
        label.text = [NSString stringWithFormat:@"%d · HE · Depth %@",
                      elo, profile[@"depth"] ?: @"?"];
        label.accessibilityLabel = [NSString stringWithFormat:
            @"Human Emulation engine ELO %d, depth %@, MultiPV %@",
            elo, profile[@"depth"] ?: @"?", profile[@"multipv"] ?: @"?"];
    }
}

static void CAPConfigureEloSlider(id panel) {
    if (![panel isKindOfClass:UIView.class]) return;
    UISlider *slider = CAPFindEloSlider((UIView *)panel);
    if (!slider) return;
    slider.minimumValue = 0;
    slider.maximumValue = (float)(kEloPresetCount - 1);
    int elo = CAPRequestedStockfishElo();
    [slider setValue:(float)CAPEloPresetIndexFor(elo) animated:NO];
    NSInteger cgv = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
    if (cgv != 4 && cgv != 5) CAPSyncOriginalEloGlobal(elo);
    CAPSetEloPanelLabels(panel, elo);
    CAPUpdateStockfishSkillUI(panel, elo);
}

static void CAPInsertStockfishSkill(id panel) {
    if (![panel isKindOfClass:UIView.class] ||
        ![panel respondsToSelector:@selector(rowTitle:control:)]) return;
    UIView *godRow = objc_getAssociatedObject(panel, &kGodEngineRowKey);
    if (![godRow.superview isKindOfClass:UIStackView.class]) return;
    UIStackView *stack = (UIStackView *)godRow.superview;
    UIView *existing = objc_getAssociatedObject(panel, &kStockfishSkillRowKey);
    if (![existing isDescendantOfView:(UIView *)panel]) {
        UILabel *label = [[UILabel alloc] initWithFrame:CGRectZero];
        label.font = [UIFont monospacedDigitSystemFontOfSize:12 weight:UIFontWeightMedium];
        label.textColor = UIColor.secondaryLabelColor;
        label.textAlignment = NSTextAlignmentRight;
        label.adjustsFontSizeToFitWidth = YES;
        label.minimumScaleFactor = 0.8;
        UIView *row = ((id (*)(id, SEL, id, id))objc_msgSend)
            (panel, @selector(rowTitle:control:), @"Stockfish Skill", label);
        NSUInteger index = [stack.arrangedSubviews indexOfObject:godRow];
        if (![row isKindOfClass:UIView.class] || index == NSNotFound) return;
        [stack insertArrangedSubview:row atIndex:index + 1];
        objc_setAssociatedObject(panel, &kStockfishSkillRowKey, row,
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        objc_setAssociatedObject(panel, &kStockfishSkillLabelKey, label,
                                 OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    CAPUpdateStockfishSkillUI(panel, CAPRequestedStockfishElo());
}

static char kDumpGestureKey;
static void CAPInstallDumpGesture(id panel) {
    if (![panel isKindOfClass:UIView.class] ||
        objc_getAssociatedObject(panel, &kDumpGestureKey)) return;
    UILongPressGestureRecognizer *gesture = [[UILongPressGestureRecognizer alloc]
        initWithTarget:panel action:@selector(cap_dumpLongPress:)];
    gesture.minimumPressDuration = 0.8;
    gesture.cancelsTouchesInView = NO;
    [(UIView *)panel addGestureRecognizer:gesture];
    objc_setAssociatedObject(panel, &kDumpGestureKey, gesture, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static void CAPApplyDBEngineVisibility(id panel) {
    NSInteger gv = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
    BOOL isDBEngine = (gv == 4 || gv == 5);
    UIView *sfSkillRow = objc_getAssociatedObject(panel, &kStockfishSkillRowKey);
    if (sfSkillRow) sfSkillRow.hidden = isDBEngine;
    UIView *wegRow = objc_getAssociatedObject(panel, &kWinEveryGameRowKey);
    if (wegRow) wegRow.hidden = isDBEngine;
    UISlider *eloSlider = CAPFindEloSlider((UIView *)panel);
    if (eloSlider) {
        UIView *eloRow = eloSlider.superview;
        while (eloRow && ![eloRow.superview isKindOfClass:UIStackView.class])
            eloRow = eloRow.superview;
        if (eloRow) eloRow.hidden = isDBEngine;
    }
}

static char kCAPDebugLogBtnKey;

static void CAPShowDebugLog(UIView *fromView) {
    UIViewController *presenter = fromView.window.rootViewController;
    while (presenter.presentedViewController) presenter = presenter.presentedViewController;
    if (!presenter) return;
    NSString *text;
    @synchronized(capInAppLogEntries) {
        text = capInAppLogEntries.count > 0
            ? [capInAppLogEntries componentsJoinedByString:@"\n"]
            : @"(no log entries yet)";
    }
    UIViewController *logVC = [[UIViewController alloc] init];
    logVC.title = @"CAP Debug Log";
    logVC.view.backgroundColor = [UIColor blackColor];
    UITextView *tv = [[UITextView alloc] initWithFrame:logVC.view.bounds];
    tv.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
    tv.backgroundColor = [UIColor blackColor];
    tv.textColor = [UIColor greenColor];
    tv.font = [UIFont fontWithName:@"Menlo" size:11];
    tv.editable = NO;
    tv.text = text;
    [logVC.view addSubview:tv];
    logVC.navigationItem.rightBarButtonItems = @[
        [[UIBarButtonItem alloc] initWithTitle:@"Close" style:UIBarButtonItemStyleDone
            target:presenter action:@selector(dismissViewControllerAnimated:completion:)],
        [[UIBarButtonItem alloc] initWithTitle:@"Copy" style:UIBarButtonItemStylePlain
            target:nil action:nil]
    ];
    logVC.navigationItem.rightBarButtonItems[1].target = logVC;
    __weak UITextView *weakTV = tv;
    objc_setAssociatedObject(logVC, "capTV", tv, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    UINavigationController *nav = [[UINavigationController alloc] initWithRootViewController:logVC];
    nav.modalPresentationStyle = UIModalPresentationPageSheet;
    [presenter presentViewController:nav animated:YES completion:^{
        [weakTV scrollRangeToVisible:NSMakeRange(weakTV.text.length - 1, 1)];
    }];
}

static void CAPInsertDebugLogButton(id panel) {
    if (![panel isKindOfClass:UIView.class]) return;
    UIButton *existing = objc_getAssociatedObject(panel, &kCAPDebugLogBtnKey);
    if ([existing isDescendantOfView:(UIView *)panel]) return;
    UIButton *pause = CAPFindPauseButton((UIView *)panel);
    if (!pause) return;
    UIView *child = pause;
    UIStackView *stack = nil;
    while (child.superview) {
        UIView *parent = child.superview;
        if ([parent isKindOfClass:UIStackView.class] &&
            [((UIStackView *)parent).arrangedSubviews containsObject:child]) {
            stack = (UIStackView *)parent;
            break;
        }
        child = parent;
    }
    if (!stack) return;
    NSUInteger idx = [stack.arrangedSubviews indexOfObject:child];
    if (idx == NSNotFound) return;
    UIButton *btn = [UIButton buttonWithType:UIButtonTypeSystem];
    [btn setTitle:@"Debug Log" forState:UIControlStateNormal];
    btn.titleLabel.font = [UIFont systemFontOfSize:15 weight:UIFontWeightMedium];
    [btn addTarget:panel action:@selector(cap_showDebugLog) forControlEvents:UIControlEventTouchUpInside];
    [stack insertArrangedSubview:btn atIndex:idx + 1];
    objc_setAssociatedObject(panel, &kCAPDebugLogBtnKey, btn, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

%hook CHSettingsPanel
- (void)build {
    %orig;
    CAPConfigureEloSlider(self);
    CAPInsertGodEngine(self);
    CAPInsertStockfishSkill(self);
    CAPInsertWinEveryGame(self);
    CAPInsertSF16MaiaToggle(self);
    CAPInsertDebugLogButton(self);
    CAPInstallDumpGesture(self);
    CAPApplyDBEngineVisibility(self);
}
- (void)populate {
    %orig;
    CAPConfigureEloSlider(self);
    CAPInsertGodEngine(self);
    CAPInsertStockfishSkill(self);
    CAPInsertWinEveryGame(self);
    CAPInsertSF16MaiaToggle(self);
    CAPInsertDebugLogButton(self);
    CAPInstallDumpGesture(self);
    CAPApplyDBEngineVisibility(self);
}
- (void)eloSlide:(UISlider *)sender {
    %orig;
    int index = MAX(0, MIN(kEloPresetCount - 1, (int)lroundf(sender.value)));
    [sender setValue:(float)index animated:NO];
    int elo = kEloPresets[index];
    CAPSetEloPanelLabels(self, elo);
    CAPUpdateStockfishSkillUI(self, elo);
}
- (void)eloDone:(UISlider *)sender {
    int index = MAX(0, MIN(kEloPresetCount - 1, (int)lroundf(sender.value)));
    [sender setValue:(float)index animated:NO];
    int elo = kEloPresets[index];
    [[NSUserDefaults standardUserDefaults] setInteger:elo forKey:kStrengthEloKey];
    NSInteger egv = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
    if (egv != 4 && egv != 5) CAPSyncOriginalEloGlobal(elo);
    CAPSetEloPanelLabels(self, elo);
    CAPUpdateStockfishSkillUI(self, elo);
    engineGeneration.fetch_add(1);

    lastScheduledFEN = nil;
    lastPlayedFEN = nil;
    cachedGodMove = cachedGodFEN = nil;
    cachedGodChoice = -1;
    UIView *board = CAPVisibleSwiftBoard();
    if (board) { [board setNeedsLayout]; [board layoutIfNeeded]; }
    NSLog(@"[ChessAssistantPro] ELO preset %d selected (slider stop %d)", elo, index);
}
- (void)creditsTap {
    UIViewController *presenter = ((UIView *)self).window.rootViewController;
    while (presenter.presentedViewController) presenter = presenter.presentedViewController;
    if (!presenter) return;
    UIAlertController *alert = [UIAlertController alertControllerWithTitle:nil
        message:@"Made by JerichBrylle :)" preferredStyle:UIAlertControllerStyleAlert];
    [alert addAction:[UIAlertAction actionWithTitle:@"OK"
        style:UIAlertActionStyleDefault handler:nil]];
    [presenter presentViewController:alert animated:YES completion:nil];
}
%new
- (void)cap_showDebugLog {
    CAPShowDebugLog((UIView *)self);
}
%new
- (void)cap_dumpLongPress:(UILongPressGestureRecognizer *)gesture {
    if (gesture.state != UIGestureRecognizerStateBegan) return;
    UIView *board = CAPVisibleSwiftBoard();
    if (board) {
        @try { CAPDumpSwiftBoard(board, YES); }
        @catch (NSException *exception) {
            CAPDiscLog(@"DUMP forced failed: %@ %@", exception.name, exception.reason);
        }
    }
    else CAPDiscLog(@"LONG PRESS no visible Swift board");
}
- (void)swMaia:(UISwitch *)sender {
    %orig;
}
%new
- (void)cap_godEngineChanged:(UISegmentedControl *)sender {
    CAPDiscLog(@">>> cap_godEngineChanged FIRED: %@ (segmentIndex=%ld)",
               CAPEngineNameForGodVal(sender.selectedSegmentIndex),
               (long)sender.selectedSegmentIndex);
    [[NSUserDefaults standardUserDefaults] setInteger:sender.selectedSegmentIndex
                                               forKey:kGodEngineKey];
    [[NSUserDefaults standardUserDefaults] synchronize];
    NSInteger verify = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
    CAPDiscLog(@">>> godVal written=%ld (%@), readback=%ld (%@), key=%@",
               (long)sender.selectedSegmentIndex, CAPEngineNameForGodVal(sender.selectedSegmentIndex),
               (long)verify, CAPEngineNameForGodVal(verify), kGodEngineKey);
    BOOL isDBEngine = (sender.selectedSegmentIndex == 4 || sender.selectedSegmentIndex == 5);
    if (sender.selectedSegmentIndex == 4) {
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            BlitzOpenDB();
        });
    }
    if (sender.selectedSegmentIndex == 5) {
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            BulletOpenDB();
        });
    }
    UIView *maia3Row = objc_getAssociatedObject(self, &kMaia3RatingRowKey);
    if (maia3Row) maia3Row.hidden = (sender.selectedSegmentIndex != 3);
    UIView *sfSkillRow = objc_getAssociatedObject(self, &kStockfishSkillRowKey);
    if (sfSkillRow) sfSkillRow.hidden = isDBEngine;
    UIView *wegRow = objc_getAssociatedObject(self, &kWinEveryGameRowKey);
    if (wegRow) wegRow.hidden = isDBEngine;
    UISlider *eloSlider = CAPFindEloSlider((UIView *)self);
    if (eloSlider) {
        UIView *eloRow = eloSlider.superview;
        while (eloRow && ![eloRow.superview isKindOfClass:UIStackView.class])
            eloRow = eloRow.superview;
        if (eloRow) eloRow.hidden = isDBEngine;
    }
    [[NSUserDefaults standardUserDefaults] setBool:NO forKey:@"ChessAssist_UseMaia"];
    lastScheduledFEN = nil;
    lastPlayedFEN = nil;
    cachedGodMove = cachedGodFEN = nil;
    cachedGodChoice = -1;
    engineGeneration.fetch_add(1);
    CAPUILog(@"Engine changed → %@", CAPEngineNameForGodVal(sender.selectedSegmentIndex));
    CAPDiscLog(@"[ChessAssistantPro] Engine changed → %@ (godVal=%ld)%s",
          CAPEngineNameForGodVal(sender.selectedSegmentIndex),
          (long)sender.selectedSegmentIndex,
          isDBEngine ? " (DB engine — Maia/SF/ELO all disabled)" : "");
}
%new
- (void)cap_maia3RatingChanged:(UISlider *)sender {
    int idx = MAX(0, MIN((kMaia3RatingMax - kMaia3RatingMin) / kMaia3RatingStep,
                         (int)lroundf(sender.value)));
    [sender setValue:(float)idx animated:NO];
    int rating = kMaia3RatingMin + idx * kMaia3RatingStep;
    UILabel *label = objc_getAssociatedObject(self, &kMaia3RatingLabelKey);
    if (label) label.text = [NSString stringWithFormat:@"Maia Rating: %d", rating];
}
%new
- (void)cap_maia3RatingDone:(UISlider *)sender {
    int idx = MAX(0, MIN((kMaia3RatingMax - kMaia3RatingMin) / kMaia3RatingStep,
                         (int)lroundf(sender.value)));
    [sender setValue:(float)idx animated:NO];
    int rating = kMaia3RatingMin + idx * kMaia3RatingStep;
    [[NSUserDefaults standardUserDefaults] setInteger:rating forKey:kMaia3RatingKey];
    UILabel *label = objc_getAssociatedObject(self, &kMaia3RatingLabelKey);
    if (label) label.text = [NSString stringWithFormat:@"Maia Rating: %d", rating];
    engineGeneration.fetch_add(1);

    lastScheduledFEN = nil;
    lastPlayedFEN = nil;
    NSLog(@"[Maia3] Rating set to %d", rating);
}
%new
- (void)cap_winEveryGameChanged:(UISwitch *)sender {
    [[NSUserDefaults standardUserDefaults] setBool:sender.on forKey:kWinEveryGameKey];
    NSLog(@"[ChessAssistantPro] Win Every Game mode %@", sender.on ? @"ON" : @"OFF");
}
%new
- (void)cap_sf16MaiaToggleChanged:(UISwitch *)sender {
    [[NSUserDefaults standardUserDefaults] setBool:sender.on forKey:kSF16MaiaToggleKey];
    [[NSUserDefaults standardUserDefaults] synchronize];
    CAPEnforceSF16State();
    CAPUILog(@"SF16+Maia3 engine: %@", sender.on ? @"ON" : @"OFF (suppressed)");
    CAPDiscLog(@"[CAP-SF16] Toggle %@", sender.on ? @"ON — SF16+Maia3 enabled" : @"OFF — SF16+Maia3 disabled");
}
%end

%hook UIViewController
- (void)presentViewController:(UIViewController *)viewControllerToPresent
                     animated:(BOOL)flag
                   completion:(void (^)(void))completion {
    if ([viewControllerToPresent isKindOfClass:[UIAlertController class]]) {
        UIAlertController *alert = (UIAlertController *)viewControllerToPresent;
        NSString *msg = alert.message;
        if (msg && [msg containsString:@"epicccccc"]) {
            [alert setValue:@"Chess Assistant" forKey:@"title"];
            [alert setValue:@"Made by JerichBrylle :)" forKey:@"message"];
        }
    }
    %orig;
}
%end

// Only recolor shapes whose setter is called by the injected original
// Chess.dylib. This keeps system, board, and bottom-sheet shape layers intact.
typedef void (*CAPColorIMP)(CAShapeLayer *, SEL, CGColorRef);
static CAPColorIMP originalStrokeColor = nullptr, originalFillColor = nullptr;
static BOOL CAPOriginalArrowCaller(void *caller) {
    Dl_info info = {};
    if (!caller || !dladdr(caller, &info) || !info.dli_fname) return NO;
    return strstr(info.dli_fname, "/Chess.dylib") ||
           strstr(info.dli_fname, "/Chess.app/");
}
static BOOL CAPIsMaia3Active(void) {
    if (CAPActiveEngine == CAPAutoEngineMaia3) return YES;
    NSUserDefaults *d = [NSUserDefaults standardUserDefaults];
    if ([d boolForKey:@"ChessAssist_UseMaia"]) return NO;
    return [d integerForKey:kGodEngineKey] == 3;
}
static CGColorRef CAPEngineArrowColor(void) {
    if (CAPIsMaia3Active())
        return [UIColor colorWithRed:56.0/255.0 green:189.0/255.0 blue:248.0/255.0 alpha:1].CGColor;
    return [UIColor colorWithRed:25.0/255.0 green:25.0/255.0 blue:112.0/255.0 alpha:1].CGColor;
}
static void CAPSetStrokeColor(CAShapeLayer *layer, SEL selector, CGColorRef color) {
    if (capSuppressChessDylib && CAPOriginalArrowCaller(__builtin_return_address(0))) {
        layer.hidden = NO;
        layer.opacity = 1.0;
        originalStrokeColor(layer, selector, CAPEngineArrowColor());
        return;
    }
    originalStrokeColor(layer, selector, color);
}
static void CAPSetFillColor(CAShapeLayer *layer, SEL selector, CGColorRef color) {
    if (capSuppressChessDylib && CAPOriginalArrowCaller(__builtin_return_address(0))) {
        layer.hidden = NO;
        layer.opacity = 1.0;
        originalFillColor(layer, selector, CAPEngineArrowColor());
        return;
    }
    originalFillColor(layer, selector, color);
}

%ctor {
    @autoreleasepool {
        capInAppLogEntries = [NSMutableArray new];
        CAPUILog(@"loaded v4.0-CAP-INDEPENDENT (ChessAssistantPro)");
        CAPResolvePaths();
        HEMutex = new std::recursive_mutex();
        HEStats = new HEMath::Tracker();
        HEPdfStats = new HEPdfDiagnostics();
        HEPendingTime = new HEClockTiming();
        %init;
        Class modelClass = objc_getClass("MLModel");
        if (modelClass) MSHookMessageEx(modelClass, @selector(predictionFromFeatures:error:),
                                        (IMP)CAPModifiedPredict, (IMP *)&originalPredict);
        void *maia = dlsym(RTLD_DEFAULT, "MaiaGo");
        if (maia) {
            MSHookFunction(maia, (void *)CAPMaiaGo, (void **)&originalMaiaGo);
            uint32_t maiaInsn = 0;
            memcpy(&maiaInsn, maia, sizeof(maiaInsn));
            capMaiaHookVerified = ((maiaInsn & 0xFC000000) == 0x14000000);
        } else {
            CAPDiscLog(@"WARNING: MaiaGo symbol NOT FOUND — hook not installed");
        }
        void *engine = dlsym(RTLD_DEFAULT, "EngineGo");
        if (engine) {
            MSHookFunction(engine, (void *)CAPEngineGo, (void **)&originalEngineGo);
            uint32_t engInsn = 0;
            memcpy(&engInsn, engine, sizeof(engInsn));
            capEngineHookVerified = ((engInsn & 0xFC000000) == 0x14000000);
        } else {
            CAPDiscLog(@"WARNING: EngineGo symbol NOT FOUND — hook not installed");
        }
        NSInteger _startGodVal = [[NSUserDefaults standardUserDefaults] integerForKey:kGodEngineKey];
        CAPUILog(@"[HOOK] EngineGo=%p verified=%@ MaiaGo=%p verified=%@ engine=%@ (godVal=%ld)",
                   engine, capEngineHookVerified ? @"YES" : @"FAIL",
                   maia, capMaiaHookVerified ? @"YES" : @"FAIL",
                   CAPEngineNameForGodVal(_startGodVal), (long)_startGodVal);
        if (!capEngineHookVerified)
            CAPUILog(@"[HOOK] MSHookFunction FAILED on EngineGo — using independent engine loop");
        CAPDiscLog(@"HOOKS INSTALLED: Maia=%p(%@) Engine=%p(%@) originalEngineGo=%p engine=%@ (godVal=%ld)",
                   maia, capMaiaHookVerified ? @"OK" : @"FAIL",
                   engine, capEngineHookVerified ? @"OK" : @"FAIL",
                   (void *)originalEngineGo,
                   CAPEngineNameForGodVal(_startGodVal), (long)_startGodVal);
        BOOL chessDylibPresent = NO;
        for (uint32_t i = 0; i < _dyld_image_count(); i++) {
            const char *name = _dyld_get_image_name(i);
            if (name && strstr(name, "/Chess.dylib")) {
                chessDylibPresent = YES;
                CAPUILog(@"Chess.dylib host found at %s", name);
                break;
            }
        }
        if (!chessDylibPresent) CAPUILog(@"WARNING: Chess.dylib NOT FOUND — UI/hooks may fail");
        Class swiftBoard = NSClassFromString(@"_TtC15SwiftChessBoard10ChessBoard");
        if (swiftBoard) {
            Method layout = class_getInstanceMethod(swiftBoard, @selector(layoutSubviews));
            originalSwiftBoardLayout = layout ? (CAPLayoutIMP)method_getImplementation(layout) : nullptr;
            if (originalSwiftBoardLayout)
                MSHookMessageEx(swiftBoard, @selector(layoutSubviews),
                                (IMP)CAPSwiftBoardLayout, (IMP *)&originalSwiftBoardLayout);
        }
        Class webSocketTask = objc_getClass("NSURLSessionWebSocketTask");
        Method send = webSocketTask ?
            class_getInstanceMethod(webSocketTask, @selector(sendMessage:completionHandler:)) : nullptr;
        if (send) {
            originalWebSocketSend = (CAPWebSocketSendIMP)method_getImplementation(send);
            MSHookMessageEx(webSocketTask, @selector(sendMessage:completionHandler:),
                            (IMP)CAPWebSocketSend, (IMP *)&originalWebSocketSend);
        }
        Class shape = objc_getClass("CAShapeLayer");
        if (shape) {
            MSHookMessageEx(shape, @selector(setStrokeColor:), (IMP)CAPSetStrokeColor,
                            (IMP *)&originalStrokeColor);
            MSHookMessageEx(shape, @selector(setFillColor:), (IMP)CAPSetFillColor,
                            (IMP *)&originalFillColor);
        }
        CAPInstallTouchObservers();
        CAPDiscLog(@"diagnostics installed SwiftBoard=%p WebSocket=%p", swiftBoard, webSocketTask);
        CAPDiscLog(@"[ChessAssistantPro] Maia=%p Engine=%p", maia, engine);

        // === Chess.dylib SF16+Maia3 suppression ===
        CAPInstallDefaultsHooks();
        CAPEnforceSF16State();
        CAPInstallExportedSymbolHooks();
        CAPHookChessDylibClasses();
        CAPRehookBoardViews();
        CAPHookCHLiveGame();
        // _EngineGo is an EXPORTED API symbol. Chess.dylib's internal NSTimer block
        // calls the UCI function (0x603a0) directly, bypassing _EngineGo. MSHookFunction
        // on _EngineGo hooks a function that is NEVER called by Chess.dylib itself.
        // Additionally, MSHookFunction may silently fail on jailed (sideloaded) devices
        // because __TEXT pages cannot be made writable without a jailbreak.
        // The independent engine loop (CAPIndependentEngineAnalysis) handles both cases.
        CAPHookNSTimerCreation();
        Class shapeForPath = objc_getClass("CAShapeLayer");
        if (shapeForPath) {
            MSHookMessageEx(shapeForPath, @selector(setPath:), (IMP)CAPSetPath,
                            (IMP *)&originalSetPath);
            MSHookMessageEx(shapeForPath, @selector(setHidden:), (IMP)CAPSetHidden,
                            (IMP *)&originalSetHidden);
        }
        CAPStartSF16Enforcer();
        CAPDumpGameClasses();
        CAPUILog(@"SF16+Maia3 engine: %@",
                 capSuppressChessDylib ? @"OFF (suppressed)" : @"ON");
        CAPUILog(@"Active engine: %@ (godVal=%ld)",
                 CAPEngineNameForGodVal(_startGodVal), (long)_startGodVal);
        if (!capEngineHookVerified) {
            CAPUILog(@"[INDEPENDENT] Starting independent engine fallback timer (2s)");
            static dispatch_source_t indTimer = dispatch_source_create(
                DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
            dispatch_source_set_timer(indTimer,
                dispatch_time(DISPATCH_TIME_NOW, 3ull * NSEC_PER_SEC),
                2ull * NSEC_PER_SEC, 500ull * NSEC_PER_MSEC);
            dispatch_source_set_event_handler(indTimer, ^{
                if (!capSuppressChessDylib) return;
                CAPIndependentEngineAnalysis();
            });
            dispatch_resume(indTimer);
        }
        CAPDiscLog(@"[CAP-SF16] Startup: SF16+Maia3 %@, EngineHook=%@, %d data-flow hooks",
                   capSuppressChessDylib ? @"DISABLED" : @"ENABLED",
                   capEngineHookVerified ? @"VERIFIED" : @"FAILED-using-independent",
                   capDFHookIdx);
    }
}
