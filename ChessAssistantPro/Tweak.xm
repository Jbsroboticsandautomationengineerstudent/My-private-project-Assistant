#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <CoreML/CoreML.h>
#import <objc/runtime.h>
#import <mach-o/dyld.h>
#import <mach-o/loader.h>
// The host provides this CydiaSubstrate symbol. Keep the link contract
// minimal so the build does not require a second copy of the framework.
extern "C" void MSHookMessageEx(Class, SEL, IMP, IMP *);
#include <atomic>
#include <mutex>
#include "CAPMaiaEngine.hpp"

// Only the two direct calls in the verified ARM64 image participate.
// All other Objective-C messages keep their original behavior.
static uintptr_t capImage;
static constexpr uintptr_t capTextSize = 0x78000;
static_assert(std::atomic<bool>::is_always_lock_free);
static std::atomic<bool> capEnabled{false};
static std::atomic<uint64_t> capGeneration{1};
static thread_local bool capInMaiaHook = false;
static NSMutableArray<NSString *> *capInAppLogEntries;

static void CAPUILog(NSString *line) {
    @synchronized (capInAppLogEntries) {
        if (capInAppLogEntries.count >= 200) [capInAppLogEntries removeObjectAtIndex:0];
        [capInAppLogEntries addObject:line];
    }
}

static uintptr_t CAPVerifiedImage() {
    static constexpr unsigned char uuid[] = {
        0xaa,0xe9,0xf8,0xd8,0x6b,0xb7,0x3c,0x68,0x81,0x8e,0xf7,0xe1,0x1b,0xaf,0xac,0xb4
    };
    for (uint32_t i = 0; i < _dyld_image_count(); ++i) {
        const char *path = _dyld_get_image_name(i);
        if (!path || !strrchr(path, '/') || strcmp(strrchr(path, '/'), "/Chess.dylib")) continue;
        const auto *h = reinterpret_cast<const mach_header_64 *>(_dyld_get_image_header(i));
        if (!h || h->magic != MH_MAGIC_64 || h->cputype != CPU_TYPE_ARM64) continue;
        const auto *p = reinterpret_cast<const uint8_t *>(h + 1);
        bool text = false, identity = false;
        size_t remaining = h->sizeofcmds;
        for (uint32_t j = 0; j < h->ncmds && remaining >= sizeof(load_command); ++j) {
            const auto *cmd = reinterpret_cast<const load_command *>(p);
            if (cmd->cmdsize < sizeof(load_command) || cmd->cmdsize > remaining) break;
            if (cmd->cmd == LC_SEGMENT_64 && cmd->cmdsize >= sizeof(segment_command_64)) {
                const auto *seg = reinterpret_cast<const segment_command_64 *>(p);
                if (!strncmp(seg->segname, "__TEXT", 16) && seg->vmaddr == 0 &&
                    seg->vmsize == capTextSize && seg->filesize >= 0x642cc) text = true;
            }
            if (cmd->cmd == LC_UUID && cmd->cmdsize >= sizeof(uuid_command) &&
                !memcmp(reinterpret_cast<const uuid_command *>(p)->uuid, uuid, sizeof(uuid)))
                identity = true;
            p += cmd->cmdsize;
            remaining -= cmd->cmdsize;
        }
        if (identity && text) {
            const auto *code = reinterpret_cast<const uint8_t *>(h);
            uint32_t fen, predict;
            memcpy(&fen, code + 0x5d364, 4);
            memcpy(&predict, code + 0x642c8, 4);
            if (fen == 0x94002e3f && predict == 0x9400165e) return reinterpret_cast<uintptr_t>(h);
        }
    }
    return 0;
}

struct CAPSnapshot {
    char fen[129]{};
    const char *className = nullptr;
    uint64_t generation = 0;
    cap::Clock::time_point at{};
};
static thread_local CAPSnapshot capPending;

// NSString is a class cluster. Keep each installed implementation's original
// IMP separate and copy the borrowed UTF8 bytes before the worker proceeds.
template<int Slot> struct CAPStringHook {
    static inline IMP original = nullptr;
    static const char *read(id object, SEL sel) {
        const auto caller = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
        const auto forward = reinterpret_cast<const char *(*)(id, SEL)>(original);
        const uintptr_t offset = caller - capImage;
        if (offset >= capTextSize || offset != 0x5d368 ||
            !capEnabled.load(std::memory_order_relaxed) || capInMaiaHook)
            return forward(object, sel);
        const auto bytes = forward(object, sel);
        capPending = {};
        if (bytes) {
                capPending.className = object_getClassName(object);
                capPending.generation = capGeneration.load();
                capPending.at = cap::Clock::now();
                const size_t n = strnlen(bytes, sizeof(capPending.fen));
                if (n < sizeof(capPending.fen)) memcpy(capPending.fen, bytes, n + 1);
        }
        return bytes;
    }
    static void install(Class cls) {
        MSHookMessageEx(cls, @selector(UTF8String), reinterpret_cast<IMP>(&read), &original);
    }
};

static void CAPInstallCapture() {
    // Use runtime samples rather than assuming a private Foundation class name.
    NSArray<NSString *> *samples = @[
        [NSString stringWithUTF8String:"4k3/8/8/8/8/8/8/4K3 w - - 0 1"],
        [NSMutableString stringWithString:@"4k3/8/8/8/8/8/8/4K3 w - - 0 1"],
        [NSString stringWithFormat:@"%@ %@ %@ - 0 1", @"4k3/8/8/8/8/8/8/4K3", @"b", @"-"],
        @"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    ];
    Class seen[4]{};
    int count = 0;
    for (NSString *s in samples) {
        Class cls = object_getClass(s);
        if (!cls || std::find(seen, seen + count, cls) != seen + count) continue;
        seen[count] = cls;
        switch (count++) {
            case 0: CAPStringHook<0>::install(cls); break;
            case 1: CAPStringHook<1>::install(cls); break;
            case 2: CAPStringHook<2>::install(cls); break;
            case 3: CAPStringHook<3>::install(cls); break;
        }
    }
}

using Provider = id<MLFeatureProvider>;
using Predict = Provider (*)(id, SEL, Provider, NSError **);
static IMP capPrediction;

static MLMultiArray *CAPArray(Provider features, NSString *key, NSArray<NSNumber *> *shape,
                              bool integer = false) {
    MLFeatureValue *v = [features featureValueForName:key];
    if (!v || v.type != MLFeatureTypeMultiArray) return nil;
    MLMultiArray *a = v.multiArrayValue;
    if (!a || ![a.shape isEqualToArray:shape] || a.strides.count != shape.count) return nil;
    if (integer ? a.dataType != MLMultiArrayDataTypeInt32 :
        (a.dataType != MLMultiArrayDataTypeFloat32 && a.dataType != MLMultiArrayDataTypeFloat16))
        return nil;
    NSInteger stride = 1;
    for (NSInteger i = (NSInteger)shape.count - 1; i >= 0; --i) {
        if (a.strides[i].integerValue != stride) return nil;
        stride *= shape[i].integerValue;
    }
    return a.count == stride ? a : nil;
}

template<size_t N> static bool CAPRead(MLMultiArray *a, std::array<float, N>& out) {
    if (!a || a.count != (NSInteger)N) return false;
    __block bool ok = false;
    const bool half = a.dataType == MLMultiArrayDataTypeFloat16;
    [a getBytesWithHandler:^(const void *bytes, NSInteger length) {
        if (!bytes || length < (NSInteger)(N * (half ? 2 : 4))) return;
        if (half) {
            const auto *src = static_cast<const __fp16 *>(bytes);
            for (size_t i = 0; i < N; ++i) out[i] = src[i];
        } else {
            std::memcpy(out.data(), bytes, N * sizeof(float));
        }
        ok = true;
    }];
    return ok;
}

template<size_t N> static MLMultiArray *CAPWrite(const std::array<float, N>& values,
                                                NSArray<NSNumber *> *shape,
                                                MLMultiArrayDataType type) {
    NSError *error = nil;
    MLMultiArray *a = [[MLMultiArray alloc] initWithShape:shape dataType:type error:&error];
    if (!a || error || a.count != (NSInteger)N) return nil;
    __block bool ok = false;
    const bool half = type == MLMultiArrayDataTypeFloat16;
    [a getMutableBytesWithHandler:^(void *bytes, NSInteger length, NSArray<NSNumber *> *strides) {
        if (!bytes || length < (NSInteger)(N * (half ? 2 : 4)) || strides.count != shape.count) return;
        NSInteger stride = 1;
        for (NSInteger i = (NSInteger)shape.count - 1; i >= 0; --i) {
            if (strides[i].integerValue != stride) return;
            stride *= shape[i].integerValue;
        }
        if (half) {
            auto *dst = static_cast<__fp16 *>(bytes);
            for (size_t i = 0; i < N; ++i) dst[i] = static_cast<__fp16>(values[i]);
        } else {
            std::memcpy(bytes, values.data(), N * sizeof(float));
        }
        ok = true;
    }];
    return ok ? a : nil;
}

static MLMultiArray *CAPRating(int elo) {
    NSError *error = nil;
    MLMultiArray *a = [[MLMultiArray alloc] initWithShape:@[@1] dataType:MLMultiArrayDataTypeInt32
                                                    error:&error];
    if (!a || error) return nil;
    a[0] = @(elo);
    return a;
}

static Provider CAPInput(const cap::Tokens& tokens, int selfElo, int oppoElo,
                         MLMultiArrayDataType type) {
    MLMultiArray *t = CAPWrite(tokens, @[@1,@64,@96], type);
    MLMultiArray *s = CAPRating(selfElo), *o = CAPRating(oppoElo);
    if (!t || !s || !o) return nil;
    NSError *err = nil;
    Provider fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
        @"tokens": [MLFeatureValue featureValueWithMultiArray:t],
        @"self_elo": [MLFeatureValue featureValueWithMultiArray:s],
        @"oppo_elo": [MLFeatureValue featureValueWithMultiArray:o]
    } error:&err];
    return err ? nil : fp;
}

static Provider CAPOutput(const cap::Prediction& p, MLMultiArrayDataType policyType,
                          MLMultiArrayDataType valueType) {
    MLMultiArray *moves = CAPWrite(p.moveLogits, @[@1,@4352], policyType);
    MLMultiArray *wdl = CAPWrite(p.valueLogits, @[@1,@3], valueType);
    if (!moves || !wdl) return nil;
    NSError *err = nil;
    Provider fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
        @"move_logits": [MLFeatureValue featureValueWithMultiArray:moves],
        @"value_logits": [MLFeatureValue featureValueWithMultiArray:wdl]
    } error:&err];
    return err ? nil : fp;
}

struct CAPStream {
    std::mutex mutex;
    cap::MaiaEngine engine;
    unsigned saved = 0;
    CAPStream() {
        cap::Settings cfg;
        arc4random_buf(&cfg.seed, sizeof(cfg.seed));
        engine = cap::MaiaEngine(cfg);
        NSDictionary *d = [NSUserDefaults.standardUserDefaults dictionaryForKey:@"CAP.Session.v1"];
        cap::SessionStats stats{[d[@"mean"] doubleValue], [d[@"form"] doubleValue], [d[@"games"] unsignedIntValue]};
        if (stats.meanLoss >= 0 && stats.meanLoss <= 1 && std::abs(stats.form) <= .2) {
            engine.restore(stats);
            saved = stats.games;
        }
    }
    void persist() {
        const auto s = engine.session();
        if (saved == s.games) return;
        [NSUserDefaults.standardUserDefaults setObject:@{
            @"mean": @(s.meanLoss), @"form": @(s.form), @"games": @(s.games)
        } forKey:@"CAP.Session.v1"];
        saved = s.games;
    }
    uint64_t generation = 0;
    __weak MLModel *model = nil;
};

struct CAPFallback {
    bool attempted = false;
    Provider original = nil;
    NSError *error = nil;
};

static void CAPReport(const cap::Result& r, const char *source, const char *observed,
                      cap::Clock::time_point start) {
    if (r.hit || !r.output) return;
    const auto& out = *r.output;
    if (out.ranked.empty()) {
        CAPUILog([NSString stringWithFormat:@"[MAIA-20L+] terminal=%d last=%s", int(out.terminal), observed]);
        return;
    }
    const auto& x = out.mind;
    static const char *styles[] = {"ATTACKER","SOLID_POSITIONAL","TACTICAL_GAMBITEER","CHAMELEON_MASTER","ENDGAME_GRINDER"};
    static const char *profiles[] = {"AGGR","SOLID","SHARP","ERRATIC"};
    const auto& pick = out.ranked.front();
    for (const auto& c : out.lines) {
        if (cap::Board::moveToIndex(c.move) != cap::Board::moveToIndex(pick.move)) continue;
        const double ms = std::chrono::duration<double,std::milli>(cap::Clock::now()-start).count();
        CAPUILog([NSString stringWithFormat:
            @"[MAIA-20L+] E=%d/%d V=%.3f H=%.2f T=%.2f st=%s ph=%s sty=%s opp=%s eco=%s/%s "
             "p=%d/%d/%d/%d raw=%s -> pick=%s(dEV=%.3f%s%s%s%s) %.2fms%s TV=%.3f last=%s fen=%s",
            x.elo,x.effective,out.expected,x.entropy,x.temperature,x.state(),x.phase(),
            styles[int(x.style)],profiles[int(x.opponent)],x.map.band,x.map.name(),
            r.calls[0],r.calls[1],r.calls[2],r.calls[3],out.raw.uci,pick.move.uci,c.loss,
            c.brilliant?" BRILL!":"",c.trick?" TRICK":"",c.miss?" MISS":"",c.forcedWin?" MATE":"",
            ms,r.expired?" deadline":"",x.divergence,observed,source ? source : "reconciled"]);
        break;
    }
}

static Provider CAPAnalyze(MLModel *model, SEL selector, Provider input,
                           const CAPSnapshot& snapshot, CAPFallback& fallback) {
    const auto start = cap::Clock::now();
    const auto generation = capGeneration.load();
    const auto original = reinterpret_cast<Predict>(capPrediction);
    MLModelDescription *desc = model.modelDescription;
    NSDictionary<NSString *, MLFeatureDescription *> *outputs = desc.outputDescriptionsByName;
    if (desc.inputDescriptionsByName.count != 3 || outputs.count != 2 ||
        input.featureNames.count != 3) return nil;
    MLMultiArrayConstraint *policy = outputs[@"move_logits"].multiArrayConstraint;
    MLMultiArrayConstraint *value = outputs[@"value_logits"].multiArrayConstraint;
    const auto floating = [](MLMultiArrayDataType type) {
        return type == MLMultiArrayDataTypeFloat32 || type == MLMultiArrayDataTypeFloat16;
    };
    if (![policy.shape isEqualToArray:@[@1,@4352]] || ![value.shape isEqualToArray:@[@1,@3]] ||
        !floating(policy.dataType) || !floating(value.dataType)) return nil;
    MLMultiArray *tokens = CAPArray(input, @"tokens", @[@1,@64,@96]);
    MLMultiArray *s = CAPArray(input, @"self_elo", @[@1], true);
    MLMultiArray *o = CAPArray(input, @"oppo_elo", @[@1], true);
    if (!tokens || !s || !o || !s[0] || !o[0]) return nil;
    const int selfElo = s[0].intValue, oppoElo = o[0].intValue;
    auto data = std::make_unique<cap::Tokens>();
    if (!CAPRead(tokens, *data)) return nil;

    static CAPStream stream;
    std::unique_lock<std::mutex> lock(stream.mutex, std::try_to_lock);
    if (!lock.owns_lock()) return nil; // No lock held while waiting on another request.
    if (stream.generation != generation || stream.model != model) {
        stream.engine.reset();
        stream.generation = generation;
        stream.model = model;
    }
    cap::Board fen{};
    const bool captured = snapshot.generation != 0;
    if (captured && (snapshot.generation != generation ||
        start - snapshot.at > stream.engine.budget() ||
        !cap::Board::tryFromFEN(snapshot.fen, fen))) return nil;
    const bool clocksProvided = captured &&
        std::count(snapshot.fen, snapshot.fen + sizeof(snapshot.fen), ' ') == 5;
    auto board = stream.engine.reconcile(*data, captured ? &fen : nullptr, clocksProvided);
    if (!board) return nil;
    const auto deadline = start + stream.engine.budget();
    const auto active = [&] { return capEnabled.load() && capGeneration.load() == generation; };
    bool firstCall = true;
    auto evaluate = [&](const cap::Tokens& t, int a, int b) -> std::unique_ptr<cap::Prediction> {
        @autoreleasepool {
            if (!active()) throw cap::InputRejected{};
            const bool root = firstCall && a == selfElo && b == oppoElo;
            firstCall = false;
            Provider features = root ? input : CAPInput(t, a, b, tokens.dataType);
            if (!features) throw cap::InputRejected{};
            NSError *err = nil;
            if (cap::Clock::now() >= deadline) throw cap::BudgetReached{};
            Provider raw = original(model, selector, features, &err);
            if (root) {
                fallback.original = raw;
                fallback.error = err;
                fallback.attempted = true;
            }
            if (!raw || err || !active()) return nullptr;
            MLMultiArray *moves = CAPArray(raw, @"move_logits", @[@1,@4352]);
            MLMultiArray *wdl = CAPArray(raw, @"value_logits", @[@1,@3]);
            if (!moves || !wdl || moves.dataType != policy.dataType || wdl.dataType != value.dataType)
                return nullptr;
            auto p = std::make_unique<cap::Prediction>();
            if (!CAPRead(moves, p->moveLogits) || !CAPRead(wdl, p->valueLogits)) return nullptr;
            return p;
        }
    };
    const auto r = stream.engine.analyze(*board, selfElo, oppoElo, evaluate, start);
    if (!active()) return nil;
    if (r.output && r.output->terminal != cap::Terminal::None) {
        // At 0x642E8 the host treats nil as no move. Do not invent a policy
        // or issue a model call after the draw/mate adjudication.
        fallback.attempted = true;
        fallback.error = [NSError errorWithDomain:@"CAP.Terminal" code:(NSInteger)r.output->terminal
            userInfo:@{NSLocalizedDescriptionKey: @"Terminal chess position"}];
    }
    Provider output = r.output && r.output->terminal == cap::Terminal::None
        ? CAPOutput(r.output->prediction, policy.dataType, value.dataType) : nil;
    if (!active()) return nil;
    if (!r.hit) stream.persist();
    CAPReport(r, snapshot.className, stream.engine.observedQuality(), start);
    return output;
}

static Provider CAPHookedPrediction(MLModel *model, SEL sel, Provider features, NSError **error) {
    const auto caller = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
    const auto original = reinterpret_cast<Predict>(capPrediction);
    if (!cap::routePrediction(caller - capImage, capEnabled.load(std::memory_order_relaxed)) ||
        capInMaiaHook) return original(model, sel, features, error);
    const CAPSnapshot snapshot = capPending;
    capPending = {};

    struct Guard {
        Guard() { capInMaiaHook = true; }
        ~Guard() { capInMaiaHook = false; }
    } guard;
    CAPFallback fallback;
    @autoreleasepool {
        @try {
            try {
                Provider output = CAPAnalyze(model, sel, features, snapshot, fallback);
                if (output) return output;
            } catch (...) {
                // Unwind temporary buffers, lock and engine callback safely.
            }
        } @catch (NSException *exception) {
            (void)exception;
        }
        if (fallback.attempted) {
            if (error) *error = fallback.error;
            return fallback.original;
        }
        return original(model, sel, features, error);
    }
}

static char kCAPDebugLogBtnKey;

static void CAPShowDebugLog(UIView *fromView) {
    UIViewController *presenter = fromView.window.rootViewController;
    while (presenter.presentedViewController) presenter = presenter.presentedViewController;
    if (!presenter || presenter.isBeingDismissed) return;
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
    tv.selectable = YES;
    tv.alwaysBounceVertical = YES;
    tv.frame = logVC.view.bounds;
    tv.text = text;
    [logVC.view addSubview:tv];
    __weak UIViewController *weakVC = logVC;
    UIAction *close = [UIAction actionWithHandler:^(UIAction *) {
        [weakVC dismissViewControllerAnimated:YES completion:nil];
    }];
    logVC.navigationItem.rightBarButtonItem =
        [[UIBarButtonItem alloc] initWithBarButtonSystemItem:UIBarButtonSystemItemClose primaryAction:close];
    UINavigationController *nav = [[UINavigationController alloc] initWithRootViewController:logVC];
    nav.modalPresentationStyle = UIModalPresentationPageSheet;
    [presenter presentViewController:nav animated:YES completion:^{
        if (tv.text.length) [tv scrollRangeToVisible:NSMakeRange(tv.text.length - 1, 1)];
    }];
}

static UIButton *CAPFindPauseButton(UIView *root) {
    if ([root isKindOfClass:UIButton.class]) {
        UIButton *b = (UIButton *)root;
        NSString *t = [b titleForState:UIControlStateNormal];
        if ([t containsString:@"ause"] || [t containsString:@"esume"] || [t containsString:@"ettings"])
            return b;
    }
    for (UIView *sub in root.subviews) {
        UIButton *found = CAPFindPauseButton(sub);
        if (found) return found;
    }
    return nil;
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
    __weak UIView *weakPanel = panel;
    [btn addAction:[UIAction actionWithHandler:^(UIAction *) {
        CAPShowDebugLog(weakPanel);
    }] forControlEvents:UIControlEventTouchUpInside];
    [stack insertArrangedSubview:btn atIndex:idx + 1];
    objc_setAssociatedObject(panel, &kCAPDebugLogBtnKey, btn, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static IMP capBuild, capPopulate;
static void CAPBuildPanel(id panel, SEL sel) {
    reinterpret_cast<void (*)(id, SEL)>(capBuild)(panel, sel);
    CAPInsertDebugLogButton(panel);
}
static void CAPPopulatePanel(id panel, SEL sel) {
    reinterpret_cast<void (*)(id, SEL)>(capPopulate)(panel, sel);
    CAPInsertDebugLogButton(panel);
}

static void CAPRefreshToggle() {
    const bool enabled = [NSUserDefaults.standardUserDefaults boolForKey:@"ChessAssist_UseMaia"];
    if (capEnabled.exchange(enabled) != enabled) ++capGeneration;
}

// Explicit initialization for every message hook, including the debug UI.
// No implicit Logos group and no native function patches.
__attribute__((constructor)) static void CAPStart() {
    @autoreleasepool {
        capImage = CAPVerifiedImage();
        if (!capImage) return;
        capInAppLogEntries = [NSMutableArray new];
        CAPRefreshToggle();
        [NSNotificationCenter.defaultCenter addObserverForName:NSUserDefaultsDidChangeNotification
            object:nil queue:nil usingBlock:^(NSNotification *) { CAPRefreshToggle(); }];
        Class model = [MLModel class];
        SEL predict = @selector(predictionFromFeatures:error:);
        if (!class_getInstanceMethod(model, predict)) return;
        CAPInstallCapture();
        MSHookMessageEx(model, predict, reinterpret_cast<IMP>(CAPHookedPrediction), &capPrediction);
        Class panel = objc_getClass("CHSettingsPanel");
        SEL build = sel_registerName("build"), populate = sel_registerName("populate");
        if (panel && class_getInstanceMethod(panel, build))
            MSHookMessageEx(panel, build, reinterpret_cast<IMP>(CAPBuildPanel), &capBuild);
        if (panel && class_getInstanceMethod(panel, populate))
            MSHookMessageEx(panel, populate, reinterpret_cast<IMP>(CAPPopulatePanel), &capPopulate);
        CAPUILog(@"Maia bridge initialized for Chess 4.10.22");
    }
}
