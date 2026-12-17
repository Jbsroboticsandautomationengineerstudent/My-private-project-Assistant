"""Replay the bundled Maia ML Program on CPU for offline ablations.

Requires numpy, scipy, protobuf and the coremltools protobuf definitions.
Run this file directly for a smoke test (also needs python-chess). For small
matrices set OPENBLAS_NUM_THREADS=1 and MKL_NUM_THREADS=1 before Python starts.

Arithmetic uses float32 with rounding at declared fp16 operation boundaries.
Fused Apple kernels can round differently. This is not an iOS latency test.
"""

import hashlib
import importlib.util
import math
from pathlib import Path
import struct
import sys
from zipfile import ZipFile

import numpy as np
from scipy import special


def _read_model():
    # Load the generated protobuf package alone, without importing the native
    # Core ML runtime or installing a replacement for coremltools in sys.modules.
    source = importlib.util.find_spec("coremltools")
    if source is None:
        raise ImportError("Install coremltools for the protobuf definitions")
    path = Path(source.origin).parent / "proto" / "__init__.py"
    spec = importlib.util.spec_from_file_location("_maia_proto", path)
    proto = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = proto
    spec.loader.exec_module(proto)
    folder = "Payload/Chess.app/maia3_5m.mlpackage/Data/com.apple.CoreML/"
    with ZipFile(Path(__file__).resolve().parents[1] / "Chess_HOST_READY.ipa") as ipa:
        graph = ipa.read(folder + "model.mlmodel")
        weights = ipa.read(folder + "weights/weight.bin")
    if hashlib.sha256(graph).hexdigest() != "766b9eafe8ec1c20f9cb74c83386b60214548463fdd13ad83015ad9a21203077":
        raise ValueError("Unexpected Maia graph")
    if hashlib.sha256(weights).hexdigest() != "8a2d135259453160cda8409c0b943aea44d0b6d71019da1843d8bfabeb46a317":
        raise ValueError("Unexpected Maia weights")
    model = proto.Model_pb2.Model.FromString(graph)
    block = model.mlProgram.functions["main"].block_specializations["CoreML5"]
    return block.operations, proto.MIL_pb2, weights


def _constant(op, mil, weights):
    tensor = op.outputs[0].type.tensorType
    shape = tuple(dim.constant.size for dim in tensor.dimensions)
    val = op.attributes["val"]
    t = val.immediateValue.tensor
    if val.HasField("blobFileValue"):
        magic, code, size, begin = struct.unpack_from("<IIQQ", weights, val.blobFileValue.offset)
        if (magic, code, size) != (0xDEADBEEF, 1, 2 * math.prod(shape)):
            raise ValueError("Unexpected weight blob " + op.outputs[0].name)
        v = np.frombuffer(weights, "<f2", size // 2, begin).astype(np.float32)
    elif tensor.dataType == mil.FLOAT16:
        v = np.frombuffer(t.bytes.values, "<f2").astype(np.float32)
    elif tensor.dataType == mil.INT32:
        v = np.array(t.ints.values, dtype=np.int32)
    elif tensor.dataType == mil.BOOL:
        v = np.array(t.bools.values, dtype=bool)
    elif tensor.dataType == mil.STRING:
        v = np.array(t.strings.values)
    else:
        raise ValueError("Unexpected tensor " + op.outputs[0].name)
    return v.reshape(shape)


def _plan():
    ops, mil, weights = _read_model()
    constants = {}
    plan = []
    last_use = {}
    for i, op in enumerate(ops):
        if op.type == "const":
            constants[op.outputs[0].name] = _constant(op, mil, weights)
            continue
        args = {key: tuple(v.name for v in values.arguments) for key, values in op.inputs.items()}
        for names in args.values():
            for name in names:
                if name not in constants:
                    last_use[name] = i
        outputs = tuple(o.name for o in op.outputs)
        # Shape-only operations on already rounded values do not need another cast.
        round_half = (op.outputs[0].type.tensorType.dataType == mil.FLOAT16 and
                      op.type not in {"expand_dims", "tile", "concat", "split", "reshape",
                                      "transpose", "gather", "slice_by_index", "relu"})
        plan.append((i, op.type, args, outputs, round_half))
    # Release the transformer activations after their final consumer. Retain the
    # policy outputs used by the vectorized tail until the call returns.
    release = {}
    for name, i in last_use.items():
        if i < 838:
            release.setdefault(i, []).append(name)
    return constants, plan, release


_CONSTANTS, _PLAN, _RELEASE = _plan()


def _compute(kind, a):
    x, y = a.get("x"), a.get("y")
    if kind == "minimum":
        return np.minimum(x, y)
    if kind == "maximum":
        return np.maximum(x, y)
    if kind == "cast":
        return x.astype(np.float32, copy=False)
    if kind == "mul":
        return x * y
    if kind == "sub":
        return x - y
    if kind == "add":
        return x + y
    if kind == "pow":
        return x ** y
    if kind == "rsqrt":
        return 1 / np.sqrt(x + a["epsilon"])
    if kind == "expand_dims":
        return np.expand_dims(x, tuple(a["axes"]))
    if kind == "tile":
        return np.tile(x, tuple(a["reps"]))
    if kind == "concat":
        if a["interleave"]:
            raise ValueError("Unexpected interleave")
        return np.concatenate(a["values"], axis=int(a["axis"]))
    if kind == "linear":
        return x @ a["weight"].T + a["bias"]
    if kind == "reduce_mean":
        return np.mean(x, axis=tuple(a["axes"]), keepdims=bool(a["keep_dims"]))
    if kind == "gelu":
        if a["mode"] != "EXACT":
            raise ValueError("Unexpected GELU mode")
        return x * special.ndtr(x)
    if kind == "layer_norm":
        axes = tuple(a["axes"])
        centered = x - np.mean(x, axis=axes, keepdims=True)
        std = np.sqrt(np.mean(centered ** 2, axis=axes, keepdims=True) + a["epsilon"])
        return centered / std * a["gamma"] + a["beta"]
    if kind == "reshape":
        return x.reshape(tuple(a["shape"]))
    if kind == "matmul":
        if a["transpose_x"]:
            x = x.swapaxes(-1, -2)
        if a["transpose_y"]:
            y = y.swapaxes(-1, -2)
        return x @ y
    if kind == "split":
        return np.split(x, np.cumsum(a["split_sizes"])[:-1], axis=int(a["axis"]))
    if kind == "transpose":
        return x.transpose(tuple(a["perm"]))
    if kind == "softmax":
        return special.softmax(x, axis=int(a["axis"]))
    if kind == "relu":
        return np.maximum(x, 0)
    if kind == "gather":
        return np.take(x, a["indices"], axis=int(a["axis"]))
    if kind == "slice_by_index":
        return x[tuple(lo if squeeze else slice(lo, None if mask else hi)
                       for lo, hi, mask, squeeze in zip(a["begin"], a["end"], a["end_mask"],
                                                       a["squeeze_mask"], strict=True))]
    raise ValueError("Unknown MIL operation " + kind)


def _run(t, self_elo, oppo_elo, vectorize):
    if t.shape != (1, 64, 96) or t.dtype != np.float32 or not np.isfinite(t).all():
        raise ValueError("Expected finite Float32 tokens [1,64,96]")
    values = dict(_CONSTANTS, tokens=t, self_elo=np.array([self_elo], np.int32),
                  oppo_elo=np.array([oppo_elo], np.int32))
    for i, kind, args, outputs, round_half in _PLAN:
        if vectorize and 838 <= i <= 2167:
            # MIL slices, adds, expands, and concatenates the 8 x 8 x 4 tail.
            # The graph hash pins these operation indices and the flatten order.
            if i == 2167:
                base = values["_inversed_scores_base_cast_fp16"][:, 48:56, 56:64, None]
                bias = values["promo_biases_cast_fp16"][:, None, :, :]
                tail = (base + bias).astype(np.float16).astype(np.float32).reshape(1, 256)
                values[outputs[0]] = np.concatenate((values["scores_flat_cast_fp16"], tail), axis=1)
            continue
        inputs = {key: [values[name] for name in names] if key == "values" else values[names[0]]
                  for key, names in args.items()}
        result = _compute(kind, inputs)
        if kind == "split":
            values.update(zip(outputs, result, strict=True))
        else:
            values[outputs[0]] = result.astype(np.float16).astype(np.float32) if round_half else result
        for name in _RELEASE.get(i, ()):
            del values[name]
    moves, value = values["move_logits"][0], values["value_logits"][0]
    if not np.isfinite(moves).all() or not np.isfinite(value).all():
        raise FloatingPointError("Nonfinite model output")
    return moves, value


def infer_tokens(t, self_elo, oppo_elo):
    """Return flat float32 policy [4352] and value [3] logits in L/D/W order."""
    return _run(t, self_elo, oppo_elo, vectorize=True)


def _smoke_test():
    import chess
    from time import perf_counter

    def encode(board):
        t = np.zeros((1, 64, 96), dtype=np.float32)
        for square, piece in board.piece_map().items():
            column = piece.piece_type - 1 + 6 * (piece.color != board.turn)
            row = square if board.turn else square ^ 56
            t[0, row, column::12] = 1
        return t

    def index(board, move):
        if move.promotion:
            return 4096 + (move.from_square % 8) * 32 + (move.to_square % 8) * 4 + 5 - move.promotion
        mask = 0 if board.turn else 56
        return 64 * (move.from_square ^ mask) + (move.to_square ^ mask)

    cases = [
        (chess.STARTING_FEN, "e2e4", None),
        ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "e7e5", None),
        ("7k/P7/8/8/8/8/8/3K4 w - - 0 1", "a7a8q", 2),
        ("7k/8/8/8/8/8/p7/3K4 b - - 0 1", "a2a1q", 2),
        ("7k/8/8/8/8/8/3Q4/2K5 w - - 0 1", None, 2),
        ("7k/8/8/8/8/8/3Q4/2K5 b - - 0 1", None, 0),
        ("7k/8/8/8/8/8/8/2K5 w - - 0 1", None, 1),
    ]
    elapsed = []
    for fen, expected_move, expected_value in cases:
        board = chess.Board(fen)
        t = encode(board)
        start = perf_counter()
        p, v = infer_tokens(t, 2000, 2000)
        elapsed.append(perf_counter() - start)
        p_ref, v_ref = _run(t, 2000, 2000, vectorize=False)
        np.testing.assert_array_equal(p, p_ref, strict=True)
        np.testing.assert_array_equal(v, v_ref, strict=True)
        assert p.shape == (4352,) and v.shape == (3,) and p.dtype == v.dtype == np.float32
        best = max(board.legal_moves, key=lambda move: p[index(board, move)])
        if expected_move is not None:
            assert best.uci() == expected_move, (fen, best)
        if expected_value is not None:
            assert v.argmax() == expected_value, (fen, v)
        print(fen, best.uci(), p[index(board, best)], "L/D/W", special.softmax(v))
    print(f"Median CPU replay {1000 * np.median(elapsed):.1f} ms")


if __name__ == "__main__":
    _smoke_test()
