"""Build a minimal Debian 2.0 archive from an explicit list of in-memory members."""
import hashlib
import io
from pathlib import Path
import plistlib
import struct
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
LIMIT = 1 << 20
PREFIX = "./Library/MobileSubstrate/DynamicLibraries/ChessAssistantPro"


def read_regular(path):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size < LIMIT:
        raise ValueError(f"Unexpected package input {path}")
    return path.read_bytes()


def tar(files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", format=tarfile.USTAR_FORMAT) as archive:
        for name, mode, data in files:
            entry = tarfile.TarInfo(name)
            entry.mode = mode
            entry.size = len(data)
            entry.uname = entry.gname = "root"
            archive.addfile(entry, io.BytesIO(data))
    return buf.getvalue()


def member(name, data):
    header = f"{name:<16}{0:<12}{0:<6}{0:<6}{100644:<8}{len(data):<10}" + chr(96) + "\n"
    return header.encode("ascii") + data + b"\n" * (len(data) % 2)


def package(dylib, dest):
    binary = read_regular(dylib)
    if struct.unpack_from("<II4xI", binary) != (0xFEEDFACF, 0x0100000C, 6):
        raise ValueError("Expected a thin ARM64 Mach-O dylib")
    plist = read_regular(ROOT / "ChessAssistantPro.plist")
    if plistlib.loads(plist) != {"Filter": {"Bundles": ["com.chess.iphone"]}}:
        raise ValueError("Unexpected bundle filter")
    control = read_regular(ROOT / "control").replace(b"\r\n", b"\n")
    if not control.endswith(b"\n"):
        control += b"\n"
    # Never enumerate layout/, build outputs, git files or the package directory.
    metadata = tar([("./control", 0o644, control)])
    payload = tar([(PREFIX + ".dylib", 0o755, binary), (PREFIX + ".plist", 0o644, plist)])
    deb = (b"!<arch>\n" + member("debian-binary", b"2.0\n")
           + member("control.tar.xz", metadata) + member("data.tar.xz", payload))
    if len(deb) >= LIMIT:
        raise ValueError(f"Package too large ({len(deb)} bytes)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        raise ValueError("Refusing symlink destination")
    dest.write_bytes(deb)
    print(f"{dest}  {len(deb)} bytes  SHA-256 {hashlib.sha256(deb).hexdigest()}")


if __name__ == "__main__":
    package(Path(sys.argv[1]), Path(sys.argv[2]))
