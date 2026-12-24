"""Compile kernels.cu to PTX and write it as a string for the C++ core. Needs NVIDIA's runtime compiler, not a device."""
import ctypes
import glob
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = "compute_60"  # the oldest devices the text can still be translated for


def main(library):
    rtc = ctypes.CDLL(library)
    source = (HERE / "kernels.cu").read_bytes()
    program = ctypes.c_void_p()
    assert rtc.nvrtcCreateProgram(ctypes.byref(program), source, b"kernels.cu", 0, None, None) == 0
    options = [f"--gpu-architecture={TARGET}".encode(), b"--std=c++14", b"-default-device"]
    status = rtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
    size = ctypes.c_size_t()
    rtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
    log = ctypes.create_string_buffer(size.value)
    rtc.nvrtcGetProgramLog(program, log)
    print(log.value.decode().strip())
    if status:
        raise SystemExit("The kernels do not compile.")
    rtc.nvrtcGetPTXSize(program, ctypes.byref(size))
    text = ctypes.create_string_buffer(size.value)
    rtc.nvrtcGetPTX(program, text)
    lines = [line for line in text.value.decode().splitlines() if line.strip() and not line.startswith("//")]
    out = HERE.parent / "csrc" / "gpu_kernels.inc"
    pieces, piece, length = [], [], 0
    for line in lines:  # string literals have a limited length
        piece.append(line)
        length += len(line) + 1
        if length > 12000:
            pieces.append("\n".join(piece) + "\n")
            piece, length = [], 0
    pieces.append("\n".join(piece) + "\n")
    out.write_text("// Made from gpu/kernels.cu by gpu/build.py.\n" + "\n".join(f'R"ptx({p})ptx"' for p in pieces) + "\n")
    print("wrote", out, sum(map(len, pieces)), "bytes")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("**/libnvrtc.so*", recursive=True))[0])
