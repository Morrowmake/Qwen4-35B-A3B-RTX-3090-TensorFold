#!/usr/bin/env python3
"""Re-store the PLE n-gram table of a Qwen4 FITQ file as IQ4_NL rows (patches/0006, fork-local, not FITQ 1.0).

The table rows are quantized from the BF16 source checkpoint (the model's *.safetensors with the
`...ngram_embedding.shard_N...` tensors, [R, 128] BF16), not from the FITQ int8row copy:

  none      IQ4_NL(x)
  hadamard  IQ4_NL(x @ Hn)              Hn = H_128 / sqrt(128); the engine decodes dequant @ Hn
  signs     IQ4_NL((x * s) @ Hn)        s = fixed random +-1 per dim (--seed); decode (dequant @ Hn) * s  [default, "C"]

Each table record becomes an `exact` U8 [R, 72] record (4 llama.cpp block_iq4_nl per 128-value row); rotated variants
add an `exact` F32 [128] record `<...>ngram_embedding.rht_signs` (role table_const). Every other record is copied
byte for byte; the container (aligned layout, tensor_sha256, weights_sha256, signature) is rebuilt.

Quantization uses llama.cpp's own ggml_quantize_chunk(GGML_TYPE_IQ4_NL) without an imatrix, so it needs
libggml-base.so from any llama.cpp build (e.g. build/bin or build/ggml/src).

usage: build_iq4nl_ple_table.py --src model.fitq --bf16 DIR_OR_FILES... --out new.fitq --ggml-lib DIR
                                [--rotation signs|hadamard|none] [--seed 1209] [--work DIR] [--threads N]
Peak disk: the output file plus the IQ4_NL rows (~10.7 GiB for Qwen4-35B-A3B) under --work (deleted at the end).
"""
import argparse, concurrent.futures as cf, ctypes, glob, hashlib, json, os, shutil, struct, sys
import numpy as np

IQ4_NL = 20  # ggml_type
KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)  # kvalues_iq4nl
D = 128
ROW_BYTES = D // 32 * 18


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def hadamard(n):
    h = np.array([[1.0]], np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.float32(np.sqrt(n))


def load_ggml(lib_dir):
    path = os.path.join(lib_dir, "libggml-base.so")
    if not os.path.exists(path):
        sys.exit(f"{path} not found (pass --ggml-lib with a llama.cpp build's lib dir)")
    g = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    g.ggml_quantize_chunk.restype = ctypes.c_size_t
    g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                      ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    g.ggml_quantize_init(IQ4_NL)
    return g


def quant(g, x, threads):  # fp32 [R, 128] -> uint8 [R, 72]
    R = x.shape[0]
    out = np.empty((R, ROW_BYTES), np.uint8)
    step = max(1, (R + threads - 1) // threads)

    def job(r0):
        r1 = min(R, r0 + step)
        n = g.ggml_quantize_chunk(IQ4_NL, x[r0:r1].ctypes.data, out[r0:r1].ctypes.data, 0, r1 - r0, D, None)
        assert n == (r1 - r0) * ROW_BYTES, n

    with cf.ThreadPoolExecutor(threads) as ex:
        list(ex.map(job, range(0, R, step)))
    return out


def dequant(b):  # [R, 72] -> fp32 [R, 128] (dequantize_row_iq4_nl)
    R = b.shape[0]
    bl = b.reshape(R * 4, 18)
    d = bl[:, :2].copy().view(np.float16).astype(np.float32)
    qs = bl[:, 2:]
    return (d * KV[np.concatenate([qs & 15, qs >> 4], axis=1)]).reshape(R, D)


def shard_of(name):
    return name.split("ngram_embedding.")[1].split(".")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="Qwen4 FITQ file whose int8row PLE table is replaced")
    ap.add_argument("--bf16", required=True, nargs="+", help="BF16 source safetensors files or directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ggml-lib", required=True, help="directory holding libggml-base.so")
    ap.add_argument("--rotation", choices=["signs", "hadamard", "none"], default="signs")
    ap.add_argument("--seed", type=int, default=1209)
    ap.add_argument("--work", default=None, help="scratch for the IQ4_NL rows (default: next to --out)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()

    f = open(a.src, "rb")
    pre = f.read(16)
    if pre[:4] != b"FITQ" or struct.unpack("<I", pre[4:8])[0] != 1:
        sys.exit("not a FITQ 1 file")
    H = struct.unpack("<Q", pre[8:16])[0]
    text = f.read(H).rstrip(b" ").decode()
    base = 16 + H
    hdr = json.loads(text)
    if canon(hdr) != text:
        sys.exit("FITQ header is not canonical JSON as re-dumped here")
    meta, tensors = hdr["meta"], hdr["tensors"]
    tables = sorted(n for n, e in tensors.items() if e.get("role") == "table" and e["kind"] == "int8row")
    if not tables:
        sys.exit("no int8row table records in --src (already converted?)")
    want = {shard_of(n): n for n in tables}

    files = []
    for p in a.bf16:
        files += sorted(glob.glob(os.path.join(p, "*.safetensors"))) if os.path.isdir(p) else [p]
    work = a.work or os.path.join(os.path.dirname(os.path.abspath(a.out)), ".iq4nl-rows")
    os.makedirs(work, exist_ok=True)

    g = load_ggml(a.ggml_lib)
    hn = hadamard(D)
    signs = np.random.default_rng(a.seed).choice(np.array([-1.0, 1.0], np.float32), D).astype(np.float32)
    rows = {}
    for fn in files:
        raw = open(fn, "rb")
        n = struct.unpack("<Q", raw.read(8))[0]
        sh = json.loads(raw.read(n))
        mm = np.memmap(fn, np.uint8, "r")
        for name, e in sorted(sh.items()):
            if name == "__metadata__" or "ngram_embedding." not in name or shard_of(name) not in want:
                continue
            rec = tensors[want[shard_of(name)]]
            if e["dtype"] != "BF16" or e["shape"] != rec["shape"] or e["shape"][1] != D:
                sys.exit(f"{name}: {e['dtype']} {e['shape']} does not match FITQ {rec['shape']} / BF16 [R, {D}]")
            R = e["shape"][0]
            lo, hi = e["data_offsets"]
            x = (np.frombuffer(mm[8 + n + lo: 8 + n + hi], np.uint16).reshape(R, D).astype(np.uint32) << 16).view(np.float32)
            if a.rotation == "hadamard":
                y = x @ hn
            elif a.rotation == "signs":
                y = (x * signs) @ hn
            else:
                y = x
            q = quant(g, np.ascontiguousarray(y, np.float32), a.threads)
            path = os.path.join(work, f"{shard_of(name)}.bin")
            q.tofile(path)
            rows[shard_of(name)] = path
            k = min(R, 20000)
            back = dequant(q[:k])
            if a.rotation != "none":
                back = back @ hn
            if a.rotation == "signs":
                back = back * signs
            err = np.linalg.norm(back - x[:k]) / np.linalg.norm(x[:k])
            print(f"{os.path.basename(fn)} {name}: R={R} relerr(first {k} rows) {err:.4f}", flush=True)
        del mm
        raw.close()
    missing = sorted(set(want) - set(rows))
    if missing:
        sys.exit(f"BF16 source lacks table shards: {missing[:8]}{' ...' if len(missing) > 8 else ''}")

    mm = np.memmap(a.src, np.uint8, "r")
    srcpart = {}
    for nme, e in tensors.items():
        if nme not in tables:
            for p, (off, nb) in e["parts"].items():
                srcpart[(nme, p)] = ("src", base + off, nb)
    for nme in tables:
        e = tensors[nme]
        R, d = e["shape"]
        path = rows[shard_of(nme)]
        nb = os.path.getsize(path)
        assert nb == R * (d // 32 * 18), (nme, nb)
        tensors[nme] = {"kind": "exact", "dtype": "U8", "shape": [R, d // 32 * 18], "layer": e["layer"], "role": "table",
                        "parts": {"data": [0, nb]}}
        srcpart[(nme, "data")] = ("file", path, nb)
    if a.rotation != "none":
        s = np.ones(D, np.float32) if a.rotation == "hadamard" else signs
        stem = tables[0].split("ngram_embedding.")[0] + "ngram_embedding.rht_signs"
        b = s.astype("<f4").tobytes()
        tensors[stem] = {"kind": "exact", "dtype": "F32", "shape": [D], "layer": tensors[tables[0]]["layer"],
                         "role": "table_const", "parts": {"data": [0, len(b)]}}
        srcpart[(stem, "data")] = ("bytes", b, len(b))

    end = 0
    for nme in sorted(tensors):
        for p in sorted(tensors[nme]["parts"]):
            nb = tensors[nme]["parts"][p][1]
            off = (end + 63) // 64 * 64
            tensors[nme]["parts"][p] = [off, nb]
            end = off + nb

    def chunks(nme, p):
        k = srcpart[(nme, p)]
        if k[0] == "src":
            for s0 in range(0, k[2], 1 << 26):
                yield mm[k[1] + s0: k[1] + min(k[2], s0 + (1 << 26))].tobytes()
        elif k[0] == "bytes":
            yield k[1]
        else:
            with open(k[1], "rb") as h:
                while (b := h.read(1 << 26)):
                    yield b

    ts = dict(meta["tensor_sha256"])
    for nme in tensors:
        if srcpart.get((nme, "data"), ("src",))[0] != "src":
            h = hashlib.sha256()
            for p in sorted(tensors[nme]["parts"]):
                for b in chunks(nme, p):
                    h.update(b)
            ts[nme] = h.hexdigest()
    meta["tensor_sha256"] = ts
    meta["weights_sha256"] = hashlib.sha256(('{"tensor_sha256":' + canon(ts) + ',"tensors":' + canon(tensors) + "}").encode()).hexdigest()
    meta["signature"] = "0" * 64
    t0 = canon(hdr)
    assert t0.count('"signature":"') == 1
    meta["signature"] = hashlib.sha256(t0.encode()).hexdigest()
    ht = canon(hdr).encode()
    hn_bytes = (16 + len(ht) + 63) // 64 * 64 - 16
    with open(a.out + ".part", "wb") as w:
        w.write(b"FITQ" + struct.pack("<IQ", 1, hn_bytes) + ht + b" " * (hn_bytes - len(ht)))
        pos = 0
        for nme in sorted(tensors):
            for p in sorted(tensors[nme]["parts"]):
                off, nb = tensors[nme]["parts"][p]
                if off > pos:
                    w.write(b"\0" * (off - pos))
                for b in chunks(nme, p):
                    w.write(b)
                pos = off + nb
    os.replace(a.out + ".part", a.out)
    shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 2**30:.2f} GiB, rotation {a.rotation}, "
          f"weights_sha256 {meta['weights_sha256']}", flush=True)


if __name__ == "__main__":
    main()
