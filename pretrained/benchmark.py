"""Optional CPU benchmark. Run python pretrained/benchmark.py from the repository."""
import argparse
import csv
import gzip
import io
import tarfile
import time
import urllib.request
from pathlib import Path
from statistics import median

import lz4.frame
import numpy as np
import torch
import torchvision.models as models
import zstandard as zstd
from PIL import Image

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
LABELS = dict(zip(
    "n01440764 n02102040 n02979186 n03000684 n03028079 n03394916 n03417042 n03425413 n03445777 n03888257".split(),
    [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]))
MODELS = {
    "MobileNetV2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V2),
    "ResNet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
}


def get_images(count):
    archive = CACHE / "imagenette2-160.tgz"
    if not archive.exists():
        temp = archive.with_suffix(".part")
        urllib.request.urlretrieve("https://s3.amazonaws.com/fast-ai-imageclas/" + archive.name, temp)
        temp.replace(archive)
    seen = {key: 0 for key in LABELS}
    images = []
    with tarfile.open(archive, "r|gz") as data:
        for item in data:
            parts = item.name.split("/")
            if (not item.isfile() or len(parts) != 4 or parts[1] != "val"
                    or not item.name.endswith(".JPEG") or parts[2] not in LABELS):
                continue
            key = parts[2]
            if seen[key] >= count:
                continue
            with Image.open(io.BytesIO(data.extractfile(item).read())) as img:
                images.append((img.convert("RGB"), LABELS[key], item.name))
            seen[key] += 1
            if len(images) == count * len(LABELS):
                return images
    raise ValueError(f"Insufficient validation images: {seen}")


def timed(fn, value, repeats):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn(value)
        samples.append((time.perf_counter() - start) * 1000)
    return out, round(median(samples), 3)


def int8_pack(values):
    scale = np.float32(np.abs(values).max() / 127 or 1)
    return scale.tobytes() + np.rint(values / scale).clip(-127, 127).astype("i1").tobytes()


def int8_unpack(data):
    return np.frombuffer(data, "i1", offset=4).astype("f4") * np.frombuffer(data, "f4", count=1)[0]


def prune(values, eligible, fraction):
    out = values.copy()
    scores = np.abs(values)
    scores[~eligible] = np.inf
    k = round(fraction * eligible.sum())
    out[np.argpartition(scores, k)[:k]] = 0
    return out.tobytes()


@torch.inference_mode()
def benchmark(name, images, repeats, write):
    build, weights = MODELS[name]
    net = build(weights=weights).eval()
    transform = weights.transforms()
    x = torch.stack([transform(img) for img, _, _ in images])
    y = torch.tensor([label for _, label, _ in images])
    params = list(net.parameters())
    values = torch.nn.utils.parameters_to_vector(params).numpy().copy()
    eligible = np.concatenate([np.full(p.numel(), p.ndim > 1) for p in params])
    raw = values.tobytes()

    def evaluate(v):
        assert len(v) == len(values) and np.isfinite(v).all()
        torch.nn.utils.vector_to_parameters(torch.from_numpy(v.copy()), params)
        predicted = torch.cat([net(batch).argmax(1) for batch in x.split(8)])
        return int((predicted == y).sum())

    def record(method, payload, correct, enc, dec, check=""):
        row = [name, method, len(payload), round(len(raw)/len(payload), 4),
               correct, len(y), round(100 * correct/len(y), 3), enc, dec, check]
        print(*row, flush=True)
        write(row)

    baseline = evaluate(values)
    record("FP32", raw, baseline, "", "")
    codecs = [
        ("gzip", lambda b: gzip.compress(b, compresslevel=3, mtime=0), gzip.decompress),
        ("Zstandard", zstd.ZstdCompressor(level=3).compress, zstd.ZstdDecompressor().decompress),
        ("LZ4", lz4.frame.compress, lz4.frame.decompress),
    ]
    try:
        from zipnn import ZipNN
        try:
            zn = ZipNN(input_format="byte", bytearray_dtype="float32")
        except TypeError:
            zn = ZipNN()
        codecs.append(("ZipNN", zn.compress, zn.decompress))
    except (ImportError, OSError) as error:
        print("ZipNN unavailable:", error)
    for label, encode, decode in codecs:
        payload, enc = timed(encode, raw, repeats)
        restored, dec = timed(decode, payload, repeats)
        if bytes(restored) != raw:
            raise RuntimeError(f"{label} failed byte verification")
        record(label, payload, baseline, enc, dec, "FP32 exact")

    variants = [
        ("FP16", lambda a: a.astype("f2").tobytes(), lambda b: np.frombuffer(b, "f2").astype("f4")),
        ("INT8", int8_pack, int8_unpack),
    ]
    for pct in [30, 50, 70]:
        variants.append((f"Prune {pct}%", lambda a, p=pct: prune(a, eligible, p/100),
                         lambda b: np.frombuffer(b, "f4").copy()))
    sizes = [p.numel() for p in params]
    offsets = np.cumsum([0] + sizes)
    byte_offsets = np.cumsum([0] + [size + 4 for size in sizes])

    def pack_tensors(v):
        return b"".join(int8_pack(v[a:b]) for a, b in zip(offsets, offsets[1:]))

    def unpack_tensors(blob):
        return np.concatenate([int8_unpack(blob[a:b]) for a, b in zip(byte_offsets, byte_offsets[1:])])

    variants.append(("INT8 per tensor", pack_tensors, unpack_tensors))
    for label, encode, decode in variants:
        payload, enc = timed(encode, values, repeats)
        restored, dec = timed(decode, payload, repeats)
        correct = evaluate(restored)
        record(label, payload, correct, enc, dec)
        packed, extra_enc = timed(codecs[0][1], payload, repeats)
        unpacked, extra_dec = timed(gzip.decompress, packed, repeats)
        if unpacked != payload:
            raise RuntimeError("Combined round trip failed")
        record(label + " + gzip", packed, correct, round(enc+extra_enc, 3),
               round(dec+extra_dec, 3), "lossy payload exact")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    if min(args.per_class, args.repeats) < 1:
        parser.error("Counts must be positive")
    CACHE.mkdir(exist_ok=True)
    torch.hub.set_dir(str(CACHE / "hub"))
    torch.set_num_threads(2)
    images = get_images(args.per_class)
    result = ROOT / "metrics.csv"
    with result.with_suffix(".part").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "method", "bytes", "ratio", "correct", "n", "accuracy_pct",
                         "encode_ms", "decode_ms", "verification"])
        for name in ([args.model] if args.model else MODELS):
            benchmark(name, images, args.repeats, writer.writerow)
    result.with_suffix(".part").replace(result)
    (ROOT / "samples.txt").write_text("".join(f"{label} {path}\n" for _, label, path in images))


if __name__ == "__main__":
    main()
