# MNIST Byte Golf Entries

Compact handwritten-digit classifiers built for [mnist-byte-golf-bench](https://paperpaper886.github.io/mnist-byte-golf-bench/).

All weights were trained strictly on the 60,000 MNIST training images (no test labels used during training), and every entry is stored as raw bytes with no trailing newline. Training scripts, search heuristics, and code golfing were developed with AI assistance (Gemini).

## Entries

| File | Bytes | Language | MNIST Test (10k) | QMNIST (50k) | Shifted (40k) | MNIST Train (60k) | SHA-256 |
|---|---:|---|---:|---:|---:|---:|---|
| [`mnist_86b.jelly`](mnist_86b.jelly) | **86** | Jelly | **95.04%** (9,504) | 94.15% (47,077) | 91.94% (36,778) | 94.47% (56,681) | `fef85ddadfeba829712aabe072b23595066e9034589fbf30175e2525fb430394` |
| [`mnist_99_967b.py`](mnist_99_967b.py) | **967** | NumPy | **99.09%** (9,909) | 98.62% (49,308) | 98.76% (39,505) | 98.89% (59,337) | `27838464051402a7f5d536ae7e18b83385343798791ac4a4832a6d27cfd8998f` |
| [`mnist_152b.py`](mnist_152b.py) | **152** | NumPy | **95.12%** (9,512) | 94.48% (47,239) | 92.84% (37,135) | 94.71% (56,825) | `725a09d729857e746ccc07a7cc174fdf48de8698276e89d21aed45d76e0dd592` |
| [`mnist_153b.py`](mnist_153b.py) | 153 | NumPy | 95.06% (9,506) | 94.83% (47,413) | 92.94% (37,176) | 94.89% (56,932) | `d2fcdd39c5ddc90b0d8bf90462f36a4ba9c807d5adce5315c55d7b6060f32f0f` |
| [`mnist_165b.py`](mnist_165b.py) | 165 | NumPy | 95.60% (9,560) | 95.04% (47,522) | 93.55% (37,420) | 95.21% (57,125) | `2dc76c6275b465ea8a60c7379250ae7c5f9e606180edcebf57a7212fffff89c4` |
| [`mnist_165b_printable.py`](mnist_165b_printable.py) | 165 | NumPy | 95.31% (9,531) | 94.72% (47,360) | 92.98% (37,192) | 94.82% (56,892) | `3ef0b3da4036e7325244a85b5c3903042693a8472dc686729f9bb1b4eac6d0ba` |

`mnist_86b.txt` is the UTF-8 readable rendering of `mnist_86b.jelly`.

## Brief Notes on Architectures

- **`mnist_86b.jelly` (86 bytes, Jelly):** Built on SanderGi's 88-byte Jelly architecture (`+ƝZ+ƝµḊ_,IŒċP€µ⁹×þ5÷11ÆSḋþµ⁺Zµ`, 41-byte code), trimming two weight bytes down to 45 weight bytes (`D=45`) trained on the 60k MNIST training set via calibrated Gibbs and exact 2-byte joint search. Verified with zero ties on `DennisMitchell/jellylanguage` commit `70c9fd93ab009c05dc396f8cc091f72b212fb188`.
- **`mnist_99_967b.py` (967 bytes, pure NumPy + stdlib `lzma`):** Self-decompressing pure NumPy recurrent residual 3x3 CNN (`C=8` channels, 4 shared residual steps, 25-view integer shift TTA within `[-2, +2]`). Trained on the 60k MNIST training set with pure integer shift augmentation, quantized to compact integers with frozen-feature integer head refinement, channel-reordered for LZMA compressibility, and packed with `lzma` (`FORMAT_ALONE`).
- **`mnist_152b.py` (152 bytes, pure NumPy):** Uses `fft.irfftn(X*d(d(X))+99).T[:3,:3].flat` with 54 weight bytes decoded via `**c_[7:17]%57`, trained on the 60k MNIST training set with 5-fold out-of-fold (OOF) teacher distillation and discrete coordinate/pair search.

## Reproduce

For Python/NumPy entries, run the official benchmark script from [paperpaper886/mnist-byte-golf-bench](https://github.com/paperpaper886/mnist-byte-golf-bench):

```sh
python bench.py mnist_99_967b.py
python bench.py mnist_152b.py
```

For `mnist_86b.jelly`, run with the reference Jelly interpreter (`DennisMitchell/jellylanguage` at `70c9fd93ab009c05dc396f8cc091f72b212fb188`), passing each 28x28 list of `0..255` pixel integers.
