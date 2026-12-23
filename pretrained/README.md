# Optional pretrained experiment

The browser demonstration runs independently. This extension measures two existing 1,000-class image classifiers with a separate image sample. It requires more disk space and processing time than the digit lab.

## Reproduce from the project root

Use a Python 3.11 virtual environment. Install the matched CPU packages and run the script.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r pretrained/requirements.txt
python pretrained/benchmark.py
```

The requirements pin [ZipNN 0.1.1](https://pypi.org/project/zipnn/0.1.1/) for its portable four-byte grouping with Zstandard. If ZipNN cannot be imported, the script reports that and omits its rows.

The first run downloads the [FastAI Imagenette 160-pixel archive](https://github.com/fastai/imagenette) and official weights to `pretrained/cache/`. The cache stays local. Use only with appropriate rights to the data and weights. To run offline, keep these files in place. The script writes measurements to `metrics.csv` and the exact validation image names and labels to `samples.txt`. Rerunning replaces these files. The notebook can also inspect saved results without installing the training libraries.

## Method

The saved run includes 34 rows. ZipNN and per-tensor INT8 were measured in a second pass on the same computer and sample. MobileNetV2 classified 35/50 correctly in FP32, 0/50 with one global INT8 scale and 32/50 with separate scales. ResNet-18 scored 32/50, 32/50 and 33/50, respectively. These results illustrate the sensitivity of quantization to scaling. A single extra correct image changes the score by two percentage points.

* [MobileNetV2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html) uses ImageNet V2 weights and lightweight inverted residual blocks. [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) uses ImageNet V1 weights and residual shortcuts. Both run in evaluation mode with the preprocessing supplied by their respective weights.
* The default sample takes the first five validation images per class in archive order. Each of ten WordNet folder names maps to its original ImageNet class index. Top-1 predictions still compete across all 1,000 classes. This small, low-resolution demonstration cannot estimate full ImageNet accuracy.
* We flatten learned parameters in network order. Byte counts exclude network structure, library code and fixed buffers such as batch-normalization running statistics. The architecture and buffers must be available separately. The script measures in-memory payloads without saving model copies.
* Gzip level 3, Zstandard level 3, LZ4 and ZipNN are reversible. The script checks every restored byte and reuses baseline accuracy only after equality. FP16 and symmetric INT8 are decoded to FP32 for inference. INT8 uses either one global FP32 scale or a separate FP32 scale for each parameter tensor. The measured sizes include the scales. A shared scale can severely degrade layers with small weights. Global magnitude pruning affects tensors with two or more dimensions. Each treatment starts from the same original weights. No fine-tuning occurs.
* Gzip also compresses each lossy payload. Recovery is exact relative to that payload. Combined times sum the two stage medians. The default uses three repetitions per stage, excluding inference and disk access. CPU load, thread count and codec settings affect timings. Use `--per-class 10` for more images, `--repeats 5` for more timing samples or `--model ResNet18` to run only that model.
