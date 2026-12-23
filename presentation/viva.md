# Teacher questions and short answers

## What models did you use?

Two multilayer perceptrons (MLPs) trained for handwritten digit recognition. Both take 64 input values from an 8 × 8 image. Each hidden neuron calculates a weighted sum plus a bias, then uses ReLU, which replaces negative outputs with zero. The final layer supplies ten scores, one for each digit. The highest score determines the prediction.

| Model | Inputs → hidden → outputs | Parameters | FP32 bytes |
|---|---|---:|---:|
| MLP-16 | 64 → 16 → 10 | 1,210 | 4,840 |
| MLP-64 | 64 → 64 → 10 | 4,810 | 19,240 |

For hidden width h, the first layer has 64h weights and h biases. The second has 10h weights and 10 biases. Total = 75h + 10. Multiply by four bytes per FP32 parameter.

## Why these networks?

They run on a laptop, and changing the hidden width lets us compare model sizes on the same task. We scaled down the proposed pretrained image models to make a reproducible classroom demo. These experiments cannot establish how well the same methods work on large models.

## What data did you use?

The scikit-learn digits dataset contains 1,797 grayscale handwritten digits, with pixel values from 0 to 16. A seeded split uses 1,437 training cases and 360 held-out test cases. One additional correct test prediction changes accuracy by about 0.28 percentage points.

## How were they trained and measured?

We used seed 42 and trained for 35 passes through the training data using stochastic gradient descent with softmax cross-entropy. Saved benchmark timings report the median of 11 runs after one warm-up. Browser timings come from the live experiment. Pruning ranks weights globally by absolute magnitude and excludes biases.

## What happens when I press Run Compression?

The browser takes the trained parameters, encodes them, decodes the resulting bytes, compares them with the original and reruns classification on the held-out images. Model training has already finished. An uploaded digit is a separate example and never changes the test score. Drawings and photos can differ from the training distribution, so a prediction can be wrong.

## What is the main result?

INT8 preserved measured accuracy on both networks. MLP-16 achieved 98.06% at 1,214 bytes and MLP-64 achieved 98.89% at 4,814 bytes. Both saved roughly 75%. We stored one signed byte per parameter and a four-byte scale equal to the largest absolute parameter divided by 127. That explains the extra four bytes.

After 70% pruning plus gzip, MLP-16 took 1,808 bytes at 96.11%, while MLP-64 took 6,892 bytes at 95.56%. INT8 was smaller and more accurate for both models in this experiment.

## How is this applied physics?

Physical memory has finite capacity. A smaller representation needs fewer stored bits and fewer transmitted bits. At a constant link rate R bits per second, the ideal transfer time for B bytes is 8B/R seconds. Actual end-to-end time can also include encoding, decoding and network overhead. We did not measure electrical energy.

## What is entropy?

Shannon entropy H = −Σ pᵢ log₂ pᵢ measures average uncertainty in bits per symbol. An alphabet with two equally likely symbols has one bit of entropy per symbol. Repeated zeros and predictable patterns can make a representation easier to compress. File headers also cost space.

## How do lossless and lossy methods differ?

Gzip, Brotli and Zstandard permit exact recovery of the compressed input. We check the restored bytes. FP16 and INT8 use fewer bits per weight and can introduce rounding error. Pruning changes weights to zero. Applying gzip after pruning recovers the pruned weights exactly, but it cannot bring back the deleted values.

## Why does pruning alone leave the file size unchanged?

An FP32 zero still occupies four bytes. A dense array keeps every position. A compressor can exploit repeated zeros, while a sparse format would also need to encode where the remaining weights belong.

## Does equal accuracy mean the models are identical?

No. They can get different images wrong and still have the same number of correct answers. Even identical predictions on the test set do not prove byte equality.

## Does a smaller file make inference faster?

Only a separate inference benchmark could show that. Our timers measure encoding and decoding. Weight storage precision and arithmetic during inference are separate choices. Tiny files also make timing sensitive to background activity.

## What about the two pretrained networks?

Open **Pretrained models** for separate Python measurements. MobileNetV2 uses efficient depthwise convolutions and inverted residual blocks. It has 3,504,872 parameters. ResNet-18 uses shortcut connections and has 11,689,512 parameters. Each predicts one of 1,000 image categories. We used five examples from each of ten Imagenette validation classes, so one image changes the score by two percentage points.

MobileNetV2 got 35/50 in FP32, 0/50 with one INT8 scale and 32/50 with a separate scale for each parameter tensor. A large weight can make a global rounding step too coarse for small weights. ResNet-18 got 32/50, 32/50 and 33/50 respectively. ZipNN made the smallest byte-exact files of the four lossless codecs tested on these networks. These sample scores cannot be compared directly with the handwritten-digit task.

## What would you improve with more time?

Use several training seeds, test more architectures, investigate hardware-native INT8 execution and measure peak memory and energy. Use a separate validation split for choosing settings before a final independent test.
