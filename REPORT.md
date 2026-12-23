# Compressing handwritten-digit classifiers

## Research question

Can a smaller numerical representation preserve classification accuracy while reducing storage? We compared two neural networks on the same test set. INT8 provided the smallest stored parameter files in both cases. The measured correct counts stayed at 353 and 356 out of 360.

## Experimental design

The [digits dataset](data/SOURCE.md) contains 1,797 labeled images. A seeded shuffle (42) reserved 360 examples for testing. The remaining 1,437 were used for 35 epochs of stochastic gradient descent with softmax cross-entropy. Each 8 × 8 image becomes 64 intensities divided by 16. A fully connected hidden layer applies ReLU, which replaces negative activations with zero. The largest of ten output scores selects a digit from 0 to 9.

For hidden width h, the network has 64h input weights, h hidden biases, 10h output weights and 10 output biases, totaling 75h + 10 parameters. MLP-16 has 1,210 parameters and MLP-64 has 4,810. The two networks were trained from scratch. Every compression variant starts from its own network's original FP32 parameters without retraining.

## Measured results

| Representation | MLP-16 bytes | Accuracy | MLP-64 bytes | Accuracy |
|---|---:|---:|---:|---:|
| FP32 | 4,840 | 98.06% | 19,240 | 98.89% |
| Gzip | 4,554 | 98.06% | 17,834 | 98.89% |
| Brotli | 4,533 | 98.06% | 17,773 | 98.89% |
| Zstandard | 4,548 | 98.06% | 17,800 | 98.89% |
| FP16 | 2,420 | 98.06% | 9,620 | 98.89% |
| INT8 | 1,214 | 98.06% | 4,814 | 98.89% |
| Prune 30% | 4,840 | 98.06% | 19,240 | 98.61% |
| Prune 50% | 4,840 | 97.50% | 19,240 | 98.33% |
| Prune 70% | 4,840 | 96.11% | 19,240 | 95.56% |
| Prune 70% + gzip | 1,808 | 96.11% | 6,892 | 95.56% |

The benchmark compares the restored bytes with the original for each lossless codec. All six comparisons passed. At default settings Brotli saved the most losslessly, but encoding MLP-64 took 89.81 ms compared with 0.51 ms for Zstandard. Zstandard cost only 27 extra bytes. Times are medians of 11 in-memory runs after one warm-up, excluding disk access and classification. The [dashboard](index.html) includes all encode and decode times.

## Physics and interpretation

Compression ratio equals original bytes divided by stored bytes. At fixed channel rate R bits/s, ideal transmission time for B bytes is 8B/R. At 1 Mbit/s the MLP-64 parameter transfer falls from 153.92 ms to 38.51 ms with INT8, excluding overhead. This is a calculation, not a network measurement.

Byte entropy H = −Σ p log₂ p measures uncertainty in the byte histogram. The FP32 files gave 7.366 and 7.335 bits per byte out of 8. A histogram misses correlations between adjacent bytes. Dense floating-point data offered modest lossless savings. Zeroing the smallest absolute weights across both layers, excluding biases, created repeated zero bytes. Dense storage still allocated four bytes per value. Gzip exploited the repetition, but could only restore the pruned weights.

INT8 rounds each parameter divided by a shared scale (largest absolute parameter divided by 127). MLP-64 therefore takes 4,810 one-byte values plus four bytes for the scale. The rounded values are reconstructed for classification. The rounding error did not change total correct counts here. Equal scores do not establish exact recovery.

## Recommendation and limits

For exact recovery with quick encoding, Zstandard performed well in this run. For compact storage MLP-64 INT8 achieved 98.89% in 4,814 bytes, even smaller than MLP-16 FP32. For the smallest footprint MLP-16 INT8 needed 1,214 bytes and answered three fewer test cases correctly.

One split and two small networks cannot establish performance on other tasks. A single test example changes accuracy by 0.278 percentage points. Sizes cover parameters and the INT8 scale only. Architecture, runtime and the dataset are excluded. The experiment measures storage precision and does not establish faster integer inference or lower energy use.

## Follow-up experiment on pretrained networks

We ran two pretrained ImageNet classifiers in Python on 50 Imagenette validation images, five per class. Each prediction competes across all 1,000 ImageNet labels. The [sample list](pretrained/samples.txt), [full measurements](pretrained/metrics.csv) and [Python method](pretrained/README.md) document this separate experiment.

| Network | Parameters | FP32 correct | FP16 | INT8 global | INT8 per tensor | ZipNN bytes |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV2 | 3,504,872 | 35/50 | 36/50 | 0/50 | 32/50 | 12,011,857 |
| ResNet-18 | 11,689,512 | 32/50 | 32/50 | 32/50 | 33/50 | 39,566,487 |

MobileNetV2 uses lightweight convolution blocks with inverted residual connections. ResNet-18 uses shortcuts that add a block's input to its learned transformation. Both models use pretrained weights and fixed batch-normalization buffers. Measured bytes count learned parameters and any scales. They exclude those fixed buffers.

One global INT8 scale caused a severe accuracy loss for MobileNetV2. A large parameter sets the rounding step for the entire network, which can round many small values to zero. We tested an alternative after observing this result. Using a separate scale for each parameter tensor added just 628 bytes to MobileNetV2 and recovered 32 correct predictions. This follow-up used the same 50 images, so it is exploratory. Even one image changes accuracy by two percentage points.

Gzip, LZ4, Zstandard and ZipNN all restored each network's original parameter bytes. ZipNN produced the smallest exact payloads in these trials. For MobileNetV2 with a baseline-accuracy requirement, FP16 plus gzip used 6,513,133 bytes. For ResNet-18, global INT8 plus gzip used 3,740,646 bytes while matching the baseline correct count. These recommendations depend on the small sample, codec settings and the chosen networks.

## Sources and assistance

See the [dataset citation](data/SOURCE.md), [benchmark implementation](scripts/benchmark.js) and [independent notebook checks](experiments.ipynb). Background reading includes Han et al., *Deep Compression* (2016), and Jacob et al., *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (2018).

AI assistance was used to implement and run the experiments, analyze the measurements and prepare these materials. The team should review and reproduce the findings before submission.
