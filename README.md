# NeuroCompress · Applied Physics

How much storage can a digit classifier save before it makes more mistakes?

**Open [index.html](index.html) in a browser.** No internet, installation or server is needed. If using the ZIP, extract the entire folder first. The dashboard reads saved experiment results, including ten example predictions per model. Change the network and method, switch between size and accuracy, or export all 20 measurements as CSV.

## Presentation

Open [slides](presentation/index.html) and press F11. Use the arrow keys and follow the link on slide seven. A [PDF backup](presentation/slides.pdf), [speaking guide](presentation/demo.md) and [viva notes](presentation/viva.md) are separate from the dashboard.

## Reproduce

1. From the extracted project folder run `node scripts/benchmark.js` with Node.js 24.11.1 or compatible Node 24. No npm packages are needed. This retrains both networks and replaces the saved weights, test split and measurements. Reload the dashboard afterward.
2. [experiments.ipynb](experiments.ipynb) runs in a Python 3 Jupyter kernel at the project root. It can invoke the Node benchmark with REBUILD enabled. By default it reads saved results and independently checks gzip, entropy and FP32/FP16 predictions using the standard library.
3. See [the report](REPORT.md) for the original run and [dataset attribution](data/SOURCE.md) for the split and license. Timings are machine dependent. The report and PDF are snapshots.

## Scope

This lightweight implementation uses trained digit networks in place of the proposed large image classifiers. It covers gzip, Brotli, Zstandard, FP16, INT8, pruning and combined compression. LZ4, ZipNN, OpenZL, arbitrary image uploads and cloud hosting are outside this version. The browser shows saved predictions and measurements. All training and compression take place in the benchmark.
