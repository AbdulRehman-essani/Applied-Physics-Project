# NeuroCompress · Applied Physics

How much storage can a digit classifier save before it makes more mistakes?

**Open [index.html](index.html) in a recent Edge or Chrome browser.** No internet, installation or server is needed. If using the ZIP, extract the entire folder first. For WhatsApp, send NeuroCompress.html or index.html as a document. Both contain all styles, scripts, weights and test data. Download the file and open it in Chrome or Edge. Edit scripts/dashboard.template and rebuild with `node scripts/standalone.js` to update both copies.

1. In **Live lab**, select MLP-16 and Gzip. Press **Run compression**. The browser encodes the parameters, decodes them, checks every byte and classifies all 360 test images. Download the stored bytes and reconstructed FP32 parameters separately.
2. Choose INT8 and rerun. Compare file size, accuracy and exact recovery. Draw one large digit, choose a test example or upload a high-contrast image of one digit. Processing stays in the browser.
3. **Saved benchmarks** compares the original digit experiments. **Pretrained models** shows measured Python results for two large image networks. Export CSV downloads the active tab's measurements. Live runs accumulate until you reload the page.

The initial INT8 experiment runs automatically. A fresh browser timing may differ from the saved Node.js median. A model can preserve accuracy while changing its parameter values.

## Presentation

Open [slides](presentation/index.html) and press F11. Use the arrow keys and follow the link on slide seven. A [PDF backup](presentation/slides.pdf), [speaking guide](presentation/demo.md) and [viva notes](presentation/viva.md) are separate from the dashboard.

## Reproduce

1. From the extracted project folder run `node scripts/benchmark.js` with Node.js 24.11.1 or compatible Node 24. No npm packages are needed. This retrains both networks and replaces the saved weights, test split and measurements. Reload the dashboard afterward.
2. [experiments.ipynb](experiments.ipynb) runs in a Python 3 Jupyter kernel at the project root. It can invoke the Node benchmark with REBUILD enabled. By default it reads saved results and independently checks gzip, entropy and FP32/FP16 predictions using the standard library.
3. Run `node scripts/test-live.js` to compare 18 live configurations against the reference measurements. The digit benchmark rebuilds the embedded data from the model binaries and test split.
4. Follow [pretrained setup](pretrained/README.md) for the independent PyTorch experiment. Run `node scripts/import-pretrained.js` after changing its CSV. Run `node scripts/standalone.js` after any dashboard or data changes to rebuild the portable file.
5. See [the report](REPORT.md) for the original run and [dataset attribution](data/SOURCE.md) for the split and license. Timings are machine dependent. The report and PDF are snapshots.

## Download format

The .bin files hold parameter data. Network architecture is supplied by the lab. For hidden width h, the flat layout is h × 64 hidden weights, h biases, 10 × h output weights and 10 biases, in row-major order. Decoded files use little-endian FP32. Stored INT8 files start with a four-byte FP32 scale followed by signed bytes. FP16 files use binary16. Gzip uses a standard gzip stream. LZ4 uses a raw block with a known decoded size of 4,840 or 19,240 bytes. Dense pruning retains FP32 storage.

The digit networks run live. The pretrained classifiers run separately in Python. Their images and parameters stay outside the portable app. ZipNN needs a compatible native package. OpenZL dataset compression is an optional extension outside these model experiments.
