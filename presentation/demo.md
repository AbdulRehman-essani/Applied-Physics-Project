# Five-minute demonstration

Open `presentation/index.html` in a browser and press F11 for full screen. Use the left and right arrows to move, Home to restart and End to reach the demo. Keep the project folders together. The slides and dashboard read the same saved measurements offline.

| Time | Slide | What to say or do |
|---|---|---|
| 0:00 | 1 | “This image has just 64 pixels. How much space does a model need to recognize it? We tried shrinking the numbers that hold what it learned.” |
| 0:25 | 2 | Point out the two hidden widths. Explain that the larger network has more connections. We trained on 1,437 examples and reserved 360 for evaluation. |
| 1:00 | 3 | “A lossless compressor recovers every byte. Quantization rounds values. Pruning removes small contributions by zeroing them.” |
| 1:40 | 4 | Explain the 4× example. Distinguish encoding time from time to classify an image. |
| 2:05 | 5 | Compare FP32 and INT8. Contrast 70% pruning alone with pruning followed by gzip. Ask why the bars differ even when both models contain the same zeros. |
| 2:55 | 6 | Read the measured winner for each model. Explain that equal test accuracy does not prove identical predictions or identical weights. |
| 3:30 | 7 | Click **Open the offline comparison lab**. Choose one model and show INT8, pruning and a digit prediction. Compare one example with aggregate accuracy. |
| 4:40 | Close | “If every bit matters, choose a verified lossless method. If storage matters more, set an accuracy threshold and choose the smallest version that passes it.” |

If the teacher asks about reproducibility, explain that the dashboard displays saved runs. Show `scripts/benchmark.js` and the measured data in `results/data.js`. Avoid rerunning the benchmark during the talk because fresh timings can differ. Prepare a backup by opening the deck and printing to PDF in landscape with background graphics enabled.

Before presenting, check the team names, review the measurements and describe the assistance received accurately.
