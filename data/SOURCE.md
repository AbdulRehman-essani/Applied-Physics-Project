# Handwritten digits

The benchmark uses the [scikit-learn copy of the handwritten digits dataset](https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/sklearn/datasets/data/digits.csv.gz). The original data come from [Optical Recognition of Handwritten Digits, UCI Machine Learning Repository](https://doi.org/10.24432/C50P49), E. Alpaydin and C. Kaynak (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Each row contains 64 pixel intensities from 0 to 16 in row-major order followed by the digit label. The compressed CSV is unchanged. The benchmark creates `test.json` by seeded shuffling and selecting 360 rows, preserving the pixel values. It trains on the other 1,437 rows. This split is specific to this demonstration and does not reproduce the original UCI train/test protocol.
