# Pattern recognition for speech and music

Two lab projects explore how to represent audio over time and how to evaluate a classifier beyond its final accuracy.

## Speech recognition

The [speech experiments](lab1/lab.py) include hidden Markov models and recurrent networks with RNN, GRU and LSTM cells. The confusion matrix shows which classes the HMM confuses. The LSTM training and validation curves show how the losses change over successive epochs.

| HMM test results | LSTM loss without early stopping |
|---|---|
| ![HMM confusion matrix](lab1/HMM_acc_conf_testing.png) | ![Training and validation loss](lab1/RegLSTM_No_early_train_val_loss.png) |

## Music classification

The second lab uses mel spectrograms and chroma features. Mel features describe energy across frequency bands, while chroma groups pitches by musical pitch class.

- [Dataset code](lab2/report/documents/dataset.py) shows how the inputs are prepared.
- [Training and evaluation](lab2/report/documents/train_eval.py) contains the PyTorch workflow.
- The [report source](lab2/report/lab.tex) documents the experiments.

![Accuracy with fused features](lab2/report/images/train_fused_acc.png)

## Reproduction notes

See [Python dependencies](requirements.txt). Check the dataset locations in each lab before training. The figures above are saved outputs from the original coursework.
