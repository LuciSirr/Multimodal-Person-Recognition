# Multimodal Person Recognition

This repository contains a SUR project for recognizing people from two modalities:

- voice recordings, classified with MFCC features and per-speaker Gaussian Mixture Models,
- face images, classified with a PyTorch convolutional neural network,
- a combined classifier that fuses voice and image log-likelihood scores with a weighted sum.

The system is built for 31 classes, where each class is stored in a numerically named directory from `1` to `31`.

## Repository Structure

```text
.
|-- dokumentace.pdf
|-- image_results.txt
|-- voice_results.txt
|-- src
|   |-- requirements.txt
|   |-- train_scripts
|   |   |-- combined_classifier.py
|   |   |-- image_model_train.py
|   |   |-- image_validation.py
|   |   |-- utils.py
|   |   `-- voice_classifier.py
|   `-- eval_scripts
|       |-- combined_classifier_eval.py
|       |-- image_classifier.py
|       |-- image_model_train.py
|       |-- utils.py
|       `-- voice_classifier_eval.py
`-- xsirov01_xblask05.zip
```

`train_scripts` are intended for labeled development data stored in class subdirectories. `eval_scripts` are intended for unlabeled evaluation data stored in a single test directory.

## Requirements

- Python 3
- PyTorch
- torchvision
- numpy
- scipy
- Pillow

Install the Python dependencies with:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r src/requirements.txt
```

The scripts run on CPU by default.

## Expected Data Layout

Training data for both image and voice classifiers is expected to use numeric class folders:

```text
train/
|-- 1/
|   |-- person_recording.wav
|   `-- image.jpg
|-- 2/
|   `-- ...
`-- 31/
    `-- ...
```

Voice files must be `.wav` files sampled at 16 kHz. The voice classifier derives the person id from the file name prefix before the first underscore, for example `abc_001.wav` has person id `abc`.

For labeled validation with `train_scripts`, the validation directory also needs class folders `1` to `31`.

For final evaluation with `eval_scripts`, the test directory should contain all test `.wav` and image files directly in one folder:

```text
test/
|-- eval_00001.wav
|-- eval_00001.jpg
|-- eval_00002.wav
|-- eval_00002.jpg
`-- ...
```

Matching voice and image samples must share the same file stem, because the combined classifier joins scores by file id.

## Training and Validation Workflow

Run these commands from `src/train_scripts`, because the combined script starts helper scripts using relative file names.

```bash
cd src/train_scripts
```

Train the image CNN:

```bash
python3 image_model_train.py --train_dir /path/to/image_train --epochs 30
```

This creates:

- `face_recognition_model.pth`
- `class_names.json`

Validate the image model on labeled class folders:

```bash
python3 image_validation.py --val_dir /path/to/image_dev
```

This creates `image_results.txt`.

Train and evaluate the voice GMM classifier on labeled class folders:

```bash
python3 voice_classifier.py --train_dir /path/to/voice_train --test_dir /path/to/voice_dev
```

This creates `voice_results.txt`.

Run the combined labeled classifier:

```bash
python3 combined_classifier.py \
  --train_dir_image /path/to/image_train \
  --train_dir_voice /path/to/voice_train \
  --test_dir /path/to/dev \
  --train_img_model
```

Omit `--train_img_model` if `face_recognition_model.pth` already exists in the current working directory.

The combined classifier writes `combined_results.txt` and prints recognition accuracy.

## Evaluation Workflow

Run these commands from `src/eval_scripts`.

```bash
cd src/eval_scripts
```

The evaluation image classifier expects a trained `face_recognition_model.pth` in the current working directory.

Classify images in an unlabeled test directory:

```bash
python3 image_classifier.py --test_dir /path/to/test
```

Classify voice recordings in an unlabeled test directory:

```bash
python3 voice_classifier_eval.py \
  --train_dir /path/to/voice_train \
  --test_dir /path/to/test
```

Run the combined evaluation classifier:

```bash
python3 combined_classifier_eval.py \
  --train_dir_image /path/to/image_train \
  --train_dir_voice /path/to/voice_train \
  --test_dir /path/to/test
```

This writes sorted `combined_results.txt` for the evaluation set.

## Result File Format

The classifier result files use one record per input sample:

```text
file_id predicted_class score_1 score_2 ... score_31
```

- `file_id` is the input file name without extension.
- `predicted_class` is the class label from `1` to `31`.
- `score_1` through `score_31` are modality-specific log-likelihood or log-probability scores.

The combined evaluation script writes `NaN` placeholders for the score columns in `combined_results.txt`.

## Implementation Notes

- Voice classification extracts MFCC features, removes low-energy frames, applies cepstral mean normalization, and trains one 32-component GMM per person.
- Image classification uses a 5-block CNN with batch normalization, max pooling, dropout, and data augmentation.
- Combined classification fuses voice and image scores as:

```text
0.6 * voice_score + 0.4 * image_score
```

- The helper functions in `utils.py` are based on `ikrlib.py` from the SUR course materials.

## Authors

- Daniel Blasko `<xblask05>`
- Lucia Sirova `<xsirov01>`
