# Indian Sign Language Recognition

An image classification project that recognises hand signs for 24 letters, built with a baseline CNN and MobileNetV2 transfer learning.

## Business Case

Develop a model for Indian Sign Language (ISL) recognition, to improve communication accessibility for the deaf and hard-of-hearing community in India.

**Goals**
- Preprocess the sign images
- Build a model to predict the sign

## Dataset

| Item | Detail |
|---|---|
| Source | DataMites project dataset |
| Images | 4,972 (`.jpg`, RGB) |
| Classes | 24 letters (J and Z are not included) |
| Images per class | 116 (H) to 259 (B) |
| Image sizes | 640×480, 1920×1088, 1088×1920 |

The notebook downloads and unpacks the data automatically.

## Exploratory Data Analysis

- Each image shows one hand on a plain, light background.
- Some letters look alike, such as A, E, M, N, S and T.
- The classes are moderately imbalanced.
- One duplicate image was found.
- Consecutive images are nearly identical.

## Preprocessing

- Removed the duplicate image.
- Split each letter by file order, to reduce near-identical images across sets:

| Train | Validation | Test |
|---|---|---|
| 3,492 | 743 | 736 |

- Resized images to 224×224 with padding, so hands are not stretched.
- Applied augmentation during training only, with no flipping.

## Models

**Baseline CNN**
- Four convolution and max pooling blocks, a dense layer of 128 units, dropout of 0.5 and a softmax output.
- Adam optimizer, up to 20 epochs, early stopping with patience 8.

**MobileNetV2**
- Pretrained on ImageNet, with a new 24-class output layer.
- Stronger augmentation: rotation, zoom, shift, brightness and contrast.
- First trained with the pretrained layers frozen, then fine-tuned on the last 30 layers with a learning rate of 0.00001.

## Results

| Model | Validation accuracy | Test accuracy | Test macro F1 | Parameters |
|---|---|---|---|---|
| Baseline CNN | 97.85% | 89.40% | 0.875 | 2,603,352 |
| **MobileNetV2** | **98.65%** | **93.21%** | **0.915** | **2,288,728** |

MobileNetV2 was selected as the final model, based on validation accuracy.

**Weak point:** V has only 11% recall on test data with MobileNetV2.

## How to Run

1. Clone or download this repository.
2. Install the libraries:

```bash
pip install tensorflow pandas numpy matplotlib pillow scikit-learn jupyterlab
```

3. Open `IndianSignLanguage.ipynb` in Jupyter and run the cells in order.

Training takes a long time on a CPU. Results can differ slightly on each run.

To predict a new image after running the notebook:

```python
predict_sign('my_hand.jpg')
```

## Files

| File | Description |
|---|---|
| `IndianSignLanguage.ipynb` | Full project notebook |
| `classes.json` | Letters in the order of the model output |
| `README.md` | Project summary |
| `isl_final_model.keras` | Final trained MobileNetV2 model |
## Challenges

- Near-identical images made a random split unsuitable.
- Class counts differ, so macro F1-score was checked along with accuracy.
- MobileNetV2 failed to learn when all its layers were left unfrozen by mistake. Freezing them fixed it.
- V remained difficult to recognise.

## Limitations

- The signs are one-handed and look closer to American Sign Language than Indian Sign Language.
- Images have plain backgrounds, so accuracy on new people or settings may be lower.
- The data was split by file order, not by person, so similar images may remain across sets.

## Future Improvements

- Collect two-handed ISL data.
- Add images from more people, backgrounds and lighting conditions, especially for V.
- Test with live webcam input.

## Tools

Python, TensorFlow/Keras, pandas, NumPy, Matplotlib, Pillow, scikit-learn, Jupyter
