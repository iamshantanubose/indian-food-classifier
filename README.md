# Indian Food Classifier

A model that looks at a photo of Indian food and names the dish, out of 80 dishes.

Capstone project for the PG Certificate in Applied Data Science and AI (IIT Roorkee × CloudxLab).

## The idea in 2 lines
A CNN built from zero does badly, because there are only about 50 photos per dish.
Borrowing a model that already knows how to "see" (trained on ImageNet) does much better: 9% → 57% with MobileNetV2, and 64% with the bigger EfficientNet-B3.

## Data
[Indian Food Images Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/indian-food-images-dataset) on Kaggle: about 4,000 photos, 80 dishes.
Split: 70% train, 15% validation, 15% test (stratified, so every dish appears in each part).

## Models compared
| # | Model | What it is |
|---|---|---|
| 1 | Baseline CNN | Small CNN trained from scratch |
| 2 | Transfer learning | MobileNetV2 with a frozen base and a new 80-dish head |
| 3 | Fine-tuning | Top layers of MobileNetV2 unfrozen, very small learning rate |
| 4 | EfficientNet-B3 | A bigger, stronger frozen backbone with the same small 80-dish head |

## Results
Tested once on 600 hidden photos (15% of the data).

| Model | Test accuracy | Top-5 accuracy | Macro F1 | Training time |
|---|---|---|---|---|
| Random guessing | 1.25% | 6.25% | | |
| Baseline CNN (from scratch) | 9.0% | 32.7% | 0.07 | 51 min |
| Transfer learning (MobileNetV2, frozen) | 56.7% | 83.2% | 0.57 | 10 min |
| Fine-tuned (top 40 layers unlocked) | 55.7% | 84.3% | 0.56 | 4 min |
| **EfficientNet-B3 (frozen)** | **64.3%** | **88.5%** | **0.64** | 3 min |

- Transfer learning is **6× better** than the from-scratch CNN.
- Fine-tuning didn't help: the model was already overfitting (about 97% on training photos vs 55% on validation).
- A stronger backbone (EfficientNet-B3) helped more: **64.3%**, the best model.
- Most mistakes are between look-alike dishes (chicken tikka vs chicken tikka masala, jalebi vs imarti, ledikeni vs gulab jamun).

Times are on an Apple M3 laptop CPU, no GPU.

![Confusion matrix](results/confusion_matrix.png)
![Right and wrong predictions](results/right_and_wrong.png)

## Files
| Path | What |
|---|---|
| `indian_food_classifier.ipynb` | The full project: data, preparation, 4 models, evaluation |
| `results/` | Charts, the confusion matrix, the results table |
| `models/efficientnetb3.keras` | The best trained model (EfficientNet-B3) |
| `models/transfer_learning.keras` | The MobileNetV2 model |
| `models/classes.json` | The 80 dish names, in model order |
| `docs/proposal.md` | Project proposal |
| `slides/index.html` | Presentation (10 slides). Open in a browser; arrow keys to move, F for full screen |

## How to run
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook indian_food_classifier.ipynb
```
The notebook downloads the dataset from Kaggle with `kagglehub`.
