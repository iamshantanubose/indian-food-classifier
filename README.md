# Indian Food Classifier

A model that looks at a photo of Indian food and names the dish, out of 80 dishes.

Capstone project for the PG Certificate in Applied Data Science and AI (IIT Roorkee × CloudxLab).

## The idea in 2 lines
A CNN built from zero does badly, because there are only about 50 photos per dish.
Borrowing a model that already knows how to "see" (MobileNetV2, trained on ImageNet) does much better.

## Data
[Indian Food Images Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/indian-food-images-dataset) on Kaggle: about 4,000 photos, 80 dishes.
Split: 70% train, 15% validation, 15% test (stratified, so every dish appears in each part).

## Models compared
| # | Model | What it is |
|---|---|---|
| 1 | Baseline CNN | Small CNN trained from scratch |
| 2 | Transfer learning | MobileNetV2 with a frozen base and a new 80-dish head |
| 3 | Fine-tuning | Top layers of MobileNetV2 unfrozen, very small learning rate |

## Results
*(Filled in after training.)*

## Files
| Path | What |
|---|---|
| `indian_food_classifier.ipynb` | The full project: data, preparation, 3 models, evaluation |
| `results/` | Charts, the confusion matrix, the results table |
| `docs/proposal.md` | Project proposal |

## How to run
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook indian_food_classifier.ipynb
```
The notebook downloads the dataset from Kaggle with `kagglehub`.
