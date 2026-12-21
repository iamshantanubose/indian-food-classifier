# Capstone Project Proposal

**Title:** Recognising Indian Dishes from Photos using Transfer Learning
**Student:** [Your name]  **Enrolment no.:** [Your ID]
**Course:** PG Certificate in Applied Data Science and AI (IIT Roorkee × CloudxLab)
**Date:** [Submission date]

---

## 1. Problem
Build a model that looks at a photo of Indian food and names the dish, out of 80 popular dishes such as biryani, dosa, jalebi and palak paneer.

## 2. Why it matters
- **Calorie and diet apps:** users could log a meal by taking a photo instead of typing.
- **Restaurants and food delivery:** menu photos could be tagged automatically.
- **Tourists:** they could find out what an unfamiliar dish is.
- **Harder than it looks:** many Indian dishes look alike (gulab jamun vs kala jamun, jalebi vs imarti, different dals and curries), which makes this a real test for an image model.

## 3. Dataset
- **Source:** Kaggle, "Indian Food Images Dataset". Link: https://www.kaggle.com/datasets/iamsouravbanerjee/indian-food-images-dataset
- **Size:** about 4,000 photos across 80 dishes, roughly 50 photos per dish.
- **Labels:** each photo sits in a folder named after its dish.
- **Split:** 70% training, 15% validation, 15% test (2,800 / 600 / 600 photos). The split is stratified, so every dish appears in each part in the same proportion.

## 4. Approach
**Preparing the photos**
- Resize every photo to 224 × 224 pixels and scale the pixel values to the range MobileNetV2 expects.
- Apply random flips, small rotations and zoom to the training photos only (augmentation), so the model sees more variety.
- Keep colours unchanged, because colour helps tell dishes apart.

**Four models, compared on the same test photos**
1. **Baseline CNN built from scratch:** a small convolutional network. This shows how well a model does with no prior knowledge.
2. **Transfer learning:** MobileNetV2 pre-trained on ImageNet, with its base frozen and a new 80-dish output layer trained on top.
3. **Fine-tuning:** unfreeze the top layers of MobileNetV2 and train them with a very small learning rate.
4. **A stronger frozen backbone:** EfficientNet-B3, pre-trained on ImageNet, frozen, with the same kind of 80-dish output layer. It was picked after testing 4 backbones on the validation photos (MobileNetV2 56.5%, EfficientNetV2-B0 60.8%, EfficientNet-B3 61.2%, ConvNeXt-Tiny 55.7%).

**Training setup:** categorical cross-entropy loss (sparse version, labels stored as 0–79), the Adam optimizer, dropout, and early stopping on validation loss.

## 5. How success will be measured
- **Accuracy** on the held-out test set. This is fair here because the classes are balanced.
- **Top-5 accuracy**, because many dishes look alike.
- **Precision, recall and F1 for each dish**, to find the hard dishes.
- **Confusion matrix and error analysis**, to see which dishes get mixed up and why.
- **Goal:** transfer learning should clearly beat the baseline. Starting target: 70% top-1 test accuracy. Result: 64.3% top-1 and 88.5% top-5 (see section 6).

## 6. Results so far
All 4 models were tested once on the same 600 hidden test photos.

| Model | Test accuracy | Top-5 accuracy | Macro F1 |
|---|---|---|---|
| Random guessing | 1.25% | 6.25% | |
| 1. Baseline CNN from scratch | 9.0% | 32.7% | 0.07 |
| 2. Transfer learning (MobileNetV2, frozen) | 56.7% | 83.2% | 0.57 |
| 3. Fine-tuned MobileNetV2 | 55.7% | 84.3% | 0.56 |
| **4. EfficientNet-B3, frozen (best)** | **64.3%** | **88.5%** | **0.64** |

**What this shows:**
- **Transfer learning works.** Borrowing a model trained on ImageNet took accuracy from 9% to 57%, more than 6 times better.
- **Fine-tuning did not help.** The model was already overfitting (about 97% on training photos vs 55% on validation), so unlocking more weights only made it memorise more.
- **A stronger backbone did help.** EfficientNet-B3 reached 64.3%. The right dish is in its top 5 guesses 88.5% of the time.
- **The 70% target was not reached.** The main reason is the small data: about 35 training photos per dish. The model still overfits (about 99% train vs 62% validation).
- **Most mistakes are look-alike dishes:** chicken tikka vs chicken tikka masala, jalebi vs imarti, ledikeni vs gulab jamun, aloo methi vs aloo gobi.

**Next steps to reach 70%+:** more photos per dish, stronger augmentation, and fine-tuning EfficientNet-B3 on a GPU.

## 7. Deliverables
- A Jupyter notebook covering data exploration, preparation, the 4 models and evaluation (done).
- The saved final model (done: EfficientNet-B3).
- A results comparison table, training curves and a confusion matrix (done).
- Optional: a small Streamlit or Gradio demo that takes a photo and returns the top 3 dishes with confidence.
- A presentation for campus immersion.
- Code and results on GitHub: https://github.com/iamshantanubose/indian-food-classifier

## 8. Timeline
| Week | Work |
|---|---|
| Week 1 | Download and explore the data, prepare and split it (done) |
| Week 2 | Baseline CNN; transfer learning with MobileNetV2 (done) |
| Week 3 | Fine-tuning, a stronger backbone, evaluation and error analysis (done) |
| Week 4 | Demo (optional) and presentation slides |

## 9. Tools
Python, TensorFlow / Keras, NumPy, Matplotlib, scikit-learn, Jupyter. Trained on a MacBook (Apple M3 chip, CPU only); all 4 models took about 70 minutes.

## 10. Risks and how they were handled
| Risk | Plan |
|---|---|
| Few photos per dish, so overfitting | Transfer learning, augmentation, dropout, early stopping. Overfitting is still the main limit. |
| Look-alike dishes | Report top-5 accuracy and analyse the confusion matrix |
| The model always picks one of the 80 dishes, even for unknown food | Shows a "not sure" message when confidence is below 40% |
