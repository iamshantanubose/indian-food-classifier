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
- **Source:** Kaggle, "Indian Food Images Dataset". Link: [paste the Kaggle link]
- **Size:** about 4,000 photos across 80 dishes, roughly 50 photos per dish.
- **Labels:** each photo sits in a folder named after its dish.
- **Split:** 70% training, 15% validation, 15% test. The split is stratified, so every dish appears in each part in the same proportion.

## 4. Approach
**Preparing the photos**
- Resize every photo to 224 × 224 pixels and scale the pixel values to the range MobileNetV2 expects.
- Apply random flips, small rotations and zoom to the training photos only (augmentation), so the model sees more variety.
- Keep colours unchanged, because colour helps tell dishes apart.

**Three models, compared on the same test photos**
1. **Baseline CNN built from scratch:** a small convolutional network. This shows how well a model does with no prior knowledge.
2. **Transfer learning:** MobileNetV2 pre-trained on ImageNet, with its base frozen and a new 80-dish output layer trained on top.
3. **Fine-tuning:** unfreeze the top layers of MobileNetV2 and train them with a very small learning rate.

**Training setup:** categorical cross-entropy loss, the Adam optimizer, dropout, and early stopping on validation loss.

## 5. How success will be measured
- **Accuracy** on the held-out test set. This is fair here because the classes are balanced.
- **Top-5 accuracy**, because many dishes look alike.
- **Precision, recall and F1 for each dish**, to find the hard dishes.
- **Confusion matrix and error analysis**, to see which dishes get mixed up and why.
- **Goal:** transfer learning should clearly beat the baseline. Target: 70% or more top-1 test accuracy.

## 6. Deliverables
- A Jupyter notebook covering data exploration, preparation, the 3 models and evaluation.
- The saved final model.
- A results comparison table, training curves and a confusion matrix.
- Optional: a small Streamlit or Gradio demo that takes a photo and returns the top 3 dishes with confidence.
- A presentation for campus immersion.

## 7. Timeline
| Week | Work |
|---|---|
| Week 1 | Download and explore the data, prepare and split it |
| Week 2 | Baseline CNN; transfer learning with MobileNetV2 |
| Week 3 | Fine-tuning, evaluation and error analysis |
| Week 4 | Demo (optional) and presentation slides |

## 8. Tools
Python, TensorFlow / Keras, NumPy, Matplotlib, scikit-learn, Jupyter. Training on the CloudxLab lab or Google Colab.

## 9. Risks and how they'll be handled
| Risk | Plan |
|---|---|
| Few photos per dish, so overfitting | Transfer learning, augmentation, dropout, early stopping |
| Look-alike dishes | Report top-5 accuracy and analyse the confusion matrix |
| The model always picks one of the 80 dishes, even for unknown food | Show a "not sure" message when confidence is low |
