# Plant Disease Classification

Classification of 15 plant leaf classes (20,638 images from PlantVillage) using **ANN**, **CNN**, and **ResNet18** in PyTorch, with a Streamlit web interface.

## Test Set Results
| Model | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet18 | 0.8850 | 0.8703 | 0.8836 | 0.8888 | 0.8572 |
| CNN | 0.7255 | 0.6446 | 0.7068 | 0.6895 | 0.6563 |
| ANN | 0.6705 | 0.5725 | 0.6456 | 0.5913 | 0.5922 |

## Setup & Run
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.split_data
python -m src.train --model resnet18 --epochs 5 --lr 0.0003
python -m src.evaluate --models ann cnn resnet18
streamlit run app.py



@'
# Plant Disease Classification
15 classes (20,638 images from PlantVillage) using ANN, CNN, and ResNet18.
- ResNet18: Acc 0.8850 | Macro F1 0.8703
- CNN: Acc 0.7255 | Macro F1 0.6446
- ANN: Acc 0.6705 | Macro F1 0.5725
