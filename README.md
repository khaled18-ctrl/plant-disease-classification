# Plant Disease Classification

Classification of 15 plant leaf classes (20,638 images from PlantVillage) using **ANN**, **CNN**, and **ResNet18** in PyTorch, with a Streamlit web interface.

## Test Set Results
| Model | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet18 | 0.8850 | 0.8703 | 0.8836 | 0.8888 | 0.8572 |
| CNN | 0.7255 | 0.6446 | 0.7068 | 0.6895 | 0.6563 |
| ANN | 0.6705 | 0.5725 | 0.6456 | 0.5913 | 0.5922 |

## Setup & Run
- Activate `.venv` and install `requirements.txt`
- Run `python -m src.split_data`
- Train with `python -m src.train --model resnet18 --epochs 5 --lr 0.0003`
- Evaluate with `python -m src.evaluate --models ann cnn resnet18`
- Launch UI with `streamlit run app.py`