# Plant Disease Classification

Classification of 15 plant leaf classes (20,624 images from PlantVillage after MD5 deduplication) using **ANN**, **CNN**, and **ResNet18** in PyTorch, with a Streamlit web interface.

## Test Set Results
| Model | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ResNet18 | 0.8820 | 0.8609 | 0.8818 | 0.8791 | 0.8498 |
| CNN | 0.7191 | 0.6370 | 0.6997 | 0.6830 | 0.6451 |
| ANN | 0.6716 | 0.5698 | 0.6483 | 0.5874 | 0.5897 |

## Setup & Run
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.split_data
python -m src.train --model resnet18 --epochs 10 --lr 0.0003
python -m src.evaluate --models ann cnn resnet18
streamlit run app.py