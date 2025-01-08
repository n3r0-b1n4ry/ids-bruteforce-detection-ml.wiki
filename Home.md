Welcome to the ids-bruteforce-detection-ml wiki!
# Hướng dẫn chạy mã Python để phát hiện xâm nhập

Trang này hướng dẫn cách thiết lập và chạy mã Python nhằm phát hiện xâm nhập từ tập dữ liệu IDS. Hướng dẫn bao gồm các bước từ cài đặt môi trường, tải dữ liệu, xử lý dữ liệu đến huấn luyện mô hình.

---

## 1. Yêu cầu hệ thống

### Phần mềm cần thiết:
- Python >= 3.8
- pip >= 20.0

### Thư viện cần cài đặt:

```bash
pip install numpy pandas matplotlib scikit-learn imbalanced-learn joblib
```

Nếu sử dụng GPU, bạn có thể cần cài đặt thêm:

```bash
pip install tensorflow-gpu
```

---

## 2. Cấu trúc thư mục

Tạo cấu trúc thư mục sau:

```
project-folder/
|-- dataset/
|   |-- ids_intrusion_14022018.csv
|-- modules/
|   |-- __init__.py
|   |-- fixDataType.py
|   |-- transformTargetLabel.py
|-- main.py
```

- **dataset/**: Thư mục chứa file dữ liệu.
- **modules/**: Thư mục chứa các hàm xử lý dữ liệu tự định nghĩa.
- **main.py**: File chứa mã chính.

---

## 3. Chuẩn bị dữ liệu

Tải tập dữ liệu `ids_intrusion_14022018.csv` và lưu vào thư mục `dataset/`. Bạn có thể thay đổi đường dẫn trong mã nếu cần.

---

## 4. Mô tả các bước trong mã chính

### Nhập thư viện và thiết lập môi trường

```python
import numpy as np
import pandas as pd
import os
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
import pickle

# Import custom functions
from modules import fixDataType, transformTargetLabel
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
```

- **os.environ["LOKY_MAX_CPU_COUNT"]**: Giới hạn số luồng CPU để giảm tải tài nguyên.

### Tải và xử lý dữ liệu

1. **Tải dữ liệu**:

```python
raw_data = pd.read_csv("./dataset/ids_intrusion_14022018.csv", low_memory=False)
```

2. **Chỉnh sửa kiểu dữ liệu**:

```python
raw_data = fixDataType(raw_data)
```

3. **Xử lý giá trị vô hạn và thiếu**:

```python
processed_data = raw_data.replace(["Infinity", "infinity"], np.inf)
processed_data = processed_data.replace([np.inf, -np.inf], np.nan)
processed_data.dropna(inplace=True)
```

4. **Biến đổi nhãn mục tiêu**:

```python
processed_data = transformTargetLabel(processed_data)
```

### Cân bằng dữ liệu với SMOTE

```python
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)
```

### Tách dữ liệu

```python
X_train, X_temp, y_train, y_temp = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
```

### Huấn luyện mô hình Random Forest

```python
rf_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf_grid_search = GridSearchCV(RandomForestClassifier(random_state=42), rf_param_grid, cv=cv, scoring='f1', n_jobs=-1)
rf_grid_search.fit(X_train, y_train)
```

Lưu mô hình:

```python
with open('random_forest_model.pkl', 'wb') as file:
    pickle.dump(rf_best_model, file)
```

### Đánh giá mô hình

1. **Báo cáo phân loại**:

```python
print(classification_report(y_val, rf_predictions))
```

2. **Vẽ đường ROC**:

```python
plt.figure()
plt.plot(fpr, tpr, label=f"Random Forest (AUC = {roc_auc:.2f})")
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc='lower right')
plt.savefig("random_forest_roc_curve.png")
```

---

## 5. Chạy mã

Chạy mã chính bằng lệnh:

```bash
python main.py
```

---

## 6. Kết quả

1. **Mô hình**: File `random_forest_model.pkl` chứa mô hình đã huấn luyện.
2. **Biểu đồ ROC**: File `random_forest_roc_curve.png` chứa đường cong ROC của mô hình Random Forest.
