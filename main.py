import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm, metrics
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, f1_score
from skimage.feature import hog
from torchvision.datasets import EMNIST
from torchvision import transforms
from sklearn.utils import resample
import time

# --- 1. Load Dataset EMNIST (letters) ---
print("Memuat dataset EMNIST...")
transform = transforms.Compose([transforms.ToTensor()])

dataset = EMNIST(root="./data", split="letters", train=True, download=True, transform=transform)
images = dataset.data.numpy()
labels = dataset.targets.numpy()

# --- 2. Sampling: 500 sample per kelas (total 26 kelas * 500 = 13.000) ---
print("Melakukan sampling data seimbang...")
X_sampled = []
y_sampled = []

for cls in range(1, 27):  # EMNIST letters label: 1-26
    idx = np.where(labels == cls)[0]
    sampled_idx = resample(idx, n_samples=500, random_state=42)
    X_sampled.append(images[sampled_idx])
    y_sampled.append(labels[sampled_idx])

X_sampled = np.vstack(X_sampled)
y_sampled = np.hstack(y_sampled)

# --- 3. Ekstraksi Fitur HOG ---
print("Ekstraksi fitur HOG...")
hog_features = []
for img in X_sampled:
    fd = hog(img, orientations=9, pixels_per_cell=(8, 8),
             cells_per_block=(2, 2), block_norm='L2-Hys')
    hog_features.append(fd)

X_hog = np.array(hog_features)
y = y_sampled

print(f"Shape fitur HOG: {X_hog.shape}")

# --- 4. Inisialisasi Model SVM ---
model = svm.SVC(kernel='linear', C=1)

# --- 5. Leave-One-Out Cross Validation (LOOCV) ---
print("Evaluasi menggunakan Leave-One-Out Cross Validation (LOOCV)...")
loo = LeaveOneOut()
predictions = []
true_labels = []

start_time = time.time()

for train_index, test_index in loo.split(X_hog):
    X_train, X_test = X_hog[train_index], X_hog[test_index]
    y_train, y_test = y[train_index], y[test_index]
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    predictions.append(y_pred[0])
    true_labels.append(y_test[0])

end_time = time.time()

# --- 6. Evaluasi Hasil ---
print("\nEvaluasi performa model:")
cm = confusion_matrix(true_labels, predictions)
acc = accuracy_score(true_labels, predictions)
prec = precision_score(true_labels, predictions, average='macro')
f1 = f1_score(true_labels, predictions, average='macro')

print("Confusion Matrix:\n", cm)
print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"F1-Score  : {f1:.4f}")
print(f"Waktu proses total: {(end_time - start_time)/60:.2f} menit")

# --- 7. Visualisasi Confusion Matrix ---
plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title("Confusion Matrix - EMNIST Letters (HOG + SVM)")
plt.colorbar()
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()
