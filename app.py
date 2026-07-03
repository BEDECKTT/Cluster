import streamlit as st
import pandas as pd
import numpy as np

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt

st.set_page_config(
    page_title="PCA + K-Means + SVM",
    layout="wide"
)

st.title("Reconocimiento de Dígitos con PCA, K-Means y SVM - Robi Williams Mejia 20191004767")

st.write(
    """
    Aplicación desarrollada utilizando el dataset MNIST.
    """
)

# -----------------------------
# Cargar Dataset
# -----------------------------

@st.cache_data
def load_data():
    df = pd.read_csv("train.csv")
    return df

df = load_data()

X = df.drop("label", axis=1)
y = df["label"]

# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.header("Configuración")

n_components = st.sidebar.slider(
    "Número de componentes PCA",
    min_value=2,
    max_value=100,
    value=30
)

n_clusters = st.sidebar.slider(
    "Número de Clusters",
    min_value=2,
    max_value=20,
    value=10
)

# -----------------------------
# PCA
# -----------------------------

pca = PCA(n_components=n_components)

X_pca = pca.fit_transform(X)

st.header("Reducción de Dimensionalidad")

st.write(f"Componentes seleccionados: {n_components}")

st.write(
    f"Varianza explicada: {pca.explained_variance_ratio_.sum()*100:.2f}%"
)

# -----------------------------
# Visualización
# -----------------------------

st.header("Visualización PCA (2D)")

pca2 = PCA(n_components=2)

X2 = pca2.fit_transform(X)

fig, ax = plt.subplots(figsize=(8,6))

scatter = ax.scatter(
    X2[:,0],
    X2[:,1],
    c=y,
    cmap="tab10",
    s=8
)

ax.set_xlabel("PC1")
ax.set_ylabel("PC2")

st.pyplot(fig)

# -----------------------------
# KMeans
# -----------------------------

st.header("Agrupamiento K-Means")

kmeans = KMeans(
    n_clusters=n_clusters,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_pca)

fig2, ax2 = plt.subplots(figsize=(8,6))

ax2.scatter(
    X2[:,0],
    X2[:,1],
    c=clusters,
    cmap="viridis",
    s=8
)

ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")

st.pyplot(fig2)

# -----------------------------
# SVM
# -----------------------------

st.header("Clasificación SVM")

X_train, X_test, y_train, y_test = train_test_split(
    X_pca,
    y,
    test_size=0.2,
    random_state=42
)

svm = SVC(kernel="rbf")

svm.fit(X_train, y_train)

pred = svm.predict(X_test)

acc = accuracy_score(y_test, pred)

st.metric("Accuracy", f"{acc:.4f}")

st.subheader("Matriz de Confusión")

cm = confusion_matrix(y_test, pred)

st.dataframe(pd.DataFrame(cm))

st.subheader("Reporte de Clasificación")

report = classification_report(
    y_test,
    pred,
    output_dict=True
)

st.dataframe(pd.DataFrame(report).transpose())

# -----------------------------
# Predicción
# -----------------------------

st.header("Probar una imagen del Dataset")

indice = st.slider(
    "Seleccionar índice",
    0,
    len(df)-1,
    0
)

imagen = X.iloc[indice].values.reshape(28,28)

fig3, ax3 = plt.subplots()

ax3.imshow(imagen,cmap="gray")

ax3.axis("off")

st.pyplot(fig3)

real = y.iloc[indice]

prediccion = svm.predict(
    pca.transform(
        [X.iloc[indice]]
    )
)[0]

st.success(f"Etiqueta real: {real}")

st.info(f"Predicción SVM: {prediccion}")
