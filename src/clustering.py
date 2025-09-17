
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
import pandas as pd

def run_kmeans(X: pd.DataFrame, n_clusters=4):
    model = KMeans(n_clusters=n_clusters, random_state=42)
    labels = model.fit_predict(X)
    score = silhouette_score(X, labels)
    return labels, model, score

def run_gmm(X: pd.DataFrame, n_components=4):
    model = GaussianMixture(n_components=n_components, random_state=42)
    labels = model.fit_predict(X)
    score = silhouette_score(X, labels)
    return labels, model, score
