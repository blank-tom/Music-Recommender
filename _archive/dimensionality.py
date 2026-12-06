import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD

class DimensionalityReducer:
    def __init__(self, n_components: int = 10, method: str = "pca"):
        self.n_components = n_components
        self.method = method.lower()
        self.model = None

    def fit_transform(self, feature_matrix: np.ndarray) -> np.ndarray:
        num_samples, num_features = feature_matrix.shape
        
        # 1. Dimensional Guard: Skip reduction if existing features are already <= target components
        if num_features <= self.n_components:
            return feature_matrix
            
        # 2. Dynamic Component Clamping: Ensure n_components <= min(num_samples, num_features)
        effective_components = min(self.n_components, num_samples, num_features)
        
        # 3. Instantiate selected decomposition model
        if self.method == "svd":
            self.model = TruncatedSVD(
                n_components=effective_components, 
                random_state=42
            )
        else:
            self.model = PCA(
                n_components=effective_components, 
                random_state=42
            )
            
        # 4. Fit model and transform matrix into lower dimensions
        return self.model.fit_transform(feature_matrix)

    def get_explained_variance_ratio(self) -> float:
        if self.model is None:
            return 1.0
            
        return float(np.sum(self.model.explained_variance_ratio_))
