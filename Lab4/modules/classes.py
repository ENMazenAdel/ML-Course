import numpy as np

try:
    from scipy.stats import multivariate_normal
except Exception:
    multivariate_normal = None

__all__ = [
    "standardize",
    "PCA",
    "Layer",
    "Autoencoder",
    "KMeans",
    "GMM",
]


def standardize(X: np.ndarray) -> np.ndarray:
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1e-8
    return (X - mean) / std


class PCA:
    def __init__(self, n_components: int | None = None):
        self.n_components = n_components
        self.components = None
        self.mean = None
        self.eigenvalues = None
        self.explained_variance_ratio_ = None

    def fit(self, X: np.ndarray) -> None:
        self.mean = np.mean(X, axis=0)
        X_centered = X - self.mean
        cov = np.cov(X_centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        self.eigenvalues = eigenvalues
        if self.n_components is None:
            self.n_components = X.shape[1]
        self.components = eigenvectors[:, : self.n_components]
        total_variance = np.sum(eigenvalues)
        self.explained_variance_ratio_ = eigenvalues[: self.n_components] / total_variance

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_centered = X - self.mean
        return np.dot(X_centered, self.components)

    def inverse_transform(self, X_transformed: np.ndarray) -> np.ndarray:
        return np.dot(X_transformed, self.components.T) + self.mean

    def reconstruction_error(self, X: np.ndarray) -> float:
        X_transformed = self.transform(X)
        X_reconstructed = self.inverse_transform(X_transformed)
        return float(np.mean((X - X_reconstructed) ** 2))


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def _relu_deriv(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def _sigmoid_deriv(x: np.ndarray) -> np.ndarray:
    s = _sigmoid(x)
    return s * (1 - s)


def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def _tanh_deriv(x: np.ndarray) -> np.ndarray:
    return 1 - np.tanh(x) ** 2


class Layer:
    def __init__(self, in_dim: int, out_dim: int, activation: str = "relu"):
        self.W = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)
        self.b = np.zeros((1, out_dim))
        if activation == "relu":
            self.act, self.act_deriv = _relu, _relu_deriv
        elif activation == "sigmoid":
            self.act, self.act_deriv = _sigmoid, _sigmoid_deriv
        elif activation == "tanh":
            self.act, self.act_deriv = _tanh, _tanh_deriv
        else:
            self.act, self.act_deriv = (lambda x: x), (lambda x: np.ones_like(x))
        self.last_input = None
        self.last_z = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.last_input = x
        self.last_z = np.dot(x, self.W) + self.b
        return self.act(self.last_z)

    def backward(self, da: np.ndarray, lr: float, l2: float) -> np.ndarray:
        dz = da * self.act_deriv(self.last_z)
        dW = np.dot(self.last_input.T, dz) / self.last_input.shape[0]
        db = np.mean(dz, axis=0, keepdims=True)
        dx = np.dot(dz, self.W.T)
        self.W -= lr * (dW + l2 * self.W)
        self.b -= lr * db
        return dx


class Autoencoder:
    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        bottleneck_dim: int,
        activation: str = "relu",
    ):
        self.layers: list[Layer] = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            self.layers.append(Layer(prev_dim, h_dim, activation))
            prev_dim = h_dim
        self.layers.append(Layer(prev_dim, bottleneck_dim, activation))
        prev_dim = bottleneck_dim
        for h_dim in reversed(hidden_dims):
            self.layers.append(Layer(prev_dim, h_dim, activation))
            prev_dim = h_dim
        self.layers.append(Layer(prev_dim, input_dim, "linear"))

    def forward(self, X: np.ndarray) -> np.ndarray:
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def get_bottleneck(self, X: np.ndarray) -> np.ndarray:
        out = X
        mid_idx = (len(self.layers) - 1) // 2
        for i in range(mid_idx + 1):
            out = self.layers[i].forward(out)
        return out

    def train(
        self,
        X: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 0.01,
        l2: float = 1e-4,
        lr_decay: float = 0.95,
    ) -> list[float]:
        history: list[float] = []
        for _ in range(epochs):
            indices = np.random.permutation(X.shape[0])
            X_shuffled = X[indices]
            for i in range(0, X.shape[0], batch_size):
                batch = X_shuffled[i : i + batch_size]
                out = self.forward(batch)
                grad = 2.0 * (out - batch) / batch.shape[0]
                for layer in reversed(self.layers):
                    grad = layer.backward(grad, lr, l2)
            lr *= lr_decay
        return history


class KMeans:
    def __init__(self, k: int = 2, init: str = "k-means++", max_iters: int = 100, tol: float = 1e-4):
        self.k, self.init, self.max_iters, self.tol = k, init, max_iters, tol
        self.centroids = None
        self.inertia_history_: list[float] = []

    def _init_centroids(self, X: np.ndarray) -> np.ndarray:
        if self.init == "random":
            return X[np.random.choice(X.shape[0], self.k, replace=False)]
        centroids = [X[np.random.randint(X.shape[0])]]
        for _ in range(1, self.k):
            dist_sq = np.array([min([np.sum((x - c) ** 2) for c in centroids]) for x in X])
            total = dist_sq.sum()
            # If all distances are zero or numerically degenerate, fall back to
            # uniform random choice to avoid NaN probabilities.
            if not np.isfinite(total) or total <= 0:
                idx = np.random.choice(X.shape[0])
            else:
                probs = dist_sq / total
                if not np.isfinite(probs).all():
                    idx = np.random.choice(X.shape[0])
                else:
                    probs = probs / probs.sum()
                    idx = np.random.choice(X.shape[0], p=probs)
            centroids.append(X[idx])
        return np.array(centroids)

    def fit(self, X: np.ndarray) -> np.ndarray:
        self.centroids = self._init_centroids(X)
        for _ in range(self.max_iters):
            distances = np.sqrt(((X[:, np.newaxis] - self.centroids) ** 2).sum(axis=2))
            labels = np.argmin(distances, axis=1)
            current_inertia = np.sum((X - self.centroids[labels]) ** 2)
            self.inertia_history_.append(float(current_inertia))
            new_centroids = []
            for j in range(self.k):
                points_in_cluster = X[labels == j]
                if len(points_in_cluster) > 0:
                    new_centroids.append(points_in_cluster.mean(axis=0))
                else:
                    new_centroids.append(self.centroids[j])
            new_centroids = np.array(new_centroids)
            if np.all(np.abs(new_centroids - self.centroids) < self.tol):
                break
            self.centroids = new_centroids
        return labels


class GMM:
    def __init__(self, k: int = 2, cov_type: str = "full", max_iters: int = 100, tol: float = 1e-4):
        self.k, self.cov_type, self.max_iters, self.tol = k, cov_type, max_iters, tol
        self.weights = None
        self.means = None
        self.covs = None
        self.ll_history: list[float] = []

    def _init_params(self, X: np.ndarray) -> None:
        n_samples, n_features = X.shape
        self.weights = np.ones(self.k) / self.k
        self.means = X[np.random.choice(n_samples, self.k, replace=False)]
        if self.cov_type == "full":
            self.covs = np.array([np.eye(n_features) for _ in range(self.k)])
        elif self.cov_type == "tied":
            self.covs = np.eye(n_features)
        elif self.cov_type == "diagonal":
            self.covs = np.array([np.ones(n_features) for _ in range(self.k)])
        elif self.cov_type == "spherical":
            self.covs = np.ones(self.k)

    def fit(self, X: np.ndarray) -> None:
        if multivariate_normal is None:
            raise ImportError("SciPy is required for GMM. Install with 'py -m pip install scipy'.")
        n_samples, n_features = X.shape
        self._init_params(X)
        prev_ll = -np.inf
        for _ in range(self.max_iters):
            resp = np.zeros((n_samples, self.k))
            reg = np.eye(n_features) * 1e-6
            for j in range(self.k):
                c = self.covs[j] if self.cov_type != "tied" else self.covs
                if self.cov_type == "diagonal":
                    c_eff = np.diag(c)
                elif self.cov_type == "spherical":
                    c_eff = c * np.eye(n_features)
                else:
                    c_eff = c
                resp[:, j] = self.weights[j] * multivariate_normal.pdf(X, mean=self.means[j], cov=c_eff + reg)
            sum_resp = resp.sum(axis=1, keepdims=True)
            sum_resp[sum_resp == 0] = 1e-12
            resp /= sum_resp
            ll = float(np.sum(np.log(sum_resp)))
            self.ll_history.append(ll)
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll
            Nj = resp.sum(axis=0)
            self.weights = Nj / n_samples
            self.means = np.dot(resp.T, X) / Nj[:, np.newaxis]
            if self.cov_type == "full":
                for j in range(self.k):
                    diff = X - self.means[j]
                    self.covs[j] = np.dot(resp[:, j] * diff.T, diff) / Nj[j]
            elif self.cov_type == "tied":
                tied_cov = np.zeros((n_features, n_features))
                for j in range(self.k):
                    diff = X - self.means[j]
                    tied_cov += np.dot(resp[:, j] * diff.T, diff)
                self.covs = tied_cov / n_samples
            elif self.cov_type == "diagonal":
                for j in range(self.k):
                    diff = X - self.means[j]
                    self.covs[j] = np.sum(resp[:, j, np.newaxis] * (diff ** 2), axis=0) / Nj[j]
            elif self.cov_type == "spherical":
                for j in range(self.k):
                    diff = X - self.means[j]
                    self.covs[j] = np.sum(resp[:, j] * np.sum(diff ** 2, axis=1)) / (Nj[j] * n_features)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if multivariate_normal is None:
            raise ImportError("SciPy is required for GMM. Install with 'py -m pip install scipy'.")
        n_samples, n_features = X.shape
        resp = np.zeros((n_samples, self.k))
        reg = np.eye(n_features) * 1e-6
        for j in range(self.k):
            c = self.covs[j] if self.cov_type != "tied" else self.covs
            if self.cov_type == "diagonal":
                c_eff = np.diag(c)
            elif self.cov_type == "spherical":
                c_eff = c * np.eye(n_features)
            else:
                c_eff = c
            resp[:, j] = self.weights[j] * multivariate_normal.pdf(X, mean=self.means[j], cov=c_eff + reg)
        return np.argmax(resp, axis=1)
