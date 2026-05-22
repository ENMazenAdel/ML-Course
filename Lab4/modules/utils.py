"""
Utility functions for clustering experiments and visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


# ==============================================================================
# Plotting Helper Functions
# ==============================================================================

def plot_elbow_and_gap(k_values, inertias, gaps, sk_list):
    """Plot elbow method and gap statistic side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(k_values, inertias, 'bo-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Number of clusters (k)')
    axes[0].set_ylabel('Inertia (Within-cluster sum of squares)')
    axes[0].set_title('Elbow Method - Original Data')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].errorbar(k_values, gaps, yerr=sk_list, fmt='ro-', linewidth=2, markersize=8, capsize=5)
    axes[1].set_xlabel('Number of clusters (k)')
    axes[1].set_ylabel('Gap Statistic')
    axes[1].set_title('Gap Statistic - Original Data')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_convergence_comparison(km_plusplus, km_random, optimal_k):
    """Plot convergence curves for K-Means++ vs random initialization."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(km_plusplus.inertia_history_, 'b-', linewidth=2, marker='o')
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Inertia')
    axes[0].set_title(f'K-Means++ (k={optimal_k}) - Convergence')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(km_random.inertia_history_, 'r-', linewidth=2, marker='o')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Inertia')
    axes[1].set_title(f'Random Init (k={optimal_k}) - Convergence')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_cluster_visualization(X_pca, km_plusplus_labels, km_random_labels, 
                               km_plusplus, km_random, optimal_k, 
                               silhouette_plusplus, silhouette_random):
    """Plot cluster results on PCA-reduced data."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # K-Means++ results
    axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=km_plusplus_labels, cmap='viridis', alpha=0.6, s=30)
    axes[0].scatter(km_plusplus.centroids[:, 0], km_plusplus.centroids[:, 1], 
                    c='red', marker='X', s=300, edgecolors='black', linewidth=2, label='Centroids')
    axes[0].set_title(f'K-Means++ (k={optimal_k}, Silhouette={silhouette_plusplus:.3f})')
    axes[0].set_xlabel('PC1')
    axes[0].set_ylabel('PC2')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Random init results
    axes[1].scatter(X_pca[:, 0], X_pca[:, 1], c=km_random_labels, cmap='viridis', alpha=0.6, s=30)
    axes[1].scatter(km_random.centroids[:, 0], km_random.centroids[:, 1], 
                    c='red', marker='X', s=300, edgecolors='black', linewidth=2, label='Centroids')
    axes[1].set_title(f'Random Init (k={optimal_k}, Silhouette={silhouette_random:.3f})')
    axes[1].set_xlabel('PC1')
    axes[1].set_ylabel('PC2')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_bic_aic_comparison(k_range, bic_scores, aic_scores, optimal_k_per_cov, cov_types):
    """Plot BIC/AIC comparison across covariance types."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()
    
    for idx, cov_type in enumerate(cov_types):
        axes[idx].plot(list(k_range), bic_scores[cov_type], 'o-', label='BIC', linewidth=2, markersize=6)
        axes[idx].plot(list(k_range), aic_scores[cov_type], 's-', label='AIC', linewidth=2, markersize=6)
        axes[idx].axvline(optimal_k_per_cov[cov_type], color='red', linestyle='--', 
                          linewidth=2, label=f'Optimal k={optimal_k_per_cov[cov_type]}')
        axes[idx].set_xlabel('Number of Components (k)')
        axes[idx].set_ylabel('Criterion Value')
        axes[idx].set_title(f'{cov_type.upper()} Covariance')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_ll_convergence(k_range, cov_types, X_scaled, best_k, GMM):
    """Plot log-likelihood convergence for all covariance types."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()
    
    for idx, cov_type in enumerate(cov_types):
        print(f"Training GMM with {cov_type.upper()} covariance (k={best_k})...")
        gmm = GMM(k=best_k, cov_type=cov_type, max_iters=100)
        gmm.fit(X_scaled)
        
        axes[idx].plot(gmm.ll_history, 'b-', linewidth=2, marker='o', markersize=4)
        axes[idx].set_xlabel('Iteration')
        axes[idx].set_ylabel('Log-Likelihood')
        axes[idx].set_title(f'{cov_type.upper()} Covariance (k={best_k})')
        axes[idx].grid(True, alpha=0.3)
        
        print(f"  Final LL: {gmm.ll_history[-1]:.4f}, Improvement: {abs(gmm.ll_history[-1] - gmm.ll_history[0]):.4f}")
    
    plt.tight_layout()
    plt.show()


def plot_pca_kmeans_tradeoffs(pca_dims, metrics_per_pca):
    """Visualize explained variance/reconstruction vs dimension and best silhouette with k annotations."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    explained = [metrics_per_pca[d]["explained_ratio"] for d in pca_dims]
    recon = [metrics_per_pca[d]["recon_error"] for d in pca_dims]
    best_sil = [metrics_per_pca[d]["best_silhouette"] for d in pca_dims]
    best_ks = [metrics_per_pca[d]["best_k"] for d in pca_dims]

    axes[0].plot(pca_dims, explained, "o-", label="Explained Variance", linewidth=2)
    axes[0].plot(pca_dims, recon, "s--", label="Reconstruction Error", linewidth=2)
    axes[0].set_xlabel("PCA Dimension")
    axes[0].set_ylabel("Ratio")
    axes[0].set_title("Variance vs Reconstruction")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(pca_dims, best_sil, "o-", color="purple", linewidth=2)
    for d, sil, k in zip(pca_dims, best_sil, best_ks):
        axes[1].text(d, sil, f"k={k}", fontsize=9, ha="center", va="bottom")
    axes[1].set_xlabel("PCA Dimension")
    axes[1].set_ylabel("Best Silhouette")
    axes[1].set_title("Clustering Quality vs Dimension")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_autoencoder_kmeans_tradeoffs(bottleneck_dims, metrics_per_bottleneck):
    """Visualize explained variance/reconstruction vs dimension and best silhouette with k annotations."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    explained = [metrics_per_bottleneck[d]["explained_ratio"] for d in bottleneck_dims]
    recon = [metrics_per_bottleneck[d]["recon_error"] for d in bottleneck_dims]
    best_sil = [metrics_per_bottleneck[d]["best_silhouette"] for d in bottleneck_dims]
    best_ks = [metrics_per_bottleneck[d]["best_k"] for d in bottleneck_dims]

    axes[0].plot(bottleneck_dims, explained, "o-", label="Explained Variance", linewidth=2)
    axes[0].plot(bottleneck_dims, recon, "s--", label="Reconstruction Error", linewidth=2)
    axes[0].set_xlabel("Bottleneck Dimension")
    axes[0].set_ylabel("Ratio")
    axes[0].set_title("Variance vs Reconstruction")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(bottleneck_dims, best_sil, "o-", color="purple", linewidth=2)
    for d, sil, k in zip(bottleneck_dims, best_sil, best_ks):
        axes[1].text(d, sil, f"k={k}", fontsize=9, ha="center", va="bottom")
    axes[1].set_xlabel("Bottleneck Dimension")
    axes[1].set_ylabel("Best Silhouette")
    axes[1].set_title("Clustering Quality vs Dimension")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_gmm_pca_dim_visuals(pca_dims, results_per_dim, X_scaled, GMM, PCA):
    """Visualize best GMM per PCA dimension with 2σ ellipses on first two PCs."""
    n = len(pca_dims)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows))
    axes = axes.flatten()

    for idx, val in enumerate(pca_dims):
        ax = axes[idx]
        r = results_per_dim[val]
        best_cov = r["best_cov"]
        best_k = r["best_k"]

        pca = PCA(n_components=val)
        pca.fit(X_scaled)
        X_pca = pca.transform(X_scaled)

        gmm = GMM(k=best_k, cov_type=best_cov, max_iters=100)
        gmm.fit(X_pca)
        labels = gmm.predict(X_pca)

        ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', alpha=0.6, s=25, edgecolors='black', linewidth=0.3)

        means_pca = gmm.means  # already in PCA space (val dims)

        for k_idx in range(best_k):
            mean_comp = means_pca[k_idx][:2]
            if best_cov == 'spherical':
                cov_full = np.eye(X_pca.shape[1]) * gmm.covs[k_idx]
            elif best_cov == 'diagonal':
                cov_full = np.diag(gmm.covs[k_idx])
            elif best_cov == 'tied':
                cov_full = gmm.covs
            else:
                cov_full = gmm.covs[k_idx]

            cov_reg = cov_full + 1e-6 * np.eye(cov_full.shape[0])
            try:
                samples = np.random.multivariate_normal(gmm.means[k_idx], cov_reg, size=400)
                cov_2d = np.cov(samples[:, :2].T)
                eigvals, eigvecs = np.linalg.eigh(cov_2d)
                eigvals = np.abs(eigvals)
                width = 4 * np.sqrt(eigvals[1])
                height = 4 * np.sqrt(eigvals[0])
                angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
                ellipse = Ellipse(xy=mean_comp, width=width, height=height, angle=angle,
                                 facecolor='none', edgecolor='red', linewidth=2, linestyle='--', alpha=0.85)
                ax.add_patch(ellipse)
            except Exception as e:
                ax.text(mean_comp[0], mean_comp[1], f"ellipse err: {type(e).__name__}", fontsize=8, color='red')

        ax.set_title(f"PCA d={val} | {best_cov.upper()} @ k={best_k}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, alpha=0.3)

    # Hide unused subplots if any
    for j in range(idx + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()


def plot_gmm_autoencoder_dim_visuals(bottleneck_dims, results_per_dim, X_scaled, GMM, Autoencoder):
    """Visualize best GMM per autoencoder bottleneck dimension with 2σ ellipses on first two bottleneck features."""
    n = len(bottleneck_dims)
    ncols = 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows))
    axes = axes.flatten()

    for idx, val in enumerate(bottleneck_dims):
        ax = axes[idx]
        r = results_per_dim[val]
        best_cov = r["best_cov"]
        best_k = r["best_k"]

        # Train autoencoder for this dimension
        ae = Autoencoder(X_scaled.shape[1], hidden_dims=[16, 12, 8], bottleneck_dim=val, activation='relu')
        ae.train(X_scaled, epochs=50, batch_size=32, lr=0.01)
        X_ae = ae.get_bottleneck(X_scaled)

        # Train GMM on autoencoder representation
        gmm = GMM(k=best_k, cov_type=best_cov, max_iters=100)
        gmm.fit(X_ae)
        labels = gmm.predict(X_ae)

        # Plot data points in first two bottleneck dimensions
        ax.scatter(X_ae[:, 0], X_ae[:, 1], c=labels, cmap='viridis', alpha=0.6, s=25, edgecolors='black', linewidth=0.3)

        means_ae = gmm.means  # already in autoencoder space (val dims)

        for k_idx in range(best_k):
            mean_comp = means_ae[k_idx][:2]
            if best_cov == 'spherical':
                cov_full = np.eye(X_ae.shape[1]) * gmm.covs[k_idx]
            elif best_cov == 'diagonal':
                cov_full = np.diag(gmm.covs[k_idx])
            elif best_cov == 'tied':
                cov_full = gmm.covs
            else:
                cov_full = gmm.covs[k_idx]

            cov_reg = cov_full + 1e-6 * np.eye(cov_full.shape[0])
            try:
                samples = np.random.multivariate_normal(gmm.means[k_idx], cov_reg, size=400)
                cov_2d = np.cov(samples[:, :2].T)
                eigvals, eigvecs = np.linalg.eigh(cov_2d)
                eigvals = np.abs(eigvals)
                width = 4 * np.sqrt(eigvals[1])
                height = 4 * np.sqrt(eigvals[0])
                angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
                ellipse = Ellipse(xy=mean_comp, width=width, height=height, angle=angle,
                                 facecolor='none', edgecolor='red', linewidth=2, linestyle='--', alpha=0.85)
                ax.add_patch(ellipse)
            except Exception as e:
                ax.text(mean_comp[0], mean_comp[1], f"ellipse err: {type(e).__name__}", fontsize=8, color='red')

        ax.set_title(f"Autoencoder d={val} | {best_cov.upper()} @ k={best_k}")
        ax.set_xlabel("Bottleneck Dim 1")
        ax.set_ylabel("Bottleneck Dim 2")
        ax.grid(True, alpha=0.3)

    # Hide unused subplots if any
    for j in range(idx + 1, len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.show()


def plot_gmm_clusters(X_pca, X_scaled, best_k, cov_types, pca_model, GMM):
    """Plot GMM cluster results with normal distribution ellipses in 2D PCA space."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    print("\n📊 Drawing GMM cluster visualizations with Gaussian ellipses...")
    
    for idx, cov_type in enumerate(cov_types):
        print(f"\n  Processing {cov_type.upper()}...")
        gmm = GMM(k=best_k, cov_type=cov_type, max_iters=100)
        gmm.fit(X_scaled)
        gmm_labels = gmm.predict(X_scaled)
        
        # Plot data points colored by cluster
        axes[idx].scatter(X_pca[:, 0], X_pca[:, 1], c=gmm_labels, cmap='viridis', 
                          alpha=0.6, s=30, edgecolors='black', linewidth=0.5)
        
        # Get means in PCA space
        means_pca = pca_model.transform(gmm.means)
        
        # Draw Gaussian ellipses using samples
        for k_idx in range(best_k):
            mean_orig = gmm.means[k_idx]
            mean_pca = means_pca[k_idx]
            
            # Get covariance in original space
            if cov_type == 'spherical':
                cov = np.eye(X_scaled.shape[1]) * gmm.covs[k_idx]
            elif cov_type == 'diagonal':
                cov = np.diag(gmm.covs[k_idx])
            elif cov_type == 'tied':
                cov = gmm.covs
            else:  # full
                cov = gmm.covs[k_idx]
            
            # Add small regularization to avoid singular matrices
            cov_reg = cov + 1e-6 * np.eye(cov.shape[0])
            
            # Sample from the Gaussian component
            try:
                samples = np.random.multivariate_normal(mean_orig, cov_reg, size=500)
                samples_pca = pca_model.transform(samples)
                
                # Compute covariance in 2D PCA space
                cov_2d = np.cov(samples_pca[:, :2].T)
                
                # Eigendecomposition for ellipse
                eigvals, eigvecs = np.linalg.eigh(cov_2d)
                eigvals = np.abs(eigvals)  # Ensure positive
                
                # Ellipse parameters
                width = 4 * np.sqrt(eigvals[1])   # 2-sigma
                height = 4 * np.sqrt(eigvals[0])  # 2-sigma
                angle = np.degrees(np.arctan2(eigvecs[1, 1], eigvecs[0, 1]))
                
                # Create and add ellipse
                ellipse = Ellipse(xy=mean_pca, width=width, height=height, angle=angle,
                                 facecolor='none', edgecolor='red', linewidth=2.5, 
                                 linestyle='--', alpha=0.85)
                axes[idx].add_patch(ellipse)
                print(f"    ✓ Component {k_idx}: ellipse added")
                
            except Exception as e:
                print(f"    ✗ Component {k_idx}: {type(e).__name__}: {str(e)[:50]}")
        
        axes[idx].set_title(f'GMM: {cov_type.upper()} (k={best_k})\nRed dashed = Normal (2σ)')
        axes[idx].set_xlabel('PC1')
        axes[idx].set_ylabel('PC2')
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    print("✅ Visualization complete!")


# ==============================================================================
# Model Selection Helper Functions
# ==============================================================================

def bic(n_params, log_likelihood, n_samples):
    """Bayesian Information Criterion: lower is better"""
    return n_params * np.log(n_samples) - 2 * log_likelihood


def aic(n_params, log_likelihood):
    """Akaike Information Criterion: lower is better"""
    return 2 * n_params - 2 * log_likelihood


def gmm_n_params(n_features, n_components, cov_type):
    """Estimate number of parameters in GMM"""
    n_weights = n_components - 1
    n_means = n_components * n_features
    if cov_type == 'full':
        n_cov = n_components * n_features * (n_features + 1) // 2
    elif cov_type == 'diagonal':
        n_cov = n_components * n_features
    elif cov_type == 'spherical':
        n_cov = n_components
    elif cov_type == 'tied':
        n_cov = n_features * (n_features + 1) // 2
    return n_weights + n_means + n_cov
