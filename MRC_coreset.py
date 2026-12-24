
class MRCShannonEntropySampler(BaseSampler):
    """
    Multi-Run Greedy K-Center with Shannon Entropy Selection.

    Steps:
        1. Optional Gaussian random projection.
        2. Multiple independent greedy K-Center runs.
        3. Compute residual distances to nearest selected centers.
        4. Estimate normalized Shannon entropy using a fixed histogram.
        5. Select the candidate coreset with minimum entropy.
        6. Return original, unprojected features.

    All distance and entropy computations are performed on GPU
    when a CUDA device is specified.
    """

    def __init__(
        self,
        percentage: float = 0.1,
        n_runs: int = 5,
        proj_dim: int = 128,
        entropy_bins: int = 32,
        random_state: int = 0,
        device: str = "cuda",
    ):
        super().__init__(percentage)

        if n_runs < 1:
            raise ValueError("n_runs must be >= 1")

        if entropy_bins < 2:
            raise ValueError("entropy_bins must be >= 2")

        if not 0 < percentage <= 1:
            raise ValueError("percentage must be in (0, 1]")

        self.n_runs = n_runs
        self.proj_dim = proj_dim
        self.entropy_bins = entropy_bins
        self.random_state = random_state
        self.device = torch.device(device)

        # Statistics for experiment analysis
        self.run_statistics = []
        self.best_entropy = None
        self.best_run = None

    def _convert_input(self, X):
        """Convert input features to float32 Tensor on selected device."""

        if isinstance(X, torch.Tensor):
            return X.detach().to(
                device=self.device,
                dtype=torch.float32
            )

        return torch.as_tensor(
            X,
            dtype=torch.float32,
            device=self.device
        )

    def _project(self, X, generator):
        """Gaussian random projection."""

        if self.proj_dim is None or self.proj_dim >= X.shape[1]:
            return X

        if self.proj_dim < 1:
            raise ValueError("proj_dim must be positive or None")

        D = X.shape[1]

        projection = torch.randn(
            D,
            self.proj_dim,
            device=self.device,
            dtype=X.dtype,
            generator=generator
        ) / math.sqrt(self.proj_dim)

        return X @ projection

    @torch.no_grad()
    def _greedy_kcenter(self, X, k, generator):
        """
        Greedy farthest-first K-Center selection.

        Uses squared Euclidean distances for faster GPU computation.
        """

        N = X.shape[0]

        selected = torch.empty(
            k,
            dtype=torch.long,
            device=self.device
        )

        selected_mask = torch.zeros(
            N,
            dtype=torch.bool,
            device=self.device
        )

        # Precompute squared feature norms
        x_norm = torch.sum(X * X, dim=1)

        # Random initial center
        first = torch.randint(
            0,
            N,
            (1,),
            device=self.device,
            generator=generator
        ).squeeze(0)

        selected[0] = first
        selected_mask[first] = True

        center = X[first]

        # Initial minimum squared distances
        min_dist_sq = (
            x_norm
            + torch.sum(center * center)
            - 2.0 * torch.mv(X, center)
        ).clamp_min_(0)

        for i in range(1, k):

            # Prevent selecting an already selected index
            candidate_distances = min_dist_sq.masked_fill(
                selected_mask,
                -torch.inf
            )

            # Select the farthest point
            next_idx = torch.argmax(candidate_distances)

            selected[i] = next_idx
            selected_mask[next_idx] = True

            center = X[next_idx]

            # Compute distance to the new center
            new_dist_sq = (
                x_norm
                + torch.sum(center * center)
                - 2.0 * torch.mv(X, center)
            ).clamp_min_(0)

            # Update minimum distances
            min_dist_sq = torch.minimum(
                min_dist_sq,
                new_dist_sq
            )

        # Residual Euclidean distances
        min_dist_sq = torch.where(
            selected_mask,
            torch.zeros_like(min_dist_sq),
            min_dist_sq
        )

        residual_distances = torch.sqrt(min_dist_sq)

        return selected, residual_distances

    @torch.no_grad()
    def _compute_entropy(self, distances, hist_max):
        """
        Normalized Shannon entropy of residual-distance distribution.
        """

        distances = distances.float().clamp(
            min=0.0,
            max=hist_max
        )

        # Fixed histogram range shared by all runs
        hist = torch.histc(
            distances,
            bins=self.entropy_bins,
            min=0.0,
            max=hist_max
        )

        # Probability distribution
        probabilities = hist / hist.sum().clamp_min(1e-12)

        # Ignore empty histogram bins
        probabilities = probabilities[probabilities > 0]

        # Shannon entropy in bits
        entropy = -torch.sum(
            probabilities * torch.log2(probabilities)
        )

        # Normalize to [0, 1]
        normalized_entropy = (
            entropy / math.log2(self.entropy_bins)
        )

        return normalized_entropy

    @torch.no_grad()
    def run(self, features):

        self._store_type(features)

        original_features = features

        X = self._convert_input(features)

        if X.ndim != 2:
            raise ValueError("Features must have shape [N, D]")

        N = X.shape[0]

        if N == 0:
            raise ValueError("Feature bank is empty")

        k = max(
            1,
            int(N * self.percentage)
        )

        if k >= N:
            self.best_entropy = 0.0
            self.best_run = None
            self.run_statistics = []
            return features

        # Separate generators ensure reproducibility
        projection_generator = torch.Generator(
            device=self.device
        )
        projection_generator.manual_seed(self.random_state)

        selection_generator = torch.Generator(
            device=self.device
        )
        selection_generator.manual_seed(self.random_state + 1)

        # Projection is performed only once
        Xp = self._project(
            X,
            projection_generator
        )

        # -------------------------------------------------
        # Common histogram range for all candidate runs
        # -------------------------------------------------

        global_center = Xp.mean(
            dim=0,
            keepdim=True
        )

        max_radius = torch.linalg.vector_norm(
            Xp - global_center,
            dim=1
        ).max()

        hist_max = max(
            float(max_radius.item()) * 2.0 * (1.0 + 1e-6),
            1e-8
        )

        # -------------------------------------------------
        # Multiple K-Center runs
        # -------------------------------------------------

        best_score = float("inf")
        best_selected = None

        self.run_statistics = []

        for run_idx in range(self.n_runs):

            selected, distances = self._greedy_kcenter(
                Xp,
                k,
                selection_generator
            )

            # Shannon entropy
            entropy = self._compute_entropy(
                distances,
                hist_max
            )

            score_value = float(entropy.item())

            # Additional diagnostic metrics
            mean_distance = float(distances.mean().item())
            max_distance = float(distances.max().item())

            self.run_statistics.append({
                "run": run_idx + 1,
                "start_index": int(selected[0].item()),
                "entropy": score_value,
                "mean_distance": mean_distance,
                "max_distance": max_distance
            })

            # Select minimum entropy candidate
            if score_value < best_score:

                best_score = score_value
                best_selected = selected.clone()
                self.best_run = run_idx + 1

        self.best_entropy = best_score

        # Sort selected indices
        best_selected = torch.sort(best_selected).values

        # -------------------------------------------------
        # Return original features, not projected features
        # -------------------------------------------------

        if isinstance(original_features, torch.Tensor):

            indices = best_selected.to(
                original_features.device
            )

            subset = original_features.index_select(
                0,
                indices
            )

        else:

            indices = best_selected.cpu().numpy()

            subset = original_features[indices]

        return subset
