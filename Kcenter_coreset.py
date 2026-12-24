
class ApproximateKCenterGreedySamplerGPU(BaseSampler):

    def __init__(
        self,
        percentage: float,
        device: torch.device,
        number_of_starting_points: int = 10,
        batch_size=None,
    ):
        super().__init__(percentage)

        self.device = torch.device(device)

        if number_of_starting_points < 1:
            raise ValueError(
                "number_of_starting_points must be >= 1"
            )

        if batch_size is not None and batch_size < 1:
            raise ValueError(
                "batch_size must be positive or None"
            )

        self.number_of_starting_points = (
            number_of_starting_points
        )
        self.batch_size = batch_size

    @torch.no_grad()
    def run(self, features):

        self._store_type(features)

        # Transfer features to GPU only once.
        if isinstance(features, np.ndarray):

            X = torch.from_numpy(
                np.ascontiguousarray(
                    features,
                    dtype=np.float32
                )
            ).to(self.device)

        else:

            X = features.detach().to(
                device=self.device,
                dtype=torch.float32
            ).contiguous()

        if (
            X.ndim != 2
            or X.shape[0] == 0
            or X.shape[1] == 0
        ):
            raise ValueError(
                "Expected a non-empty [N, D] feature bank"
            )

        N = X.shape[0]

        K = min(
            N,
            max(1, int(N * self.percentage))
        )

        # GPU-based K-Center selection.
        indices = self._approximate_kcenter_greedy(
            X, K
        )

        subset = X.index_select(0, indices)

        # Store indices for experimental verification.
        self.selected_indices_ = indices.cpu().numpy()

        # Restore original input type and device.
        if self.features_is_numpy:
            return subset.cpu().numpy()

        return subset.to(self.features_device)

    def _compute_min_distances(self, X, centers):

        N = X.shape[0]
        block = self.batch_size or N

        min_distances = torch.empty(
            N,
            device=X.device,
            dtype=X.dtype
        )

        for start in range(0, N, block):

            end = min(start + block, N)

            distances = torch.cdist(
                X[start:end],
                centers,
                p=2,
                compute_mode=(
                    "donot_use_mm_for_euclid_dist"
                )
            )

            if centers.shape[0] == 1:

                min_distances[start:end] = (
                    distances[:, 0]
                )

            else:

                min_distances[start:end] = (
                    distances.amin(dim=1)
                )

        return min_distances

    def _approximate_kcenter_greedy(self, X, K):

        N = X.shape[0]

        if K >= N:
            return torch.arange(
                N, device=X.device
            )

        # Limit starting points to the coreset size.
        M = min(
            self.number_of_starting_points,
            N,
            K
        )

        # Preserve the original NumPy initialization.
        start_points = np.random.choice(
            N,
            M,
            replace=False
        )

        start_indices = torch.as_tensor(
            start_points,
            dtype=torch.long,
            device=X.device
        )

        selected = torch.empty(
            K,
            dtype=torch.long,
            device=X.device
        )

        selected[:M] = start_indices

        if M == K:
            return selected

        # Exact Euclidean distance initialization.
        centers = X.index_select(
            0, start_indices
        )

        min_distances = self._compute_min_distances(
            X, centers
        )

        # Prevent duplicate indices.
        min_distances.index_fill_(
            0,
            start_indices,
            float("-inf")
        )

        # Greedy selection.
        for t in tqdm(
            range(M, K),
            desc="GPU K-Center"
        ):

            idx = torch.argmax(
                min_distances
            ).reshape(1)

            selected[t:t+1] = idx

            new_center = X.index_select(
                0, idx
            )

            new_dists = self._compute_min_distances(
                X, new_center
            )

            torch.minimum(
                min_distances,
                new_dists,
                out=min_distances
            )

            min_distances.index_fill_(
                0,
                idx,
                float("-inf")
            )

        return selected
