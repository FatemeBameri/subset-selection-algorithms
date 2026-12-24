import math
import numpy as np
import torch
from tqdm import tqdm


# Add this class below BaseSampler in PatchCore's sampler.py.
class KMeansPlusSamplerGPU(BaseSampler):
    def __init__(self, percentage: float, device='cuda:0',
                 random_state: int = 0, batch_size: int = 1024,
                 sample_size: int = 50000, max_iter: int = 100,
                 center_batch_size: int = 256,
                 feature_batch_size: int = 8192,
                 max_no_improvement: int = 10):
        super().__init__(percentage)
        self.device = torch.device(device)
        self.random_state = random_state
        self.batch_size = batch_size
        self.sample_size = sample_size
        self.max_iter = max_iter
        self.center_batch_size = center_batch_size
        self.feature_batch_size = feature_batch_size
        self.max_no_improvement = max_no_improvement
        if min(batch_size, sample_size, max_iter,
               center_batch_size, feature_batch_size) < 1:
            raise ValueError('Batch sizes, sample_size and max_iter must be positive.')
        if max_no_improvement is not None and max_no_improvement < 1:
            raise ValueError('max_no_improvement must be positive or None.')

    def _nearest(self, queries, references):
        # Exact nearest-neighbor search, blocked along both axes.
        all_indices, all_distances = [], []
        for q in queries.split(self.center_batch_size):
            best = torch.full((len(q),), float('inf'), device=q.device)
            indices = torch.zeros(len(q), dtype=torch.long, device=q.device)
            for j in range(0, len(references), self.feature_batch_size):
                r = references[j:j + self.feature_batch_size]
                values, local = torch.cdist(q, r).min(dim=1)
                better = values < best
                indices = torch.where(better, local + j, indices)
                best = torch.minimum(best, values)
            all_indices.append(indices)
            all_distances.append(best)
        return torch.cat(all_indices), torch.cat(all_distances)

    def _kmeans_plus_plus(self, X, k, rng):
        # Greedy D^2 seeding with local trials, on the sampled feature bank.
        n, d = X.shape
        centers = X.new_empty((k, d))
        chosen = torch.zeros(n, dtype=torch.bool, device=X.device)
        first = torch.randint(n, (1,), device=X.device, generator=rng)
        centers[:1] = X.index_select(0, first)
        chosen[first] = True
        closest = torch.cdist(X, centers[:1],
            compute_mode='donot_use_mm_for_euclid_dist').square().flatten()
        closest.masked_fill_(chosen, 0)
        trials = 2 + int(math.log(k))
        for i in tqdm(range(1, k), desc='GPU K-means++'):
            cdf = closest.cumsum(0)
            u = torch.rand(trials, device=X.device, generator=rng) * cdf[-1]
            candidates = torch.searchsorted(cdf, u, right=True).clamp_max(n - 1)
            # Handle identical points / zero remaining potential.
            fallback = (~chosen).to(torch.int32).argmax().expand_as(candidates)
            candidates = torch.where((cdf[-1] > 0) & (~chosen[candidates]),
                                     candidates, fallback)
            distances = torch.cdist(X.index_select(0, candidates), X,
                compute_mode='donot_use_mm_for_euclid_dist').square()
            updated = torch.minimum(distances, closest.unsqueeze(0))
            best = updated.sum(dim=1).argmin().reshape(1)
            idx = candidates.index_select(0, best)
            centers[i:i+1] = X.index_select(0, idx)
            chosen[idx] = True
            closest = updated.index_select(0, best).flatten()
            closest.masked_fill_(chosen, 0)
        return centers

    def _fit_minibatch(self, X, centers, rng):
        n, d = X.shape
        k = len(centers)
        b = min(self.batch_size, n)
        steps = max(1, self.max_iter * n // b)
        counts = X.new_zeros(k)
        sums = X.new_zeros((k, d))
        alpha = min(1.0, 2.0 * b / (n + 1))
        ema, best_ema, stale = None, float('inf'), 0
        for step in tqdm(range(steps), desc='GPU MiniBatch K-means'):
            ids = torch.randint(n, (b,), device=X.device, generator=rng)
            batch = X.index_select(0, ids)
            labels, distances = self._nearest(batch, centers)
            counts.index_add_(0, labels, torch.ones_like(distances))
            sums.index_add_(0, labels, batch)
            centers = torch.where(counts[:, None] > 0,
                                  sums / counts.clamp_min(1)[:, None], centers)
            if self.max_no_improvement is not None and step > 0:
                loss = distances.square().mean().item()
                ema = loss if ema is None else (1-alpha)*ema + alpha*loss
                if ema < best_ema:
                    best_ema, stale = ema, 0
                else:
                    stale += 1
                    if stale >= self.max_no_improvement:
                        break
        self.n_steps_ = step + 1
        return centers

    @torch.no_grad()
    def run(self, features):
        self._store_type(features)
        X = torch.as_tensor(features, device=self.device).detach().float().contiguous()
        if X.ndim != 2 or min(X.shape) == 0:
            raise ValueError('Expected a non-empty [N, D] feature bank.')
        if not torch.isfinite(X).all().item():
            raise ValueError('Features contain NaN or Inf.')
        n = len(X)
        k = max(1, int(n * self.percentage))
        m = min(n, self.sample_size)
        if k > m:
            raise ValueError(f'Requested {k} clusters but sample_size allows only {m}.')
        rng = torch.Generator(device=X.device).manual_seed(self.random_state)
        if m < n:
            ids = torch.randperm(n, device=X.device, generator=rng)[:m]
            sample = X.index_select(0, ids)
        else:
            sample = X
        centers = self._kmeans_plus_plus(sample, k, rng)
        centers = self._fit_minibatch(sample, centers, rng)
        indices, distances = self._nearest(centers, X)
        self.selected_indices_ = indices.cpu().numpy()
        self.n_unique_ = np.unique(self.selected_indices_).size
        self.cluster_centers_ = centers.cpu().numpy()
        print(f'Requested: {k} | Selected: {len(indices)} | Unique: {self.n_unique_}')
        # Preserve original vectors, including their input dtype and device.
        if self.features_is_numpy:
            return features[self.selected_indices_]
        return features.index_select(0, indices.to(features.device))
