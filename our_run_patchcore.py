import contextlib
import logging
import os
import sys
import time
import click
import numpy as np
import torch

import patchcore.backbones
import patchcore.common
import patchcore.metrics
import patchcore.patchcore
import patchcore.sampler
import patchcore.utils

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

LOGGER = logging.getLogger(__name__)


# ==========================================================
# Memory-bank quality metrics: coverage, fidelity, stability
# ==========================================================

def _to_numpy_features(features):
    features = np.asarray(features)

    if features.ndim > 2:
        features = features.reshape(-1, features.shape[-1])

    return features.astype(np.float32)


def _collect_patch_features_for_metrics(PatchCore, dataloader):
    """
    Extract patch embeddings from a dataloader using the same PatchCore embedding.
    """
    PatchCore.forward_modules.eval()

    if hasattr(PatchCore, "lambda_gate") and PatchCore.lambda_gate is not None:
        PatchCore.lambda_gate.eval()

    all_features = []

    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, dict):
                images = batch["image"]
            elif isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch

            images = images.to(torch.float).to(PatchCore.device)
            features = PatchCore._embed(images)
            features = _to_numpy_features(features)

            all_features.append(features)

    return np.concatenate(all_features, axis=0).astype(np.float32)


def _subsample_features(features, max_points=20000, seed=0):
    """
    Subsample features for metric computation to keep the cost manageable.
    Returns selected features and their original indices.
    """
    features = np.asarray(features).astype(np.float32)
    n = len(features)

    if n <= max_points:
        return features, np.arange(n)

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_points, replace=False)

    return features[idx], idx


def _nearest_distances(
        query_features,
        memory_features,
        device,
        chunk_size=1024,
        exclude_memory_indices=None,
):
    """
    Compute nearest-neighbor distance from query_features to memory_features.

    If exclude_memory_indices is given, it must have length len(query_features).
    For row i, distance to memory_features[exclude_memory_indices[i]] is ignored.
    This is useful for leave-one-out full-memory scoring on training features.
    """
    query_features = np.asarray(query_features).astype(np.float32)
    memory_features = np.asarray(memory_features).astype(np.float32)

    memory_t = torch.from_numpy(memory_features).to(device)
    nearest = []

    start_row = 0

    for start in range(0, len(query_features), chunk_size):
        end = min(start + chunk_size, len(query_features))

        q = torch.from_numpy(query_features[start:end]).to(device)
        dist = torch.cdist(q, memory_t)

        if exclude_memory_indices is not None:
            local_exclude = exclude_memory_indices[start:end]

            for row_id, memory_id in enumerate(local_exclude):
                if 0 <= memory_id < len(memory_features):
                    dist[row_id, memory_id] = float("inf")

        nn = torch.min(dist, dim=1).values
        nearest.append(nn.detach().cpu().numpy())

        start_row += end - start

    return np.concatenate(nearest, axis=0)


def _rankdata_simple(x):
    """
    Simple rank transform for Spearman correlation.
    This is enough for continuous PatchCore distances.
    """
    x = np.asarray(x)
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _spearman_corr(x, y):
    """
    Spearman rank correlation without scipy dependency.
    """
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)

    if len(x) < 2:
        return np.nan

    rx = _rankdata_simple(x)
    ry = _rankdata_simple(y)

    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan

    return float(np.corrcoef(rx, ry)[0, 1])


def compute_memory_bank_quality_metrics(
        PatchCore,
        train_loader,
        reference_loader=None,
        device=None,
        seed=0,
        max_train_points=20000,
        max_reference_points=10000,
        stability_repeats=3,
        stability_noise_std=0.01,
        chunk_size=1024,
):
    """
    Computes three memory-bank construction quality metrics.

    1. coverage:
       Measures how well the selected coreset covers the observed normal training embeddings.
       Higher is better.

    2. fidelity:
       Measures how well coreset-based PatchCore distances preserve full-memory
       PatchCore distances. Higher is better.

    3. stability:
       Measures how stable coreset-based distances are under small perturbations
       of the training embeddings. Higher is better.

    Important:
       These metrics analyze the memory-bank construction.
       They do not use anomaly labels.
    """
    if device is None:
        device = PatchCore.device

    # ------------------------------------------------------
    # 1. Extract full normal training patch embeddings.
    # ------------------------------------------------------
    full_train_features = _collect_patch_features_for_metrics(
        PatchCore,
        train_loader,
    )

    # Limit points for metric computation.
    train_metric_features, train_metric_indices = _subsample_features(
        full_train_features,
        max_points=max_train_points,
        seed=seed,
    )

    # ------------------------------------------------------
    # 2. Reconstruct the selected coreset using the same sampler.
    # ------------------------------------------------------
    patchcore.utils.fix_seeds(seed, device)

    coreset_features = PatchCore.featuresampler.run(
        full_train_features.copy()
    )
    coreset_features = _to_numpy_features(coreset_features)

    # ------------------------------------------------------
    # 3. Coverage metric.
    # ------------------------------------------------------
    train_to_coreset_dist = _nearest_distances(
        train_metric_features,
        coreset_features,
        device=device,
        chunk_size=chunk_size,
    )

    # Scale makes coverage comparable across datasets.
    # Use leave-one-out distance on normal train features.
    train_self_dist = _nearest_distances(
        train_metric_features,
        full_train_features,
        device=device,
        chunk_size=chunk_size,
        exclude_memory_indices=train_metric_indices,
    )

    scale = np.median(train_self_dist) + 1e-8

    coverage_mean_distance = float(np.mean(train_to_coreset_dist))
    coverage_radius_95 = float(np.percentile(train_to_coreset_dist, 95))
    coverage_radius_max = float(np.max(train_to_coreset_dist))

    coverage = float(np.exp(-coverage_mean_distance / scale))

    # ------------------------------------------------------
    # 4. Reference features for fidelity and stability.
    # ------------------------------------------------------
    if reference_loader is not None:
        reference_features = _collect_patch_features_for_metrics(
            PatchCore,
            reference_loader,
        )
        reference_features, reference_indices = _subsample_features(
            reference_features,
            max_points=max_reference_points,
            seed=seed + 17,
        )

        full_scores = _nearest_distances(
            reference_features,
            full_train_features,
            device=device,
            chunk_size=chunk_size,
        )

    else:
        # No validation loader available.
        # Use training features with leave-one-out full-memory score.
        reference_features = train_metric_features
        reference_indices = train_metric_indices

        full_scores = _nearest_distances(
            reference_features,
            full_train_features,
            device=device,
            chunk_size=chunk_size,
            exclude_memory_indices=reference_indices,
        )

    coreset_scores = _nearest_distances(
        reference_features,
        coreset_features,
        device=device,
        chunk_size=chunk_size,
    )

    # ------------------------------------------------------
    # 5. Fidelity metric.
    # ------------------------------------------------------
    fidelity = _spearman_corr(full_scores, coreset_scores)
    fidelity_mae = float(np.mean(np.abs(full_scores - coreset_scores)))

    # ------------------------------------------------------
    # 6. Stability metric.
    # ------------------------------------------------------
    stability_score_vectors = []

    rng = np.random.default_rng(seed)
    feature_std = np.std(full_train_features, axis=0, keepdims=True) + 1e-8

    for repeat_id in range(stability_repeats):
        patchcore.utils.fix_seeds(seed + 1000 + repeat_id, device)

        noise = rng.normal(
            loc=0.0,
            scale=stability_noise_std,
            size=full_train_features.shape,
        ).astype(np.float32)

        perturbed_train = full_train_features + noise * feature_std

        coreset_r = PatchCore.featuresampler.run(
            perturbed_train.copy()
        )
        coreset_r = _to_numpy_features(coreset_r)

        scores_r = _nearest_distances(
            reference_features,
            coreset_r,
            device=device,
            chunk_size=chunk_size,
        )

        stability_score_vectors.append(scores_r)

    pairwise_corrs = []

    for i in range(len(stability_score_vectors)):
        for j in range(i + 1, len(stability_score_vectors)):
            corr = _spearman_corr(
                stability_score_vectors[i],
                stability_score_vectors[j],
            )
            if not np.isnan(corr):
                pairwise_corrs.append(corr)

    if len(pairwise_corrs) == 0:
        stability = np.nan
    else:
        stability = float(np.mean(pairwise_corrs))

    metrics = {
        "coverage": coverage,
        "fidelity": fidelity,
        "stability": stability,

        # Optional diagnostic values.
        "coverage_mean_distance": coverage_mean_distance,
        "coverage_radius_95": coverage_radius_95,
        "coverage_radius_max": coverage_radius_max,
        "fidelity_mae": fidelity_mae,
    }

    return metrics


_DATASETS = {"mvtec": ["patchcore.datasets.mvtec", "MVTecDataset"]}
#_DATASETS = {"visa": ["patchcore.datasets.visa", "VisADataset"]}


# _DATASETS = {"Sh": ["patchcore.datasets.mvtec2", "Ped1Dataset"]}


@click.group(chain=True)
@click.argument("results_path", type=str)
@click.option("--gpu", type=int, default=[0], multiple=True, show_default=True)
@click.option("--seed", type=int, default=0, show_default=True)
@click.option("--log_group", type=str, default="group")
@click.option("--log_project", type=str, default="project")
@click.option("--save_segmentation_images", is_flag=True)
@click.option("--save_patchcore_model", is_flag=True)
def main(**kwargs):
    pass


@main.result_callback()
def run(
        methods,
        results_path,
        gpu,
        seed,
        log_group,
        log_project,
        save_segmentation_images,
        save_patchcore_model,
):
    methods = {key: item for (key, item) in methods}

    run_save_path = patchcore.utils.create_storage_folder(
        results_path, log_project, log_group, mode="iterate"
    )

    list_of_dataloaders = methods["get_dataloaders"](seed)

    device = patchcore.utils.set_torch_device(gpu)
    # Device context here is specifically set and used later
    # because there was GPU memory-bleeding which I could only fix with
    # context managers.
    device_context = (
        torch.cuda.device("cuda:{}".format(device.index))
        if "cuda" in device.type.lower()
        else contextlib.suppress()
    )

    result_collect = []

    for dataloader_count, dataloaders in enumerate(list_of_dataloaders):
        LOGGER.info(
            "Evaluating dataset [{}] ({}/{})...".format(
                dataloaders["training"].name,
                dataloader_count + 1,
                len(list_of_dataloaders),
            )
        )

        patchcore.utils.fix_seeds(seed, device)

        dataset_name = dataloaders["training"].name

        with device_context:
            torch.cuda.empty_cache()
            imagesize = dataloaders["training"].dataset.imagesize
            sampler = methods["get_sampler"](
                device,
            )
            PatchCore_list = methods["get_patchcore"](imagesize, sampler, device)
            if len(PatchCore_list) > 1:
                LOGGER.info(
                    "Utilizing PatchCore Ensemble (N={}).".format(len(PatchCore_list))
                )
            # ---------------- Train timing ----------------
            torch.cuda.synchronize()
            start_train = time.time()
            gallery_time = 0
            faiss_time=0
            coreset_time=0

            for i, PatchCore in enumerate(PatchCore_list):
                torch.cuda.empty_cache()
                if PatchCore.backbone.seed is not None:
                    patchcore.utils.fix_seeds(PatchCore.backbone.seed, device)
                LOGGER.info(
                    "Training models ({}/{})".format(i + 1, len(PatchCore_list))
                )
                torch.cuda.empty_cache()
                coreset_time, faiss_time, gallery_time = PatchCore.fit(
                    dataloaders["training"]
                )

            torch.cuda.synchronize()
            end_train = time.time()
            train_time = end_train - start_train
            LOGGER.info(f"Training time: {train_time:.2f} seconds")
            train_dataset = dataloaders["training"].dataset  

            train_logs = []
            for PatchCore in PatchCore_list:
                if hasattr(PatchCore, 'td_log'):  
                    train_logs.append(PatchCore.td_log)

            # ---------------- Test timing ----------------
            torch.cuda.empty_cache()
            start_test = time.time()

            aggregator = {"scores": [], "segmentations": []}
            for i, PatchCore in enumerate(PatchCore_list):
                torch.cuda.empty_cache()

                LOGGER.info(
                    "Embedding test data with models ({}/{})".format(
                        i + 1, len(PatchCore_list)
                    )
                )

                scores, segmentations, labels_gt, masks_gt = PatchCore.predict(
                    dataloaders["testing"]
                )

                aggregator["scores"].append(scores)
                aggregator["segmentations"].append(segmentations)

            end_test = time.time()
            test_time = end_test - start_test

            # ----------------------------------------------------------
            # Per-image inference time
            # ----------------------------------------------------------
            num_test_images = len(dataloaders["testing"].dataset)
            inference_time_per_image = test_time / num_test_images

            LOGGER.info(f"Testing time (total): {test_time:.2f} seconds")
            LOGGER.info(
                f"Average inference time per image ({dataset_name}): "
                f"{inference_time_per_image:.6f} seconds"
            )

            # ----------------------------------------------------------
            # Per-class inference time
            # ----------------------------------------------------------
            from collections import Counter
            import os
            import matplotlib.pyplot as plt

            test_classes = [
                x[1] for x in dataloaders["testing"].dataset.data_to_iterate
            ]

            class_counts = Counter(test_classes)

            inference_time_per_class = {
                cls: test_time * count / num_test_images
                for cls, count in class_counts.items()
            }

            # ----------------------------------------------------------
            # Aggregate image scores
            # ----------------------------------------------------------
            scores = np.array(aggregator["scores"])

            min_scores = scores.min(axis=-1).reshape(-1, 1)
            max_scores = scores.max(axis=-1).reshape(-1, 1)

            scores = (scores - min_scores) / (max_scores - min_scores + 1e-8)
            scores = np.mean(scores, axis=0)

            # ----------------------------------------------------------
            # Aggregate segmentation maps
            # ----------------------------------------------------------
            segmentations = np.array(aggregator["segmentations"])

            min_scores = (
                segmentations.reshape(len(segmentations), -1)
                .min(axis=-1)
                .reshape(-1, 1, 1, 1)
            )

            max_scores = (
                segmentations.reshape(len(segmentations), -1)
                .max(axis=-1)
                .reshape(-1, 1, 1, 1)
            )

            segmentations = (
                                    segmentations - min_scores
                            ) / (max_scores - min_scores + 1e-8)

            segmentations = np.mean(segmentations, axis=0)

            # ----------------------------------------------------------
            # Ground truth labels
            # ----------------------------------------------------------
            anomaly_labels = [
                x[1] != "good"
                for x in dataloaders["testing"].dataset.data_to_iterate
            ]

            # ----------------------------------------------------------
            # Metrics
            # ----------------------------------------------------------
            LOGGER.info("Computing evaluation metrics.")

            # Image-level AUROC
            auroc = patchcore.metrics.compute_imagewise_retrieval_metrics(
                scores,
                anomaly_labels
            )["auroc"]

            # Pixel-level AUROC
            pixel_scores = patchcore.metrics.compute_pixelwise_retrieval_metrics(
                segmentations,
                masks_gt
            )

            full_pixel_auroc = pixel_scores["auroc"]

            # Anomaly-only Pixel AUROC
            sel_idxs = []

            for i in range(len(masks_gt)):
                if np.sum(masks_gt[i]) > 0:
                    sel_idxs.append(i)

            pixel_scores = patchcore.metrics.compute_pixelwise_retrieval_metrics(
                [segmentations[i] for i in sel_idxs],
                [masks_gt[i] for i in sel_idxs],
            )

            anomaly_pixel_auroc = pixel_scores["auroc"]

            # ----------------------------------------------------------
            # NEW: PRO metric
            # ----------------------------------------------------------
            # ----------------------------------------------------------
            # PRO metric (AUPRO)
            # ----------------------------------------------------------
            LOGGER.info("Computing PRO metric.")

            # Convert to numpy
            masks_np = np.array(masks_gt)
            segmentations_np = np.array(segmentations)

            # Ensure binary masks (critical!)
            masks_np = (masks_np > 0).astype(int)
            masks_np = np.squeeze(masks_np, axis=1)

            # Ensure shapes match
            assert segmentations_np.shape == masks_np.shape, \
                f"Shape mismatch: {segmentations_np.shape} vs {masks_np.shape}"

            # Category name (MVTec class like 'bottle')
            category = dataset_name
            print("*************" + category)

            pro_score = patchcore.metrics.compute_pro(
                category=category,
                masks=masks_np,
                amaps=segmentations_np,
                num_th=200
            )

            LOGGER.info(f"AUPRO (FPR ≤ 0.3) [{category}]: {pro_score:.4f}")

            # ----------------------------------------------------------
            # NEW: Memory-bank quality metrics
            # Coverage, Fidelity, Stability
            # ----------------------------------------------------------
            LOGGER.info("Computing memory-bank quality metrics.")

            memory_quality_metrics_list = []

            for i, PatchCore in enumerate(PatchCore_list):
                LOGGER.info(
                    "Computing memory-bank quality metrics for model ({}/{})".format(
                        i + 1,
                        len(PatchCore_list),
                    )
                )

                # Prefer validation loader if available.
                # If validation is None, the function uses training leave-one-out.
                reference_loader = dataloaders["validation"]

                memory_metrics_i = compute_memory_bank_quality_metrics(
                    PatchCore=PatchCore,
                    train_loader=dataloaders["training"],
                    reference_loader=reference_loader,
                    device=device,
                    seed=seed,
                    max_train_points=20000,
                    max_reference_points=10000,
                    stability_repeats=3,
                    stability_noise_std=0.01,
                    chunk_size=1024,
                )

                memory_quality_metrics_list.append(memory_metrics_i)

            # Average over ensemble members if ensemble is used.
            memory_quality_metrics = {}

            for key in memory_quality_metrics_list[0].keys():
                values = [
                    m[key]
                    for m in memory_quality_metrics_list
                    if key in m and not np.isnan(m[key])
                ]

                if len(values) == 0:
                    memory_quality_metrics[key] = np.nan
                else:
                    memory_quality_metrics[key] = float(np.mean(values))

            LOGGER.info(
                "Memory-bank quality metrics "
                f"[{dataset_name}]: "
                f"coverage={memory_quality_metrics['coverage']:.4f}, "
                f"fidelity={memory_quality_metrics['fidelity']:.4f}, "
                f"stability={memory_quality_metrics['stability']:.4f}"
            )

            # ----------------------------------------------------------
            # Save Results
            # ----------------------------------------------------------
            result_collect.append(
                {
                    "dataset_name": dataset_name,
                    "instance_auroc": auroc,
                    "full_pixel_auroc": full_pixel_auroc,
                    "anomaly_pixel_auroc": anomaly_pixel_auroc,
                    "pro": pro_score,
                    "train_time_sec": train_time,
                    "coreset_time_sec": coreset_time,
                    "faiss_time_sec": faiss_time,
                    "gallery_time_sec": gallery_time,
                    "test_time_sec": test_time,
                    "inference_time_per_image_sec": inference_time_per_image,
                }
            )

            for key, item in result_collect[-1].items():
                if key == "dataset_name":
                    continue

                if isinstance(item, (int, float, np.floating)):
                    LOGGER.info("{0}: {1:.4f}".format(key, item))
                else:
                    LOGGER.info("{0}: {1}".format(key, item))

            # (Optional) Store PatchCore model for later re-use.
            # SAVE all patchcores only if mean_threshold is passed?
            if save_patchcore_model:
                patchcore_save_path = os.path.join(
                    run_save_path, "models", dataset_name
                )
                os.makedirs(patchcore_save_path, exist_ok=True)
                for i, PatchCore in enumerate(PatchCore_list):
                    prepend = (
                        "Ensemble-{}-{}_".format(i + 1, len(PatchCore_list))
                        if len(PatchCore_list) > 1
                        else ""
                    )
                    PatchCore.save_to_path(patchcore_save_path, prepend)

        LOGGER.info("\n\n-----\n")

    # Store all results and mean scores to a csv-file.
    result_metric_names = list(result_collect[-1].keys())[1:]
    result_dataset_names = [results["dataset_name"] for results in result_collect]
    result_scores = [list(results.values())[1:] for results in result_collect]
    patchcore.utils.compute_and_store_final_results(
        run_save_path,
        result_scores,
        column_names=result_metric_names,
        row_names=result_dataset_names,
    )


@main.command("patch_core")
# Pretraining-specific parameters.
@click.option("--backbone_names", "-b", type=str, multiple=True, default=[])
@click.option("--layers_to_extract_from", "-le", type=str, multiple=True, default=[])
# Parameters for Glue-code (to merge different parts of the pipeline.
@click.option("--pretrain_embed_dimension", type=int, default=1024)
@click.option("--target_embed_dimension", type=int, default=1024)
@click.option("--preprocessing", type=click.Choice(["mean", "conv"]), default="mean")
@click.option("--aggregation", type=click.Choice(["mean", "mlp"]), default="mean")
# Nearest-Neighbour Anomaly Scorer parameters.
@click.option("--anomaly_scorer_num_nn", type=int, default=5)
# Patch-parameters.
@click.option("--patchsize", type=int, default=3)
@click.option("--patchscore", type=str, default="max")
@click.option("--patchoverlap", type=float, default=0.0)
@click.option("--patchsize_aggregate", "-pa", type=int, multiple=True, default=[])
# NN on GPU.
@click.option("--faiss_on_gpu", is_flag=True)
@click.option("--faiss_num_workers", type=int, default=0)
def patch_core(
        backbone_names,
        layers_to_extract_from,
        pretrain_embed_dimension,
        target_embed_dimension,
        preprocessing,
        aggregation,
        patchsize,
        patchscore,
        patchoverlap,
        anomaly_scorer_num_nn,
        patchsize_aggregate,
        faiss_on_gpu,
        faiss_num_workers,
):
    backbone_names = list(backbone_names)
    if len(backbone_names) > 1:
        layers_to_extract_from_coll = [[] for _ in range(len(backbone_names))]
        for layer in layers_to_extract_from:
            idx = int(layer.split(".")[0])
            layer = ".".join(layer.split(".")[1:])
            layers_to_extract_from_coll[idx].append(layer)
    else:
        layers_to_extract_from_coll = [layers_to_extract_from]

    def get_patchcore(input_shape, sampler, device):
        loaded_patchcores = []
        for backbone_name, layers_to_extract_from in zip(
                backbone_names, layers_to_extract_from_coll
        ):
            backbone_seed = None
            if ".seed-" in backbone_name:
                backbone_name, backbone_seed = backbone_name.split(".seed-")[0], int(
                    backbone_name.split("-")[-1]
                )

            backbone = patchcore.backbones.load(backbone_name)
            backbone.name, backbone.seed = backbone_name, backbone_seed
            nn_method = patchcore.common.FaissNN(faiss_on_gpu, faiss_num_workers)

            backbone.name, backbone.seed = backbone_name, backbone_seed

            patchcore_instance = patchcore.patchcore.PatchCore(device)
            patchcore_instance.load(
                backbone=backbone,
                layers_to_extract_from=layers_to_extract_from,
                device=device,
                input_shape=input_shape,
                pretrain_embed_dimension=pretrain_embed_dimension,
                target_embed_dimension=target_embed_dimension,
                patchsize=patchsize,
                featuresampler=sampler,
                anomaly_scorer_num_nn=anomaly_scorer_num_nn,
                nn_method=nn_method,
            )
            loaded_patchcores.append(patchcore_instance)
        return loaded_patchcores

    return ("get_patchcore", get_patchcore)


@main.command("sampler")
@click.argument("name", type=str)
@click.option("--percentage", "-p", type=float, default=0.1, show_default=True)
def sampler(name, percentage):
    def get_sampler(device):

        if name == "identity":
            return patchcore.sampler.IdentitySampler()

        elif name == "greedy_coreset":
            return patchcore.sampler.GreedyCoresetSampler(percentage, device)


        elif name == "kmeans_gpu":
            return patchcore.sampler.KMeansPlusSamplerGPU(
                    percentage=percentage,
                    device=device,
                    random_state=0,
                    batch_size=1024,
                    sample_size=50000,
                    max_iter=100,
                    center_batch_size=256,
                    feature_batch_size=8192,
                    max_no_improvement=10
                )

        elif name == "app_mrc_gpu":
            return patchcore.sampler.MRCShannonEntropySampler(
                    percentage=percentage,
                    n_runs=5,
                    proj_dim=128,
                    entropy_bins=32,
                    random_state=0,
                    device=device
                    )

        elif name == "kdpp":
            return patchcore.sampler.GreedyKDppSamplerGPU(percentage=percentage,  # نوع کرنل: rbf یا cosine
                                                          sigma=3.0,  # عرض کرنل RBF
                                                          device=device)

        elif name == "pam_coreset":
            return patchcore.sampler.FasterPAMSampler(percentage=0.1)

        elif name == "my_mrmc":
            return patchcore.sampler.HybridSquaredLossMRMC(percentage=percentage, device=device)

        elif name == "app_pam_coreset":
            return patchcore.sampler.ApproxPAMSampler(n_medoids=5000, max_iter=20, sample_size=5000, device=device)

        elif name == "kcenter_gpu":
            return patchcore.sampler.ApproximateKCenterGreedySamplerGPU(
                percentage=percentage,
                device=device,
                number_of_starting_points=10,
                batch_size=None)

        elif name == "approx_greedy_coreset":
            return patchcore.sampler.ApproximateGreedyCoresetSampler(percentage, device)

        elif name == "kmedoid":
            return patchcore.sampler.KMedoidsSampler(percentage, device)

        elif name == "clara":
            return patchcore.sampler.CLARASampler(percentage, n_clusters=10, n_iter=20, device=device)

        elif name == "dpp":
            return patchcore.sampler.DPPSampler(percentage, device)

        elif name == "random":
            return patchcore.sampler.RandomSampler(percentage)

        elif name == "dpp_app":
            return patchcore.sampler.ApproximateDPPSampler(percentage=percentage, device="cuda", subset_size=20000)

        elif name == "facility":
            return patchcore.sampler.ApproximateFacilitySampler(percentage=percentage, device="cuda", subset_size=20000,
                                                                metric="cosine")

        elif name == "leverage":
            return patchcore.sampler.LeverageScoreSampler(percentage=percentage, device="cuda", rank=64)

    return ("get_sampler", get_sampler)


@main.command("dataset")
@click.argument("name", type=str)
@click.argument("data_path", type=click.Path(exists=True, file_okay=False))
@click.option("--subdatasets", "-d", multiple=True, type=str, required=True)
@click.option("--train_val_split", type=float, default=1, show_default=True)
@click.option("--batch_size", default=2, type=int, show_default=True)
@click.option("--num_workers", default=0, type=int, show_default=True)
@click.option("--resize", default=256, type=int, show_default=True)
@click.option("--imagesize", default=224, type=int, show_default=True)
@click.option("--augment", is_flag=True)
def dataset(
        name,
        data_path,
        subdatasets,
        train_val_split,
        batch_size,
        resize,
        imagesize,
        num_workers,
        augment,
):
    dataset_info = _DATASETS[name]
    dataset_library = __import__(dataset_info[0], fromlist=[dataset_info[1]])

    def get_dataloaders(seed):
        dataloaders = []
        for subdataset in subdatasets:
            train_dataset = dataset_library.__dict__[dataset_info[1]](
                data_path,
                classname=subdataset,
                resize=resize,
                train_val_split=train_val_split,
                imagesize=imagesize,
                split=dataset_library.DatasetSplit.TRAIN,
                seed=seed,
                augment=augment,
            )

            test_dataset = dataset_library.__dict__[dataset_info[1]](
                data_path,
                classname=subdataset,
                resize=resize,
                imagesize=imagesize,
                split=dataset_library.DatasetSplit.TEST,
                seed=seed,
            )

            train_dataloader = torch.utils.data.DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )

            test_dataloader = torch.utils.data.DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True,
            )

            train_dataloader.name = name
            if subdataset is not None:
                train_dataloader.name += "_" + subdataset

            if train_val_split < 1:
                val_dataset = dataset_library.__dict__[dataset_info[1]](
                    data_path,
                    classname=subdataset,
                    resize=resize,
                    train_val_split=train_val_split,
                    imagesize=imagesize,
                    split=dataset_library.DatasetSplit.VAL,
                    seed=seed,
                )

                val_dataloader = torch.utils.data.DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=True,
                )
            else:
                val_dataloader = None
            dataloader_dict = {
                "training": train_dataloader,
                "validation": val_dataloader,
                "testing": test_dataloader,
            }

            dataloaders.append(dataloader_dict)
        return dataloaders

    return ("get_dataloaders", get_dataloaders)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    LOGGER.info("Command line arguments: {}".format(" ".join(sys.argv)))
    main()
