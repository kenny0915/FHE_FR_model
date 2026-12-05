import numpy as np
import pytest
import torch

from youwei_works.calibrate_dyadic_metric import (
    cached_sources, strict_point, verification_pairs, whitening_transform, within_class_covariance,
)


def test_covariance_matches_pooled_group_residuals_and_ignores_singletons():
    x = torch.tensor([[1., 2.], [3., 6.], [7., 1.], [5., 3.], [100., -100.]])
    labels = torch.tensor([0, 0, 1, 1, 2])
    centered = torch.cat((x[:2]-x[:2].mean(0), x[2:4]-x[2:4].mean(0))).double()
    torch.testing.assert_close(within_class_covariance(x, labels), centered.T@centered/2)
    with pytest.raises(ValueError, match='repeated identities'):
        within_class_covariance(x, torch.arange(5))


def test_shrinkage_metric_identity_and_whitening_with_bounded_gain():
    covariance = torch.diag(torch.tensor([1., 4.], dtype=torch.float64))
    torch.testing.assert_close(whitening_transform(covariance, 0), torch.eye(2, dtype=torch.float64))
    matrix = whitening_transform(covariance, .8)
    assert matrix[0, 0] > matrix[1, 1] > 0
    torch.testing.assert_close(matrix.square().sum(), torch.tensor(2., dtype=torch.float64))
    assert torch.linalg.matrix_norm(matrix, 2) <= 5**.5
    with pytest.raises(ValueError):
        whitening_transform(covariance, 1.)


def test_pairs_are_reproducible_and_label_correct():
    labels = np.array([4, 4, 2, 2, 2, 9])
    positive, negative = verification_pairs(labels, 1000, 87)
    assert len(positive) == 4 and len(negative) == 1000
    assert (labels[positive[:, 0]] == labels[positive[:, 1]]).all()
    assert (positive[:, 0] < positive[:, 1]).all()
    assert (labels[negative[:, 0]] != labels[negative[:, 1]]).all()
    np.testing.assert_array_equal(negative, verification_pairs(labels, 1000, 87)[1])


def test_strict_far_with_negative_ties_and_finite_validation():
    point = strict_point(torch.tensor([.9, .7, .6]), torch.tensor([.8, .7, .7, .2]), .25)
    assert point['actual_far'] == .25
    assert point['tar_percent'] == pytest.approx(100/3)
    assert strict_point(torch.tensor([.9]), torch.tensor([.8, .8]), 0)['actual_far'] == 0
    with pytest.raises(ValueError, match='finite'):
        strict_point(torch.tensor([float('nan')]), torch.tensor([.1]))


def test_cache_reconstructs_source_fusion_and_rejects_duplicate_sources(tmp_path):
    torch.save({'source': torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 2.]]),
                'source_indices': [3, 7]}, tmp_path/'fit_rank_0.pt')
    fused, indices = cached_sources(tmp_path, 'fit')
    torch.testing.assert_close(fused, torch.full((2, 2), 2**-.5, dtype=torch.float64))
    np.testing.assert_array_equal(indices, [3, 7])
    torch.save({'source': torch.ones(2, 2), 'source_indices': [3]}, tmp_path/'fit_rank_1.pt')
    with pytest.raises(ValueError, match='unique source'):
        cached_sources(tmp_path, 'fit')
