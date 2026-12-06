"""Tests for per-feature weights (``feature_weights``, the SOM Toolbox "mask") in the SOM."""

import pickle
from typing import Any

import pytest
import torch

from torchsom.core.som import SOM
from torchsom.utils.distances import DISTANCE_FUNCTIONS
from torchsom.utils.maps import build_distance_map
from torchsom.utils.search import FAISS_AVAILABLE, TorchBruteForceSearch

pytestmark = [
    pytest.mark.unit,
]


def _data(n: int = 200, seed: int = 0) -> torch.Tensor:
    """Reproducible data [n, 3] independent of the global RNG (SOM() reseeds it)."""
    return torch.randn(n, 3, generator=torch.Generator().manual_seed(seed))


def _som(**kwargs: Any) -> SOM:
    """Small CPU SOM whose prototypes do not depend on the data (no zero distances)."""
    params = {
        "x": 5,
        "y": 4,
        "num_features": 3,
        "device": "cpu",
        "search_backend": "torch",
        "random_seed": 0,
        **kwargs,
    }
    som = SOM(**params)
    generator = torch.Generator().manual_seed(7)
    shape = (som.x, som.y, som.num_features)
    som.load_state_dict({"weights": 3 * torch.randn(shape, generator=generator)})
    return som


def _prescaled_twin(som: SOM, weights: list[float], **kwargs: Any) -> SOM:
    """Unweighted SOM with prototypes multiplied by sqrt(w): equivalent to the weighted euclidean SOM."""
    twin = _som(**kwargs)
    twin.load_state_dict({"weights": som.weights * torch.tensor(weights).sqrt()})
    return twin


def _assert_bmus_are_nearest(
    som: SOM, data: torch.Tensor, weights: list[float]
) -> None:
    """Compare the distance to the chosen prototype with the minimum (robust to ties between prototypes)."""
    w = torch.tensor(weights, dtype=torch.float64)
    prototypes = som.weights.reshape(-1, 3).double()
    distances = (((data.double()[:, None, :] - prototypes[None]) ** 2) * w).sum(-1)
    bmus = som.identify_bmus(data)
    chosen = distances[torch.arange(len(data)), bmus[:, 0] * som.y + bmus[:, 1]]
    torch.testing.assert_close(
        chosen, distances.min(dim=1).values, rtol=1e-4, atol=1e-4
    )


class TestDefaultBehaviour:
    """Without feature_weights the SOM must behave exactly as before."""

    def test_none_uses_the_unweighted_objects(self) -> None:
        """None keeps the plain distance function and search strategy."""
        som = SOM(x=5, y=4, num_features=3, device="cpu", search_backend="torch")
        assert som.feature_weights is None
        assert som.distance_fn is DISTANCE_FUNCTIONS["euclidean"]
        assert isinstance(som._search_strategy, TorchBruteForceSearch)

    def test_unit_weights_match_unweighted_distances(self) -> None:
        """Weights of 1 give the unweighted distances."""
        data = _data()
        plain = _som()
        weighted = _som(feature_weights=[1.0, 1.0, 1.0])
        torch.testing.assert_close(
            weighted._calculate_distances_to_neurons(data),
            plain._calculate_distances_to_neurons(data),
        )


class TestWeightedDistances:
    """Weighted distances, BMU search and metrics."""

    @pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
    def test_matches_reference_formula(self, metric: str) -> None:
        """Distances to neurons follow the documented weighted formulas."""
        w = torch.tensor([0.5, 2.0, 0.0])
        som = _som(distance_function=metric, feature_weights=w)
        data = _data(20)
        diff = (data[:, None, None, :] - som.weights[None]).abs()
        expected = {
            "euclidean": (w * diff**2).sum(-1).sqrt(),
            "manhattan": (w * diff).sum(-1),
            "chebyshev": (w * diff).amax(-1),
        }[metric]
        torch.testing.assert_close(som._calculate_distances_to_neurons(data), expected)

    def test_bmus_are_nearest_with_weights(self) -> None:
        """BMUs are the nearest prototypes under the weighted distance."""
        w = [0.2, 3.0, 1.0]
        _assert_bmus_are_nearest(_som(feature_weights=w), _data(300, seed=5), w)

    @pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
    def test_zero_weight_feature_is_ignored(self, metric: str) -> None:
        """A zero-weight column, even with NaN/inf, does not change the BMUs."""
        som = _som(distance_function=metric, feature_weights=[1.0, 1.0, 0.0])
        data = _data()
        dirty = data.clone()
        dirty[:, 2] = 100 * torch.randn(len(data))
        dirty[::7, 2] = float("nan")
        dirty[::11, 2] = float("inf")
        assert torch.equal(som.identify_bmus(dirty), som.identify_bmus(data))

    @pytest.mark.parametrize(
        ("topology", "pbc", "x"),
        [("rectangular", False, 5), ("hexagonal", False, 6), ("hexagonal", True, 6)],
    )
    def test_quantization_and_topographic_error_match_prescaled_som(
        self, topology: str, pbc: bool, x: int
    ) -> None:
        """QE and TE equal those of an unweighted SOM on data and prototypes scaled by sqrt(w)."""
        w = [2.0, 0.0, 0.5]
        som = _som(x=x, topology=topology, pbc=pbc, feature_weights=w)
        twin = _prescaled_twin(som, w, x=x, topology=topology, pbc=pbc)
        data = _data(300)
        scaled = data * torch.tensor(w).sqrt()
        assert som.quantization_error(data) == pytest.approx(
            twin.quantization_error(scaled)
        )
        assert som.topographic_error(data) == pytest.approx(
            twin.topographic_error(scaled)
        )

    def test_collect_samples_matches_prescaled_som(self) -> None:
        """collect_samples ranks candidates with the weighted distance."""
        w = [1.0, 0.0, 3.0]
        som = _som(feature_weights=w)
        twin = _prescaled_twin(som, w)
        data = _data(300)
        scaled = data * torch.tensor(w).sqrt()
        outputs = torch.arange(len(data), dtype=torch.float32)
        som_map = som.build_map("bmus_data", data=data, return_indices=True)
        twin_map = twin.build_map("bmus_data", data=scaled, return_indices=True)
        for query, scaled_query in zip(data[:10], scaled[:10], strict=True):
            *_, indices = som.collect_samples(
                query,
                data,
                outputs,
                som_map,
                min_buffer_threshold=60,
                return_indices=True,
            )
            *_, twin_indices = twin.collect_samples(
                scaled_query,
                scaled,
                outputs,
                twin_map,
                min_buffer_threshold=60,
                return_indices=True,
            )
            assert torch.equal(indices, twin_indices)

    def test_umatrix_is_weighted(self) -> None:
        """The U-matrix uses the same mask as the BMU search."""
        w = [1.0, 0.0, 4.0]
        som = _som(feature_weights=w)
        torch.testing.assert_close(
            build_distance_map(som), build_distance_map(_prescaled_twin(som, w))
        )

    def test_umatrix_rejects_cosine_with_weights(self) -> None:
        """A weighted U-matrix with the cosine metric is not supported."""
        with pytest.raises(ValueError, match="cosine"):
            build_distance_map(
                _som(feature_weights=[1.0, 1.0, 1.0]), distance_metric="cosine"
            )

    @pytest.mark.parametrize("n_columns", [2, 5])
    def test_wrong_number_of_features_raises(self, n_columns: int) -> None:
        """Inputs with another width raise instead of being silently cut to the weighted columns."""
        som = _som(feature_weights=[1.0, 1.0, 0.0])
        bad = torch.randn(10, n_columns)
        for call in (som.identify_bmus, som.quantization_error, som.topographic_error):
            with pytest.raises(ValueError, match="features"):
                call(bad)


class TestTraining:
    """Weights change the BMU search, not the prototype update."""

    def test_zero_weight_feature_is_still_learned(self) -> None:
        """Prototypes keep learning a zero-weight feature."""
        data = _data()
        data[:, 2] = data[:, 2] * 0.1 + 5.0
        som = _som(feature_weights=[1.0, 1.0, 0.0], epochs=5, batch_size=32)
        gap_before = (som.weights[..., 2] - 5.0).abs().mean().item()
        som.fit(data, verbose=False)
        gap_after = (som.weights[..., 2] - 5.0).abs().mean().item()
        assert gap_after < 0.5 * gap_before


class TestValidation:
    """Invalid weights are rejected and leave the SOM unchanged."""

    @pytest.mark.parametrize(
        "weights",
        [
            [1.0, -1.0, 1.0],
            [1.0, float("nan"), 1.0],
            [1.0, float("inf"), 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0],
            [[1.0, 1.0, 1.0]],
        ],
    )
    def test_invalid_weights_raise(self, weights: list[Any]) -> None:
        """Negative, non-finite, all-zero or wrongly shaped weights raise ValueError."""
        with pytest.raises(ValueError, match="feature_weights"):
            SOM(x=5, y=4, num_features=3, device="cpu", feature_weights=weights)

    def test_cosine_raises(self) -> None:
        """Weighted cosine is not implemented."""
        with pytest.raises(ValueError, match="cosine"):
            SOM(
                x=5,
                y=4,
                num_features=3,
                device="cpu",
                distance_function="cosine",
                feature_weights=[1, 1, 1],
            )
        som = SOM(x=5, y=4, num_features=3, device="cpu", distance_function="cosine")
        with pytest.raises(ValueError, match="cosine"):
            som.set_feature_weights([1.0, 1.0, 1.0])
        assert som.feature_weights is None

    def test_failed_setter_leaves_state_unchanged(self) -> None:
        """A rejected set_feature_weights keeps the previous weights and distance function."""
        som = _som(feature_weights=[1.0, 2.0, 3.0])
        distance_fn = som.distance_fn
        with pytest.raises(ValueError):
            som.set_feature_weights([1.0, -2.0, 3.0])
        assert torch.equal(som.feature_weights, torch.tensor([1.0, 2.0, 3.0]))
        assert som.distance_fn is distance_fn

    def test_attribute_is_read_only(self) -> None:
        """Assigning feature_weights directly is refused."""
        som = _som()
        with pytest.raises(AttributeError):
            som.feature_weights = [1.0, 1.0, 1.0]


class _RecordingSearch(TorchBruteForceSearch):
    """Brute-force search that records the prototypes passed to ``rebuild_index``."""

    def __init__(self) -> None:
        """Initialize with the Euclidean distance and an empty record."""
        super().__init__(DISTANCE_FUNCTIONS["euclidean"])
        self.rebuilt_with: list[torch.Tensor] = []

    def rebuild_index(self, weights: torch.Tensor) -> None:
        """Record a copy of the prototypes the index is rebuilt from."""
        self.rebuilt_with.append(weights.detach().clone())


class TestSetFeatureWeights:
    """Changing the weights after construction."""

    def test_setter_rebuilds_index_on_scaled_prototypes(self) -> None:
        """The search index is rebuilt from the kept, rescaled features (runs without faiss)."""
        som = _som()
        som._base_search_strategy = _RecordingSearch()
        som.set_feature_weights([1.0, 0.0, 4.0])
        expected = som.weights[..., [0, 2]] * torch.tensor([1.0, 2.0])
        torch.testing.assert_close(som._base_search_strategy.rebuilt_with[-1], expected)

    def test_none_restores_unweighted_behaviour(self) -> None:
        """set_feature_weights(None) goes back to the plain distance function."""
        som = _som(feature_weights=[1.0, 0.0, 1.0])
        som.set_feature_weights(None)
        assert som.feature_weights is None
        assert som.distance_fn is DISTANCE_FUNCTIONS["euclidean"]

    def test_pickle_keeps_weights(self) -> None:
        """A pickled SOM keeps its weights and BMUs."""
        som = _som(feature_weights=[1.0, 0.0, 2.0])
        clone = pickle.loads(pickle.dumps(som))  # noqa: S301 - round-trip of a SOM created here
        data = _data(50)
        assert torch.equal(clone.feature_weights, som.feature_weights)
        assert torch.equal(clone.identify_bmus(data), som.identify_bmus(data))


@pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss not installed")
class TestFaissBackend:
    """FAISS searches the rescaled vectors, so it supports weights too."""

    @staticmethod
    def _faiss_som(**kwargs: Any) -> SOM:
        return _som(x=16, y=16, search_backend="faiss", **kwargs)

    def test_bmus_are_nearest_with_weights(self) -> None:
        """FAISS BMUs are the nearest prototypes under the weighted distance."""
        w = [0.2, 3.0, 0.0]
        _assert_bmus_are_nearest(
            self._faiss_som(feature_weights=w), _data(300, seed=5), w
        )

    def test_bmus_are_nearest_after_setter_and_fit(self) -> None:
        """The index follows set_feature_weights and training."""
        data = _data(300, seed=6)
        som = self._faiss_som(epochs=2, batch_size=64)
        som.identify_bmus(data)  # builds the unweighted index
        w = [1.0, 0.0, 2.0]
        som.set_feature_weights(w)
        _assert_bmus_are_nearest(som, data, w)
        som.fit(data, verbose=False)
        _assert_bmus_are_nearest(som, data, w)
