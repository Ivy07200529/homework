"""Hand-designed Bayesian network for MNIST digit classification.

Six local densities, original aspect ratio, hole count/location and three
stroke directions. Feature extraction uses one image alone. No digit means,
templates, learned embeddings, hidden variables or automatic structure learning.

Standalone grading module: NumPy is the only dependency.
"""

import numpy as np

FEATURE_NAMES = (
    "upper_left_density", "upper_right_density",
    "middle_left_density", "middle_right_density",
    "lower_left_density", "lower_right_density", "aspect_ratio", "hole_count",
    "hole_position", "upper_direction", "middle_direction", "lower_direction",
)
FEATURE_CARDINALITIES = (5,) * 12
DENSITY_CUTS = (0.08, 0.22, 0.40, 0.62)
ASPECT_CUTS = (0.35, 0.55, 0.75, 0.95)
FOREGROUND_THRESHOLD = 64
MIN_HOLE_AREA = 3
MODEL_VERSION = "geometric_density_direction_v1"
# Every feature additionally has Y as a parent. These seven edges are fixed.
# Density chains: 0->2->4 and 1->3->5; holes: 7->8; directions: 9->10->11.
FEATURE_PARENTS = (None, None, 0, 1, 2, 3, None, None, 7, None, 9, 10)



def validate_images(X):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 784:
        raise ValueError("X must have shape (n_samples, 784).")
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        raise ValueError("X must contain real numeric pixel values.")
    if not np.isfinite(X).all() or np.any(X < 0) or np.any(X > 255):
        raise ValueError("Pixels must be finite and in [0, 255].")
    return X


def foreground_geometry(X):
    """One batch -> original mask, normalized gray/mask, bounding box geometry."""
    gray = X.reshape(-1, 28, 28)
    ink = gray > FOREGROUND_THRESHOLD
    rows, columns = ink.any(axis=2), ink.any(axis=1)
    active = rows.any(axis=1)
    top, left = rows.argmax(axis=1), columns.argmax(axis=1)
    bottom = 28 - rows[:, ::-1].argmax(axis=1)
    right = 28 - columns[:, ::-1].argmax(axis=1)
    top, left = np.where(active, top, 0), np.where(active, left, 0)
    bottom, right = np.where(active, bottom, 28), np.where(active, right, 28)
    height, width = bottom - top, right - left
    centers = (np.arange(24) + .5) / 24
    ri = top[:, None] + (height[:, None] * centers).astype(int)
    ci = left[:, None] + (width[:, None] * centers).astype(int)
    indexing = (np.arange(len(X))[:, None, None], ri[:, :, None], ci[:, None, :])
    mask = ink[indexing]
    normalized_gray = np.where(mask, gray[indexing] / 255.0, 0.0)
    return ink, mask, normalized_gray, top, height, width


def enclosed_background(ink):
    """Flood exterior background using four-neighbor connectivity, from scratch.

    A padded empty frame connects all exterior background. Iterate binary
    propagation until no new background pixels can be reached. The complement
    inside the original image is exactly the enclosed four-connected background.
    """
    ink = np.asarray(ink, dtype=bool)
    if ink.ndim != 3:
        raise ValueError("ink must have shape (N,H,W).")
    background = ~np.pad(ink, ((0, 0), (1, 1), (1, 1)), constant_values=False)
    outside = np.zeros_like(background)
    outside[:, 0, :] = outside[:, -1, :] = True
    outside[:, :, 0] = outside[:, :, -1] = True
    while True:
        expanded = outside.copy()
        expanded[:, 1:, :] |= outside[:, :-1, :]
        expanded[:, :-1, :] |= outside[:, 1:, :]
        expanded[:, :, 1:] |= outside[:, :, :-1]
        expanded[:, :, :-1] |= outside[:, :, 1:]
        expanded &= background
        if np.array_equal(expanded, outside):
            break
        outside = expanded
    return (background & ~outside)[:, 1:-1, 1:-1]


def hole_measurements(ink, top, height):
    """Return count and position states, each in 0..4.

    Count: 0,1,2,3,4-or-more connected holes with area >=3 original pixels.
    Position: 0 none; 1 upper (<.4); 2 middle; 3 lower (>=.6);
    4 multiple holes. A single hole's centroid is relative to the foreground box.
    Topology is measured BEFORE resizing to avoid creating or closing a gap.
    """
    enclosed = enclosed_background(ink)
    output = np.zeros((len(ink), 2), dtype=np.int64)
    h, w = ink.shape[1:]
    for n in np.flatnonzero(enclosed.any(axis=(1, 2))):
        remaining = enclosed[n].copy()
        centroids = []
        for rr, cc in zip(*np.nonzero(remaining)):
            if not remaining[rr, cc]:
                continue
            stack = [(int(rr), int(cc))]
            remaining[rr, cc] = False
            area, row_sum = 0, 0
            while stack:
                r, c = stack.pop()
                area += 1
                row_sum += r
                for nr, nc in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
                    if 0 <= nr < h and 0 <= nc < w and remaining[nr, nc]:
                        remaining[nr, nc] = False
                        stack.append((nr, nc))
            if area >= MIN_HOLE_AREA:
                centroids.append((row_sum/area - top[n] + .5) / height[n])
        count = len(centroids)
        output[n, 0] = min(count, 4)
        if count == 1:
            output[n, 1] = 1 + int(np.searchsorted((.4, .6), centroids[0], side="right"))
        elif count > 1:
            output[n, 1] = 4
    return output


def stroke_directions(gray):
    """Dominant unsigned stroke tangent in upper/middle/lower bands.

    Sobel gradients are written explicitly. The stroke tangent is perpendicular
    to the gradient. Magnitude-weighted votes use four 45-degree sectors:
    1 horizontal, 2 backslash, 3 vertical, 4 slash; 0 means no gradient energy.
    Ties use the lowest direction index, a fixed deterministic convention.
    """
    padded = np.pad(gray, ((0, 0), (1, 1), (1, 1)), constant_values=0)
    gx = (padded[:, :-2, 2:] + 2*padded[:, 1:-1, 2:] + padded[:, 2:, 2:]
          - padded[:, :-2, :-2] - 2*padded[:, 1:-1, :-2] - padded[:, 2:, :-2])
    gy = (padded[:, 2:, :-2] + 2*padded[:, 2:, 1:-1] + padded[:, 2:, 2:]
          - padded[:, :-2, :-2] - 2*padded[:, :-2, 1:-1] - padded[:, :-2, 2:])
    angle = np.mod(np.arctan2(gx, -gy), np.pi)
    sectors = (np.floor((angle + np.pi/8) / (np.pi/4)).astype(int) % 4)
    magnitude = np.hypot(gx, gy)
    histograms = np.stack([
        (magnitude * (sectors == state)).reshape(-1, 3, 8, 24).sum(axis=(2, 3))
        for state in range(4)
    ], axis=2)
    output = 1 + histograms.argmax(axis=2)
    output[histograms.sum(axis=2) == 0] = 0
    return output




def _labels(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or not n:
        raise ValueError("y must have shape (n_samples,) and training must be nonempty.")
    if not np.issubdtype(y.dtype, np.number) or np.iscomplexobj(y):
        raise ValueError("Labels must be integers in [0, 9].")
    if not np.isfinite(y).all() or np.any(y < 0) or np.any(y > 9) or np.any(y != np.floor(y)):
        raise ValueError("Labels must be integers in [0, 9].")
    return y.astype(np.int64)


def shape_measurements(X):
    """Return 12 label-free measurements before density and aspect binning.

    Columns 0:6 are densities, column 6 is aspect ratio, and columns 7:12
    already contain discrete states: hole count, location and three directions.
    Blank images have zero density, aspect 1, no holes and no gradient energy.
    """
    X = validate_images(X)
    values = np.empty((len(X), 12), dtype=np.float64)
    for start in range(0, len(X), 512):
        ink, mask, gray, top, height, width = foreground_geometry(X[start:start+512])
        block = values[start:start+len(ink)]
        block[:, :6] = mask.reshape(-1,3,8,2,12).mean(axis=(2,4)).reshape(-1,6)
        block[:, 6] = width/height
        block[:, 7:9] = hole_measurements(ink, top, height)
        block[:, 9:12] = stroke_directions(gray)
    return values


def extract_features(X):
    """Raw (N,784) -> (N,12) discrete states, each in {0,1,2,3,4}."""
    values = shape_measurements(X)
    features = values.astype(np.int64)
    features[:, :6] = np.searchsorted(DENSITY_CUTS, values[:, :6], side="right")
    features[:, 6] = np.searchsorted(ASPECT_CUTS, values[:, 6], side="right")
    return features



class BayesNetClassifier:
    """Small Bayesian Network Protocol v1; observed spatial Markov dependencies.

    Left/right density chains and a direction chain run top->middle->bottom.
    Hole count conditions hole position. Y is a parent of all twelve features.
    """

    feature_parents = FEATURE_PARENTS

    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and strictly positive.")
        self.alpha = float(alpha)
        self.classes_ = np.arange(10)

    def fit(self, X, y):
        X = validate_images(X)
        y = _labels(y, len(X))
        return self._fit_features(extract_features(X), y)

    def _fit_features(self, feature_states, labels):
        """Estimate class priors and conditional tables from discrete features."""
        feature_states = self._validate_features(feature_states)
        labels = _labels(labels, len(feature_states))
        self.parents_ = tuple(self.feature_parents)
        if len(self.parents_) != 12:
            raise ValueError("Exactly 12 feature parent specifications are required.")
        for feature_index, parent_index in enumerate(self.parents_):
            if parent_index is not None and not (
                isinstance(parent_index, (int, np.integer))
                and 0 <= parent_index < feature_index
            ):
                raise ValueError("Feature parents must precede their children in the fixed DAG.")
        self.class_count_ = np.bincount(labels, minlength=10)
        self.class_log_prior_ = np.log(
            (self.class_count_ + self.alpha) / (len(labels) + 10 * self.alpha)
        )
        self.counts_, self.log_cpts_ = [], []
        for feature_index, parent_index in enumerate(self.parents_):
            state_count = FEATURE_CARDINALITIES[feature_index]
            if parent_index is None:
                shape = (10, state_count)
                flat_indices = labels * state_count + feature_states[:, feature_index]
            else:
                parent_state_count = FEATURE_CARDINALITIES[parent_index]
                shape = (10, parent_state_count, state_count)
                flat_indices = (
                    (labels * parent_state_count + feature_states[:, parent_index])
                    * state_count + feature_states[:, feature_index]
                )
            counts = np.bincount(flat_indices, minlength=int(np.prod(shape))).reshape(shape)
            # Last axis is always the child state, so EVERY parent context sums to one.
            probabilities = (counts + self.alpha) / (
                counts.sum(axis=-1, keepdims=True) + state_count * self.alpha
            )
            self.counts_.append(counts)
            self.log_cpts_.append(np.log(probabilities))
        return self

    @staticmethod
    def _validate_features(feature_states):
        feature_states = np.asarray(feature_states)
        if feature_states.ndim != 2 or feature_states.shape[1] != 12:
            raise ValueError("Features must have shape (n_samples, 12).")
        if (
            not np.issubdtype(feature_states.dtype, np.integer)
            or np.any(feature_states < 0)
            or np.any(feature_states >= 5)
        ):
            raise ValueError("Feature states must be integers in [0, 4].")
        return feature_states.astype(np.intp, copy=False)

    def log_factors_from_features(self, feature_states):
        """Return (N,10,13): prior plus one log-CPT contribution per feature."""
        if not hasattr(self, "log_cpts_"):
            raise RuntimeError("Call fit before prediction.")
        feature_states = self._validate_features(feature_states)
        factors = np.empty((len(feature_states), 10, 13), dtype=np.float64)
        factors[:, :, 0] = self.class_log_prior_
        for feature_index, parent_index in enumerate(self.parents_):
            for digit in self.classes_:
                if parent_index is None:
                    factors[:, digit, feature_index + 1] = self.log_cpts_[feature_index][
                        digit, feature_states[:, feature_index]
                    ]
                else:
                    factors[:, digit, feature_index + 1] = self.log_cpts_[feature_index][
                        digit, feature_states[:, parent_index], feature_states[:, feature_index]
                    ]
        return factors

    def predict_log_joint(self, X):
        return self.log_factors_from_features(extract_features(X)).sum(axis=2)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_joint(X), axis=1)]

    def predict_proba(self, X):
        scores = self.predict_log_joint(X)
        probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def explain(self, X):
        """Expose each observed state and each probability term for inspection."""
        features = extract_features(X)
        factors = self.log_factors_from_features(features)
        scores = factors.sum(axis=2)
        return {
            "feature_names": FEATURE_NAMES,
            "features": features,
            "factor_names": ("class_prior",) + FEATURE_NAMES,
            "log_factors": factors,
            "log_joint": scores,
            "prediction": self.classes_[scores.argmax(axis=1)],
        }
