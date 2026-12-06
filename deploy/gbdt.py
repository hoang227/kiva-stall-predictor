# Guo Sheng's NumpyGBDT, copied unchanged from notebooks/gbdt-guosheng.ipynb (cell 3)
# so the trained model can be saved with pickle and loaded by the API.

"""Histogram Newton boosting, implemented with NumPy and Python's standard library."""
import heapq
import time
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class NumpyGBDT:
    """Binary log-loss boosting on the shared, unchanged input matrix.

    One-hot columns from the same field share a histogram. With
    categorical_splits='one_vs_rest', every categorical candidate is exactly
    a split on an original one-hot column. 'ordered' additionally considers
    subsets of existing categories, ordered by smoothed Newton scores.
    """

    def __init__(self, n_estimators=600, learning_rate=0.05, max_leaves=15,
                 max_depth=6, min_samples_leaf=50, min_child_weight=5.0,
                 l2=10.0, min_gain=0.0, max_bins=64, subsample=0.85,
                 positive_weight=1.0, categorical_splits='one_vs_rest',
                 cat_smooth=10.0, cat_parent_prior=False,
                 linear_init=False, linear_l2=1e-5,
                 focal_gamma=0.0, max_delta_step=0.0, linear_leaf=False,
                 leaf_l2=100.0, leaf_shrinkage=0.5, leaf_max_delta=2.0,
                 feature_fraction=1.0, feature_names=None, seed=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_leaves = max_leaves
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_child_weight = min_child_weight
        self.l2 = l2
        self.min_gain = min_gain
        self.max_bins = max_bins
        self.subsample = subsample
        self.positive_weight = positive_weight
        self.categorical_splits = categorical_splits
        self.cat_smooth = cat_smooth
        self.cat_parent_prior = cat_parent_prior
        self.linear_init = linear_init
        self.linear_l2 = linear_l2
        self.focal_gamma = focal_gamma
        self.max_delta_step = max_delta_step
        self.linear_leaf = linear_leaf
        self.leaf_l2 = leaf_l2
        self.leaf_shrinkage = leaf_shrinkage
        self.leaf_max_delta = leaf_max_delta
        self.feature_fraction = feature_fraction
        self.feature_names = feature_names
        self.seed = seed

    def _gradient_hessian(self, raw, y, weight):
        p = sigmoid(raw)
        if self.focal_gamma == 0:
            return weight * (p - y), weight * np.maximum(p * (1 - p), 1e-8)
        sign = 2 * y - 1
        q = np.clip(np.where(y == 1, p, 1 - p), 1e-12, 1 - 1e-12)
        v, gamma = 1 - q, self.focal_gamma
        a = gamma * q * np.log(q) - v
        gradient = weight * sign * v ** gamma * a
        hessian = weight * q * v ** gamma * (-gamma * a + v * (gamma * (np.log(q) + 1) + 1))
        return gradient, np.maximum(hessian, 1e-8)

    def _fit_linear_initialization(self, X, y, weight):
        # An optional learned initial function F0(x); all later stages are trees.
        # Normalized L2-regularized Newton updates, implemented directly in NumPy.
        n, d = X.shape
        design = np.empty((n, d + 1), dtype=float)
        design[:, :d], design[:, d] = X, 1.0
        coefficient = np.r_[np.zeros(d), self.base_score_]
        regularizer = np.r_[np.full(d, self.linear_l2), 0.0]
        normalized_weight = weight / weight.mean()
        for _ in range(20):
            p = sigmoid(design @ coefficient)
            gradient = design.T @ (normalized_weight * (p - y)) / n + regularizer * coefficient
            curvature = normalized_weight * p * (1 - p)
            hessian = (design.T * curvature) @ design / n + np.diag(regularizer + 1e-9)
            step = np.linalg.solve(hessian, gradient)
            coefficient -= step
            if np.max(np.abs(step)) < 1e-6:
                break
        self.initial_coef_, self.initial_bias_ = coefficient[:-1], float(coefficient[-1])

    def _initial_raw(self, X):
        if self.linear_init:
            return X @ self.initial_coef_ + self.initial_bias_
        return np.full(len(X), self.base_score_)

    def _fit_layout(self, X):
        names = self.feature_names or [f'x{j}' for j in range(X.shape[1])]
        if len(names) != X.shape[1]:
            raise ValueError('feature_names must match the shared input columns')
        groups, numeric = {}, []
        for j, name in enumerate(names):
            if '=' in name:
                groups.setdefault(name.split('=', 1)[0], []).append(j)
            else:
                numeric.append(j)
        self.layout_ = []
        for j in numeric:
            values = np.unique(X[:, j])
            if len(values) <= self.max_bins:
                edges = (values[:-1].astype(float) + values[1:].astype(float)) / 2
            else:
                edges = np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.max_bins + 1)[1:-1]))
            self.layout_.append(dict(name=names[j], columns=[j], edges=edges,
                                     categorical=False, bins=len(edges) + 1))
        for name, columns in groups.items():
            # These are mutually exclusive columns already produced by kit.data.
            part = X[:, columns]
            if not (np.all((part == 0) | (part == 1)) and np.all(part.sum(axis=1) == 1)):
                raise ValueError(f'{name} must contain the original one-hot columns')
            self.layout_.append(dict(name=name, columns=columns, edges=None,
                                     categorical=True, bins=len(columns)))
        sizes = np.array([m['bins'] for m in self.layout_], dtype=int)
        self.offsets_ = np.r_[0, np.cumsum(sizes)]
        self.n_features_in_ = X.shape[1]

    def _encode(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError('Input columns differ from the fitted shared matrix')
        codes = np.empty((len(self.layout_), len(X)), dtype=np.uint16)
        for j, meta in enumerate(self.layout_):
            if meta['categorical']:
                codes[j] = np.argmax(X[:, meta['columns']], axis=1)
            else:
                codes[j] = np.searchsorted(meta['edges'], X[:, meta['columns'][0]], side='right')
        return codes

    def _histogram(self, codes, rows, gradient, hessian):
        histogram = np.empty((3, self.offsets_[-1]), dtype=float)
        g, h = gradient[rows], hessian[rows]
        for j, meta in enumerate(self.layout_):
            code = codes[j, rows].astype(np.intp)
            lo, hi = self.offsets_[j:j + 2]
            histogram[0, lo:hi] = np.bincount(code, minlength=meta['bins'])
            histogram[1, lo:hi] = np.bincount(code, weights=g, minlength=meta['bins'])
            histogram[2, lo:hi] = np.bincount(code, weights=h, minlength=meta['bins'])
        return histogram

    def _best_split(self, histogram, depth):
        first = histogram[:, :self.offsets_[1]].sum(axis=1)
        count, G, H = first
        if depth >= self.max_depth or count < 2 * self.min_samples_leaf:
            return None
        parent = G * G / (H + self.l2)
        best = None

        def consider(j, nl, gl, hl, kind, candidates):
            nonlocal best
            nr, gr, hr = count - nl, G - gl, H - hl
            valid = ((nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
                     & (hl >= self.min_child_weight) & (hr >= self.min_child_weight))
            gain = .5 * (gl * gl / (hl + self.l2) + gr * gr / (hr + self.l2) - parent)
            gain = np.where(valid, gain, -np.inf)
            if len(gain) == 0:
                return
            k = int(np.argmax(gain))
            value = float(gain[k])
            if value > self.min_gain and (best is None or value > best[0]):
                best = (value, j, kind, candidates(k) if callable(candidates) else candidates[k])

        for j, meta in enumerate(self.layout_):
            if j not in self.active_features_:
                continue
            lo, hi = self.offsets_[j:j + 2]
            n, g, h = histogram[:, lo:hi]
            if meta['categorical']:
                consider(j, n, g, h, 'equal', np.arange(len(n)))
                if self.categorical_splits == 'ordered' and np.count_nonzero(n) > 2:
                    order = np.flatnonzero(n)
                    # Optional empirical-Bayes shrinkage to this node's mean
                    # Newton response, rather than to a zero-gradient prior.
                    prior_gradient = G / max(H, 1e-12) if self.cat_parent_prior else 0.0
                    response = -(g[order] + self.cat_smooth * prior_gradient) / (h[order] + self.cat_smooth)
                    order = order[np.argsort(response, kind='stable')]
                    nl, gl, hl = np.cumsum(n[order])[:-1], np.cumsum(g[order])[:-1], np.cumsum(h[order])[:-1]
                    consider(j, nl, gl, hl, 'subset', lambda k: order[:k + 1].copy())
            else:
                consider(j, np.cumsum(n)[:-1], np.cumsum(g)[:-1], np.cumsum(h)[:-1],
                         'threshold', np.arange(len(n) - 1))
        return best

    @staticmethod
    def _go_left(node, code):
        if node['kind'] == 'threshold':
            return code <= node['cut']
        if node['kind'] == 'equal':
            return code == node['cut']
        return node['cut'][code]

    def _grow_tree(self, codes, rows, gradient, hessian, numeric=None):
        self.active_features_ = self._sample_features()
        nodes, pending, leaf_rows = [], [], {}

        def add_node(idx, hist, depth):
            _, G, H = hist[:, :self.offsets_[1]].sum(axis=1)
            number = len(nodes)
            value = float(-G / (H + self.l2))
            if self.max_delta_step:
                value = float(np.clip(value, -self.max_delta_step, self.max_delta_step))
            nodes.append(dict(value=value, feature=-1))
            if self.linear_leaf:
                leaf_rows[number] = idx
            candidate = self._best_split(hist, depth)
            if candidate is not None:
                heapq.heappush(pending, (-candidate[0], number, idx, hist, depth, candidate))
            return number

        add_node(rows, self._histogram(codes, rows, gradient, hessian), 0)
        leaves = 1
        while pending and leaves < self.max_leaves:
            _, number, idx, hist, depth, candidate = heapq.heappop(pending)
            gain, j, kind, cut = candidate
            if kind == 'subset':
                membership = np.zeros(self.layout_[j]['bins'], dtype=bool)
                membership[cut] = True
                cut = membership
            else:
                cut = int(cut)
            node = nodes[number]
            node.update(feature=j, kind=kind, cut=cut, gain=gain)
            leaf_rows.pop(number, None)
            mask = self._go_left(node, codes[j, idx])
            left_rows, right_rows = idx[mask], idx[~mask]
            # Build only the smaller child histogram; obtain its sibling by subtraction.
            if len(left_rows) <= len(right_rows):
                left_hist = self._histogram(codes, left_rows, gradient, hessian)
                right_hist = hist - left_hist
            else:
                right_hist = self._histogram(codes, right_rows, gradient, hessian)
                left_hist = hist - right_hist
            node['left'] = add_node(left_rows, left_hist, depth + 1)
            node['right'] = add_node(right_rows, right_hist, depth + 1)
            self.feature_importances_[j] += gain
            leaves += 1
        if self.linear_leaf:
            for number, idx in leaf_rows.items():
                values, h = numeric[idx], hessian[idx]
                center = np.average(values, axis=0, weights=h)
                centered = values - center
                matrix = (centered.T * h) @ centered + self.leaf_l2 * np.eye(values.shape[1])
                slope = np.linalg.solve(matrix, -(centered.T @ gradient[idx]))
                nodes[number]['center'] = center
                nodes[number]['slope'] = self.leaf_shrinkage * slope
        return nodes

    def _sample_features(self):
        count = len(self.layout_)
        if self.feature_fraction == 1:
            return set(range(count))
        selected = self.rng_.choice(count, max(1, int(np.ceil(count * self.feature_fraction))), replace=False)
        return set(map(int, selected))

    def _predict_tree(self, tree, codes, numeric=None):
        result = np.empty(codes.shape[1], dtype=float)
        stack = [(0, np.arange(codes.shape[1]))]
        while stack:
            number, rows = stack.pop()
            node = tree[number]
            if node['feature'] < 0:
                values = node['value']
                if 'slope' in node:
                    values = values + (numeric[rows] - node['center']) @ node['slope']
                    if self.leaf_max_delta:
                        values = np.clip(values, -self.leaf_max_delta, self.leaf_max_delta)
                result[rows] = values
            else:
                mask = self._go_left(node, codes[node['feature'], rows])
                stack.append((node['left'], rows[mask]))
                stack.append((node['right'], rows[~mask]))
        return result

    def fit(self, X, y, eval_set=None, eval_metric=None, evaluate_every=25,
            patience=100, verbose=True, sample_weight=None):
        X, y = np.asarray(X), np.asarray(y, dtype=float)
        self._fit_layout(X)
        codes = self._encode(X)
        self.linear_columns_ = [meta['columns'][0] for meta in self.layout_
                                if not meta['categorical'] and not meta['name'].endswith('_missing')]
        numeric = X[:, self.linear_columns_].astype(float) if self.linear_leaf else None
        rng = np.random.default_rng(self.seed)
        self.rng_ = rng
        weight = np.where(y == 1, self.positive_weight, 1.0)
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=float)
            weight *= sample_weight / sample_weight.mean()
        prior = np.clip(np.average(y, weights=weight), 1e-8, 1 - 1e-8)
        self.base_score_ = float(np.log(prior / (1 - prior)))
        if self.linear_init:
            self._fit_linear_initialization(X, y, weight)
        raw = self._initial_raw(X)
        if eval_set is not None:
            X_eval, y_eval = eval_set
            eval_codes = self._encode(np.asarray(X_eval))
            eval_numeric = np.asarray(X_eval)[:, self.linear_columns_].astype(float) if self.linear_leaf else None
            eval_raw = self._initial_raw(np.asarray(X_eval))
        self.trees_, self.history_ = [], []
        self.feature_importances_ = np.zeros(len(self.layout_))
        self.best_score_, self.best_iteration_ = -np.inf, 0
        started = time.time()
        for iteration in range(1, self.n_estimators + 1):
            gradient, hessian = self._gradient_hessian(raw, y, weight)
            rows = (np.flatnonzero(rng.random(len(y)) < self.subsample)
                    if self.subsample < 1 else np.arange(len(y)))
            tree = self._grow_tree(codes, rows, gradient, hessian, numeric)
            self.trees_.append(tree)
            raw += self.learning_rate * self._predict_tree(tree, codes, numeric)
            if eval_set is not None:
                eval_raw += self.learning_rate * self._predict_tree(tree, eval_codes, eval_numeric)
            if iteration % evaluate_every == 0 or iteration == self.n_estimators:
                record = {'iteration': iteration,
                          'train_logloss': float(np.mean(np.logaddexp(0, raw) - y * raw)),
                          'seconds': round(time.time() - started, 2)}
                if eval_set is not None:
                    value = float(eval_metric(y_eval, eval_raw))
                    record['val_pr_auc'] = value
                    record['val_logloss'] = float(np.mean(np.logaddexp(0, eval_raw) - y_eval * eval_raw))
                    if value > self.best_score_ + 1e-6:
                        self.best_score_, self.best_iteration_ = value, iteration
                self.history_.append(record)
                if verbose:
                    print(record, flush=True)
                if eval_set is not None and iteration - self.best_iteration_ >= patience:
                    break
        if eval_set is not None:
            self.trees_ = self.trees_[:self.best_iteration_]
        else:
            self.best_iteration_ = len(self.trees_)
        self.n_iter_ = len(self.trees_)
        # Early stopping removes trees, so importance must describe only retained trees.
        self.feature_importances_ = np.zeros(len(self.layout_))
        for tree in self.trees_:
            for node in tree:
                if node['feature'] >= 0:
                    self.feature_importances_[node['feature']] += node['gain']
        return self

    def decision_function(self, X):
        codes = self._encode(np.asarray(X))
        numeric = np.asarray(X)[:, self.linear_columns_].astype(float) if self.linear_leaf else None
        raw = self._initial_raw(np.asarray(X))
        for tree in self.trees_:
            raw += self.learning_rate * self._predict_tree(tree, codes, numeric)
        return raw

    def predict_risk(self, X):
        return sigmoid(self.decision_function(X))
