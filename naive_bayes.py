import numpy as np
import matplotlib.pyplot as plt

data_x = [(4.9, 3.3), (5.6, 4.5), (6.4, 4.3), (6.7, 5.7), (6.3, 5.0), (5.2, 3.9), (5.5, 3.7), (5.6, 3.6), (5.5, 3.8), (6.1, 4.7), (7.4, 6.1), (6.0, 5.1), (5.5, 4.4), (5.9, 5.1), (6.5, 5.8), (6.5, 4.6), (6.7, 4.4), (6.3, 5.6), (5.9, 4.8), (6.0, 4.5), (5.6, 4.1), (5.6, 4.9), (4.9, 4.5), (6.2, 4.5), (6.1, 4.7), (6.1, 4.9), (6.2, 5.4), (5.7, 4.2), (6.1, 5.6), (5.8, 4.0), (6.6, 4.6), (5.6, 4.2), (7.2, 6.1), (7.7, 6.7), (5.6, 3.9), (7.7, 6.9), (6.0, 4.0), (6.1, 4.0), (7.6, 6.6), (5.1, 3.0), (6.3, 6.0), (6.7, 5.7), (6.8, 5.9), (6.4, 5.5), (7.0, 4.7), (5.8, 5.1), (5.8, 5.1), (6.4, 5.3), (6.3, 4.9), (6.4, 5.3), (5.7, 3.5), (7.2, 5.8), (6.4, 5.6), (5.7, 4.5), (6.0, 4.5), (7.7, 6.1), (6.2, 4.3), (7.1, 5.9), (7.3, 6.3), (5.0, 3.3), (6.3, 5.1), (5.8, 3.9), (6.4, 4.5), (6.3, 5.6), (6.8, 5.5), (6.9, 5.4), (5.5, 4.0), (5.7, 4.1), (6.5, 5.5), (6.3, 4.7), (5.0, 3.5), (6.7, 5.8), (6.9, 4.9), (7.7, 6.7), (5.8, 4.1), (6.4, 5.6), (6.7, 5.2), (6.7, 4.7), (5.4, 4.5), (6.8, 4.8), (5.7, 4.2), (5.5, 4.0), (6.3, 4.9), (6.5, 5.2), (5.8, 5.1), (6.0, 4.8), (6.2, 4.8), (6.5, 5.1), (7.9, 6.4), (6.7, 5.0), (6.7, 5.6), (6.0, 5.0), (6.1, 4.6), (5.7, 5.0), (7.2, 6.0), (6.3, 4.4), (5.9, 4.2), (6.9, 5.1), (6.6, 4.4), (6.9, 5.7)]
data_y = [-1, -1, -1, 1, 1, -1, -1, -1, -1, -1, 1, -1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1, -1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, 1, 1, 1, -1, 1, 1, 1, 1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1, 1, 1, 1, -1, -1, 1, -1, -1, 1, -1, 1, -1, 1, 1, -1, -1, -1, -1, -1, -1, 1, 1, 1, 1, 1, 1, -1, 1, 1, -1, 1, 1, -1, -1, 1, -1, 1]

X = np.array(data_x)
y = np.array(data_y)
classes = np.unique(y)

rng = np.random.default_rng(42)
tr, te = [], []
for c in classes:
    idx = np.where(y == c)[0]
    rng.shuffle(idx)
    n = max(1, int(0.3 * len(idx)))
    te.extend(idx[:n]); tr.extend(idx[n:])
tr, te = np.array(tr), np.array(te)
Xtr, ytr = X[tr], y[tr]
Xte, yte = X[te], y[te]

class GaussianNB:
    def fit(self, X, y):
        self.cls = np.unique(y)
        self.pri = {c: (y == c).mean() for c in self.cls}
        self.mu  = {c: X[y == c].mean(0) for c in self.cls}
        self.var = {c: X[y == c].var(0) + 1e-9 for c in self.cls}
        return self

    def _lp(self, x):
        s = {}
        for c in self.cls:
            s[c] = np.log(self.pri[c]) + np.sum(
                -0.5 * np.log(2 * np.pi * self.var[c]) - 0.5 * (x - self.mu[c]) ** 2 / self.var[c])
        return s

    def predict(self, X):
        return np.array([max(self._lp(x), key=self._lp(x).get) for x in X])

    def proba(self, X, c=1):
        out = []
        for x in X:
            s = self._lp(x)
            v = np.array(list(s.values())); v -= v.max(); p = np.exp(v); p /= p.sum()
            out.append(p[list(s.keys()).index(c)])
        return np.array(out)

clf = GaussianNB().fit(Xtr, ytr)
yp = clf.predict(Xte)
acc = (yp == yte).mean()
print(f"accuracy = {acc*100:.2f}%")

mk = {-1: 'o', 1: 's'}
cl = {-1: 'tab:blue', 1: 'tab:red'}

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for c in classes:
    m = ytr == c
    ax[0].scatter(Xtr[m, 0], Xtr[m, 1], marker=mk[c], color=cl[c], s=60, edgecolor='k', label=f'class {c}')
ax[0].set_title('Train'); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[0].set_xlabel('x1'); ax[0].set_ylabel('x2')

for c in classes:
    m = yte == c
    ax[1].scatter(Xte[m, 0], Xte[m, 1], marker=mk[c], color=cl[c], s=60, edgecolor='k', label=f'class {c}')
w = yp != yte
if w.any():
    ax[1].scatter(Xte[w, 0], Xte[w, 1], marker='x', color='k', s=90, label='error')

xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - .3, X[:, 0].max() + .3, 200),
                     np.linspace(X[:, 1].min() - .3, X[:, 1].max() + .3, 200))
p1 = clf.proba(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax[1].contour(xx, yy, p1, levels=[0.5], colors='k', linewidths=1.5)
ax[1].set_title(f'Test (acc={acc*100:.1f}%)'); ax[1].legend(); ax[1].grid(alpha=0.3)
ax[1].set_xlabel('x1'); ax[1].set_ylabel('x2')

plt.tight_layout(); plt.show()