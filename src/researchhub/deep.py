"""LightGCN (He et al., SIGIR 2020) trained with a sampled softmax loss.

The researcher-paper bookmarks form a graph. Each node starts with a learned vector; every
layer replaces it by the normalised average of its neighbours, and the final vector is the
mean over all layers. The original BPR loss needs hundreds of epochs; sampled softmax
(Wu et al., 2022, "On the Effectiveness of Sampled Softmax Loss for Item Recommendation")
converges in far fewer, which matters without a GPU.
"""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse

from .models import Recommender


def normalized_graph(x: sparse.csr_matrix) -> torch.Tensor:
    """D^-1/2 A D^-1/2 of the bipartite graph; users come first, then papers."""
    a = sparse.bmat([[None, x], [x.T, None]], format="csr", dtype=np.float32)
    degree = np.maximum(np.asarray(a.sum(1)).ravel(), 1)
    d = sparse.diags((1 / np.sqrt(degree)).astype(np.float32))
    a = (d @ a @ d).tocsr()
    return torch.sparse_csr_tensor(torch.from_numpy(a.indptr.astype(np.int64)),
                                   torch.from_numpy(a.indices.astype(np.int64)),
                                   torch.from_numpy(a.data.astype(np.float32)), size=a.shape)


class LightGCN(Recommender):
    def __init__(self, dim=64, layers=2, temperature=0.15, lr=0.01, reg=1e-6, epochs=20,
                 batch=4096, negatives=1024, seed=42, on_epoch=None):
        self.dim, self.layers, self.temperature, self.lr, self.reg = dim, layers, temperature, lr, reg
        self.epochs, self.batch, self.negatives, self.seed = epochs, batch, negatives, seed
        self.on_epoch = on_epoch  # callback(epoch, model) -> True to stop

    def _propagate(self, e):
        total = e
        for _ in range(self.layers):
            e = self.graph @ e
            total = total + e
        return total / (self.layers + 1)

    def _export(self, emb):
        with torch.no_grad():
            z = F.normalize(self._propagate(emb), dim=1).numpy()
        self.user, self.item = z[:self.x.shape[0]], z[self.x.shape[0]:]

    def _fit(self):
        torch.manual_seed(self.seed)
        n_users, n_items = self.x.shape
        self.graph = normalized_graph(self.x)
        coo = self.x.tocoo()
        users, items = (torch.from_numpy(v.astype(np.int64)) for v in (coo.row, coo.col))
        emb = torch.nn.Parameter(torch.randn(n_users + n_items, self.dim) * 0.1)
        opt = torch.optim.Adam([emb], lr=self.lr)
        for epoch in range(1, self.epochs + 1):
            for idx in torch.randperm(len(users)).split(self.batch):
                u, i = users[idx], items[idx]
                neg = torch.randint(n_items, (self.negatives,))
                z = F.normalize(self._propagate(emb), dim=1)
                zu = z[u]
                pos = (zu * z[n_users + i]).sum(1, keepdim=True)
                logits = torch.cat([pos, zu @ z[n_users + neg].T], 1) / self.temperature
                loss = F.cross_entropy(logits, torch.zeros(len(u), dtype=torch.long))
                loss = loss + self.reg * emb.pow(2).sum() / n_users
                opt.zero_grad()
                loss.backward()
                opt.step()
            if self.on_epoch:
                self._export(emb)
                if self.on_epoch(epoch, self):
                    break
        self._export(emb)

    def score(self, users):
        return self.user[users] @ self.item.T
