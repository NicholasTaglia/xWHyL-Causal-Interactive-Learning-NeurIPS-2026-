from dagma.locally_connected import LocallyConnected
import torch
import torch.nn as nn
import numpy as np
from  torch import optim
import copy
from tqdm.auto import tqdm
import typing

from structure_learners.dagma_penalties import DagmaPenalty
from structure_learners.score import nl_loss_fn


__all__ = ["DagmaMLP", "DagmaNonlinear"]


class DagmaMLP(nn.Module): 
    """
    Class that models the structural equations for the causal graph using MLPs.
    """
    
    def __init__(self, dims: typing.List[int], bias: bool = True, dtype: torch.dtype = torch.double):
        r"""
        Parameters
        ----------
        dims : typing.List[int]
            Number of neurons in hidden layers of each MLP representing each structural equation.
        bias : bool, optional
            Flag whether to consider bias or not, by default ``True``
        dtype : torch.dtype, optional
            Float precision, by default ``torch.double``
        """
        torch.set_default_dtype(dtype)
        super(DagmaMLP, self).__init__()
        assert len(dims) >= 2
        assert dims[-1] == 1
        self.dims, self.d = dims, dims[0]
        self.I = torch.eye(self.d)
        self.fc1 = nn.Linear(self.d, self.d * dims[1], bias=bias)
        nn.init.zeros_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        # fc2: local linear layers
        layers = []
        for l in range(len(dims) - 2):
            layers.append(LocallyConnected(self.d, dims[l + 1], dims[l + 2], bias=bias))
        self.fc2 = nn.ModuleList(layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [n, d] -> [n, d]
        r"""
        Applies the current states of the structural equations to the dataset X

        Parameters
        ----------
        x : torch.Tensor
            Input dataset with shape :math:`(n,d)`.

        Returns
        -------
        torch.Tensor
            Result of applying the structural equations to the input data.
            Shape :math:`(n,d)`.
        """
        x = self.fc1(x)
        x = x.view(-1, self.dims[0], self.dims[1])
        for fc in self.fc2:
            x = torch.sigmoid(x)
            x = fc(x)
        x = x.squeeze(dim=2)
        return x

    def h_func(self, s: float = 1.0) -> torch.Tensor:
        r"""
        Constrain 2-norm-squared of fc1 weights along m1 dim to be a DAG

        Parameters
        ----------
        s : float, optional
            Controls the domain of M-matrices, by default 1.0

        Returns
        -------
        torch.Tensor
            A scalar value of the log-det acyclicity function :math:`h(\Theta)`.
        """
        fc1_weight = self.fc1.weight
        fc1_weight = fc1_weight.view(self.d, -1, self.d)
        A = torch.sum(fc1_weight ** 2, dim=1).t()  # [i, j]
        h = -torch.slogdet(s * self.I - A)[1] + self.d * np.log(s)
        return h

    def fc1_l1_reg(self) -> torch.Tensor:
        r"""
        Takes L1 norm of the weights in the first fully-connected layer

        Returns
        -------
        torch.Tensor
            A scalar value of the L1 norm of first FC layer. 
        """
        return torch.sum(torch.abs(self.fc1.weight))

    @torch.no_grad()
    def fc1_to_adj(self) -> np.ndarray:  # [j * m1, i] -> [i, j]
        r"""
        Computes the induced weighted adjacency matrix W from the first FC weights.
        Intuitively each edge weight :math:`(i,j)` is the *L2 norm of the functional influence of variable i to variable j*.

        Returns
        -------
        np.ndarray
            :math:`(d,d)` weighted adjacency matrix 
        """
        return self.fc1_to_adj_diff().cpu().detach().numpy()

    def fc1_to_adj_diff(self) -> torch.Tensor:  # [j * m1, i] -> [i, j]
        r"""
        Differentiable version of :meth:`fc1_to_adj`.

        Returns a :math:`(d,d)` tensor that remains on the computational
        graph so that gradients can flow back through any downstream
        penalty computation.

        Returns
        -------
        torch.Tensor
            :math:`(d,d)` weighted adjacency matrix (differentiable).
        """
        fc1_weight = self.fc1.weight
        fc1_weight = fc1_weight.view(self.d, -1, self.d)
        A = torch.sum(fc1_weight ** 2, dim=1).t()
        W = torch.sqrt(A + 1e-16)  # eps for numerical stability in grad
        return W

    @torch.no_grad()
    def initialize_fc1_from_adj(self, W_init: np.ndarray) -> None:
        r"""Warm-start the first layer from an adjacency matrix estimate.

        Each target node shares the same incoming edge template across the
        first hidden units, scaled so that :meth:`fc1_to_adj_diff` recovers
        approximately ``abs(W_init)`` at initialization.
        """
        W_array = np.array(W_init, dtype=float, copy=True)
        if W_array.shape != (self.d, self.d):
            raise ValueError(
                f"Expected W_init with shape {(self.d, self.d)}, got {W_array.shape}."
            )

        np.fill_diagonal(W_array, 0.0)
        m1 = self.dims[1]
        scale = float(np.sqrt(m1))

        self.fc1.weight.zero_()
        if self.fc1.bias is not None:
            self.fc1.bias.zero_()

        fc1_weight = self.fc1.weight.view(self.d, m1, self.d)
        W_tensor = torch.as_tensor(W_array, dtype=self.fc1.weight.dtype, device=self.fc1.weight.device)
        for target_idx in range(self.d):
            incoming = W_tensor[:, target_idx] / scale
            fc1_weight[target_idx, :, :] = incoming.unsqueeze(0).expand(m1, -1)
            fc1_weight[target_idx, :, target_idx] = 0.0


class DagmaNonlinear:
    """
    Class that implements the DAGMA algorithm
    """
    
    def __init__(self, model: nn.Module, verbose: bool = False, dtype: torch.dtype = torch.double,
                 penalties: typing.Optional[typing.List[DagmaPenalty]] = None,
                 loss_type: str = "log_mse"):
        """
        Parameters
        ----------
        model : nn.Module
            Neural net that models the structural equations.
        verbose : bool, optional
            If true, the loss/score and h values will print to stdout every ``checkpoint`` iterations,
            as defined in :py:meth:`~dagma.nonlinear.DagmaNonlinear.fit`. Defaults to ``False``.
        dtype : torch.dtype, optional
            float number precision, by default ``torch.double``.
        penalties : list of DagmaPenalty, optional
            Custom penalty terms added to the DAGMA objective during optimisation.
            Each penalty contributes a differentiable scalar value that is added
            to the objective before ``backward()``. Defaults to ``None``.
        """
        self.vprint = print if verbose else lambda *a, **k: None
        self.model = model
        self.dtype = dtype
        self.penalties: typing.List[DagmaPenalty] = penalties if penalties is not None else []
        self.loss_type = loss_type
        self.loss_history: typing.List[dict[str, typing.Any]] = []
        self._global_iter = 0
    
    def log_mse_loss(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        r"""
        Computes the logarithm of the MSE loss:
            .. math::
                \frac{d}{2} \log\left( \frac{1}{n} \sum_{i=1}^n (\mathrm{output}_i - \mathrm{target}_i)^2 \right)
        
        Parameters
        ----------
        output : torch.Tensor
            :math:`(n,d)` output of the model
        target : torch.Tensor
            :math:`(n,d)` input dataset

        Returns
        -------
        torch.Tensor
            A scalar value of the loss.
        """
        n, d = target.shape
        loss = 0.5 * d * torch.log(1 / n * torch.sum((output - target) ** 2))
        return loss

    def _compute_score(
        self,
        output: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        W_adj = self.model.fc1_to_adj_diff()
        if self.loss_type == "log_mse":
            return self.log_mse_loss(output, target), W_adj
        if self.loss_type == "nl_logll":
            return nl_loss_fn.nl_logll_loss(output, target, W_adj=W_adj), W_adj
        raise ValueError(
            f"Unsupported nonlinear DAGMA loss_type {self.loss_type!r}. "
            "Expected 'log_mse' or 'nl_logll'."
        )

    def minimize(self, 
                 max_iter: float, 
                 lr: float, 
                 lambda1: float, 
                 lambda2: float, 
                 mu: float, 
                 s: float,
                 lr_decay: float = False, 
                 tol: float = 1e-6, 
                 pbar: typing.Optional[tqdm] = None,
        ) -> tuple[bool, typing.List[dict[str, typing.Any]]]:
        r"""
        Solves the optimization problem: 
            .. math::
                \arg\min_{W(\Theta) \in \mathbb{W}^s} \mu \cdot Q(\Theta; \mathbf{X}) + h(W(\Theta)),
        where :math:`Q` is the score function, and :math:`W(\Theta)` is the induced weighted adjacency matrix
        from the model parameters. 
        This problem is solved via (sub)gradient descent using adam acceleration.

        Parameters
        ----------
        max_iter : float
            Maximum number of (sub)gradient iterations.
        lr : float
            Learning rate.
        lambda1 : float
            L1 penalty coefficient. Only applies to the parameters that induce the weighted adjacency matrix.
        lambda2 : float
            L2 penalty coefficient. Applies to all the model parameters.
        mu : float
            Weights the score function.
        s : float
            Controls the domain of M-matrices.
        lr_decay : float, optional
            If ``True``, an exponential decay scheduling is used. By default ``False``.
        tol : float, optional
            Tolerance to admit convergence. Defaults to 1e-6.
        pbar : tqdm, optional
            Controls bar progress. Defaults to ``tqdm()``.

        Returns
        -------
        bool
            ``True`` if the optimization succeded. This can be ``False`` when at any iteration, the model's adjacency matrix 
            got outside of the domain of M-matrices.
        """
        self.vprint(f'\nMinimize s={s} -- lr={lr}')
        optimizer = optim.Adam(self.model.parameters(), lr=lr, betas=(.99,.999), weight_decay=mu*lambda2)
        if lr_decay is True:
            scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)
        obj_prev = 1e16
        stage_history: typing.List[dict[str, typing.Any]] = []
        for i in range(max_iter):
            optimizer.zero_grad()
            h_val = self.model.h_func(s)
            if h_val.item() < 0:
                self.vprint(f'Found h negative {h_val.item()} at iter {i}')
                return False, stage_history
            X_hat = self.model(self.X)
            score, W_adj = self._compute_score(X_hat, self.X)
            l1_reg = lambda1 * self.model.fc1_l1_reg()
            obj = mu * (score + l1_reg) + h_val
            penalty_total = torch.tensor(0.0, dtype=self.dtype, device=self.X.device)

            # Add custom penalties (computed on the induced adjacency matrix)
            if self.penalties:
                for p in self.penalties:
                    penalty_total = penalty_total + p.value_torch(W_adj)
                obj = obj + penalty_total

            obj.backward()
            optimizer.step()
            if lr_decay and (i+1) % 1000 == 0: #every 1000 iters reduce lr
                scheduler.step()
            if i % self.checkpoint == 0 or i == max_iter-1:
                with torch.no_grad():
                    X_hat_eval = self.model(self.X)
                    score_eval, W_adj_eval = self._compute_score(X_hat_eval, self.X)
                    h_eval = self.model.h_func(s)
                    l1_reg_eval = lambda1 * self.model.fc1_l1_reg()
                    penalty_eval = torch.tensor(0.0, dtype=self.dtype, device=self.X.device)
                    if self.penalties:
                        for p in self.penalties:
                            penalty_eval = penalty_eval + p.value_torch(W_adj_eval)
                    obj_new_t = mu * (score_eval + l1_reg_eval) + h_eval + penalty_eval
                    obj_new = float(obj_new_t.item())
                    iter_increment = self.checkpoint if (i + 1) % self.checkpoint == 0 else (i + 1) % self.checkpoint
                    self._global_iter += iter_increment
                    stage_history.append({
                        "iter": self._global_iter,
                        "mu": float(mu),
                        "score": float(score_eval.item()),
                        "score_name": self.loss_type,
                        "l1": float(l1_reg_eval.item()),
                        "h": float(h_eval.item()),
                        "penalty": float(penalty_eval.item()),
                        "obj": obj_new,
                        "mu_score": float(mu * score_eval.item()),
                        "mu_l1": float(mu * l1_reg_eval.item()),
                        "penalty_weighted": float(penalty_eval.item()),
                        "w_max": float(torch.max(torch.abs(W_adj_eval)).item()),
                        "w_nnz": int(torch.count_nonzero(W_adj_eval).item()),
                        "s": float(s),
                    })
                self.vprint(f"\nInner iteration {i}")
                self.vprint(f'\th(W(model)): {h_eval.item()}')
                self.vprint(f'\tscore(model): {obj_new}')
                if np.abs((obj_prev - obj_new) / obj_prev) <= tol:
                    if pbar is not None:
                        pbar.update(max_iter-i)
                    break
                obj_prev = obj_new
            if pbar is not None:
                pbar.update(1)
        return True, stage_history

    def fit(self, 
            X: typing.Union[torch.Tensor, np.ndarray],
            lambda1: float = .02, 
            lambda2: float = .005,
            T: int = 4, 
            mu_init: float = .1, 
            mu_factor: float = .1, 
            s: float = 1.0,
            warm_iter: int = 5e4, 
            max_iter: int = 8e4, 
            lr: float = .0002, 
            w_threshold: float = 0.3, 
            checkpoint: int = 1000,
        ) -> np.ndarray:
        r"""
        Runs the DAGMA algorithm and fits the model to the dataset.

        Parameters
        ----------
        X : typing.Union[torch.Tensor, np.ndarray]
            :math:`(n,d)` dataset.
        lambda1 : float, optional
            Coefficient of the L1 penalty, by default .02.
        lambda2 : float, optional
            Coefficient of the L2 penalty, by default .005.
        T : int, optional
            Number of DAGMA iterations, by default 4.
        mu_init : float, optional
            Initial value of :math:`\mu`, by default 0.1.
        mu_factor : float, optional
            Decay factor for :math:`\mu`, by default .1.
        s : float, optional
            Controls the domain of M-matrices, by default 1.0.
        warm_iter : int, optional
            Number of iterations for :py:meth:`~dagma.nonlinear.DagmaNonlinear.minimize` for :math:`t < T`, by default 5e4.
        max_iter : int, optional
            Number of iterations for :py:meth:`~dagma.nonlinear.DagmaNonlinear.minimize` for :math:`t = T`, by default 8e4.
        lr : float, optional
            Learning rate, by default .0002.
        w_threshold : float, optional
            Removes edges with weight value less than the given threshold, by default 0.3.
        checkpoint : int, optional
            If ``verbose`` is ``True``, then prints to stdout every ``checkpoint`` iterations, by default 1000.

        Returns
        -------
        np.ndarray
            Estimated DAG from data.
        
        
        .. important::

            If the output of :py:meth:`~dagma.nonlinear.DagmaNonlinear.fit` is not a DAG, then the user should try larger values of ``T`` (e.g., 6, 7, or 8) 
            before raising an issue in github.
        """
        torch.set_default_dtype(self.dtype)
        if type(X) == torch.Tensor:
            self.X = X.type(self.dtype)
        elif type(X) == np.ndarray:
            self.X = torch.from_numpy(X).type(self.dtype)
        else:
            ValueError("X should be numpy array or torch Tensor.")
        
        self.checkpoint = checkpoint
        self.loss_history = []
        self._global_iter = 0
        
        # Provide data and model context to custom penalties
        for p in self.penalties:
            p.set_data(X if isinstance(X, np.ndarray) else X.numpy())
            p.set_model(self.model)
        
        mu = mu_init
        if type(s) == list:
            if len(s) < T: 
                self.vprint(f"Length of s is {len(s)}, using last value in s for iteration t >= {len(s)}")
                s = s + (T - len(s)) * [s[-1]]
        elif type(s) in [int, float]:
            s = T * [s]
        else:
            ValueError("s should be a list, int, or float.") 
        with tqdm(total=(T-1)*warm_iter+max_iter) as pbar:
            for i in range(int(T)):
                self.vprint(f'\nDagma iter t={i+1} -- mu: {mu}', 30*'-')
                success, s_cur = False, s[i]
                inner_iter = int(max_iter) if i == T - 1 else int(warm_iter)
                model_copy = copy.deepcopy(self.model)
                lr_decay = False
                while success is False:
                    success, stage_history = self.minimize(inner_iter, lr, lambda1, lambda2, mu, s_cur, 
                                        lr_decay, pbar=pbar)
                    if success is False:
                        self.model.load_state_dict(model_copy.state_dict().copy())
                        lr *= 0.5 
                        lr_decay = True
                        if lr < 1e-10:
                            break # lr is too small
                        s_cur = 1
                for rec in stage_history:
                    rec["outer_step"] = i + 1
                    rec["inner_budget"] = inner_iter
                self.loss_history.extend(stage_history)
                mu *= mu_factor
        W_est = self.model.fc1_to_adj()
        W_est[np.abs(W_est) < w_threshold] = 0
        return W_est


def test():
    from timeit import default_timer as timer
    from . import utils
    
    utils.set_random_seed(1)
    torch.manual_seed(1)
    
    n, d, s0, graph_type, sem_type = 1000, 20, 20, 'ER', 'mlp'
    B_true = utils.simulate_dag(d, s0, graph_type)
    X = utils.simulate_nonlinear_sem(B_true, n, sem_type)

    eq_model = DagmaMLP(dims=[d, 10, 1], bias=True)
    model = DagmaNonlinear(eq_model)
    W_est = model.fit(X, lambda1=0.02, lambda2=0.005)
    acc = utils.count_accuracy(B_true, W_est != 0)
    print(acc)
    
    
if __name__ == '__main__':
    test()
