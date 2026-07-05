from __future__ import annotations

import itertools

import swyft
import torch
import torch.nn as nn

from dark_siren_sbi.config import COSMO_PARAM_NAMES, NetworkConfig, RunConfig, inferred_param_names


def build_compression_layers(first_hidden_dim, n_layers, width_ratio, dropout_rate, output_dim):
    """Generalizes hparam_optim.py's make_network MLP-building loop.

    The max(output_dim * 4, ...) floor keeps layer widths from collapsing
    below a usable size for aggressive (small) width_ratio configs.
    """
    layers = [nn.LazyLinear(first_hidden_dim), nn.ReLU()]
    if dropout_rate > 0:
        layers.append(nn.Dropout(dropout_rate))

    dim = first_hidden_dim
    for _ in range(n_layers - 1):
        dim = max(output_dim * 4, int(dim * width_ratio))
        layers += [nn.LazyLinear(dim), nn.ReLU()]
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))

    layers.append(nn.LazyLinear(output_dim))
    return nn.Sequential(*layers)


class DarkSirenNetwork(swyft.AdamWReduceLROnPlateau, swyft.SwyftModule):
    """Unified replacement for the notebook's Network_Ntot / Network_Ntot_Shape.

    Two independent config knobs control the architecture:
    - analysis_mode selects which graph nodes feed forward(): "ntot" uses A['Ntot'] only;
      "ntot_shape" concatenates the flattened 2D (dL, sigma_dL/dL) joint soft histogram
      with A['Ntot'] -- flatten + normalize + MLP on the (n_bins * n_frac_bins + 1)-dim vector.
    - feature_mode selects how the compressed features feed the two LogRatioEstimators:
      "split" reshapes them into num_feat_param features per parameter before concatenating
      per marginal (mirrors Network_Ntot); "shared" feeds the same compressed vector to both
      estimators directly (mirrors Network_Ntot_Shape). Either feature_mode can be combined
      with either analysis_mode.

    The parameter set itself is dynamic: param_names is exactly the cosmo names plus
    whichever astro names have a non-null prior in config.astro (see
    config.inferred_param_names). With only Omega_m/H0 inferred, num_params == 2 and
    marginals == ((0, 1),), reproducing this project's original 2-parameter behavior
    exactly; when astro parameters are also inferred, all pairwise 2D marginals are
    added automatically.
    """

    def __init__(self, net_config: NetworkConfig, n_bins: int, n_frac_bins: int, param_names: list):
        super().__init__()
        if net_config.analysis_mode not in ("ntot", "ntot_shape"):
            raise ValueError(f"Unsupported analysis_mode: {net_config.analysis_mode!r}")
        if net_config.feature_mode not in ("shared", "split"):
            raise ValueError(f"Unsupported feature_mode: {net_config.feature_mode!r}")
        self.analysis_mode = net_config.analysis_mode
        self.feature_mode = net_config.feature_mode
        self.histogram_key = "soft_histogram_2d" if self.analysis_mode == "ntot_shape" else None
        self.learning_rate = net_config.lr
        self._weight_decay = net_config.weight_decay
        self.param_names = list(param_names)
        self.num_params = len(self.param_names)
        self.n_frac_bins = n_frac_bins
        self.n_bins = n_bins
        # Whether any inferred parameter comes from the "astro" graph node, i.e. whether
        # forward() needs to concatenate B["astro"] onto B["z"] before passing it on.
        self.has_astro = any(name not in COSMO_PARAM_NAMES for name in self.param_names)
        self.marginals = list(itertools.combinations(range(self.num_params), 2))

        if self.analysis_mode == "ntot_shape":
            norm_size = n_bins * n_frac_bins + 1
        else:  # ntot
            norm_size = 1
        self.norm = swyft.networks.OnlineStandardizingLayer(torch.Size([norm_size]), epsilon=1e-20)

        if self.feature_mode == "split":
            self.num_feat_param = net_config.num_feat_param
            output_dim = self.num_params * self.num_feat_param
        else:  # shared
            output_dim = net_config.num_features

        self.sequential = build_compression_layers(
            net_config.first_hidden_dim,
            net_config.n_layers,
            net_config.width_ratio,
            net_config.dropout_rate,
            output_dim,
        )

        # LogRatioEstimator_Ndim expects one varname list per marginal (not a flat list).
        ndim_varnames = [[self.param_names[i], self.param_names[j]] for i, j in self.marginals]

        if self.feature_mode == "split":
            self.logratios1 = swyft.LogRatioEstimator_1dim(
                num_features=self.num_feat_param,
                num_params=self.num_params,
                varnames=self.param_names,
                num_blocks=net_config.num_blocks,
            )
            self.logratios2 = swyft.LogRatioEstimator_Ndim(
                num_features=2 * self.num_feat_param,
                marginals=self.marginals,
                varnames=ndim_varnames,
                num_blocks=net_config.num_blocks,
            )
        else:  # shared
            self.logratios1 = swyft.LogRatioEstimator_1dim(
                num_features=net_config.num_features,
                num_params=self.num_params,
                varnames=self.param_names,
                num_blocks=net_config.num_blocks,
            )
            self.logratios2 = swyft.LogRatioEstimator_Ndim(
                num_features=net_config.num_features,
                marginals=self.marginals,
                varnames=ndim_varnames,
                num_blocks=net_config.num_blocks,
            )

    def configure_optimizers(self):
        # The swyft.AdamWReduceLROnPlateau default ignores weight_decay entirely, so this
        # override is needed for network.weight_decay in the config to have any effect.
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.learning_rate, weight_decay=self._weight_decay
        )
        lr_scheduler = {
            "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=3),
            "monitor": "val_loss",
        }
        return dict(optimizer=optimizer, lr_scheduler=lr_scheduler)

    def forward(self, A, B):
        if self.analysis_mode == "ntot":
            s = A["Ntot"].unsqueeze(1).float()
            s = self.norm(s)
        else:  # ntot_shape: flattened 2D (dL, sigma_dL/dL) histogram + Ntot
            hist = A[self.histogram_key].float().flatten(start_dim=1)
            s = torch.cat([hist, A["Ntot"].unsqueeze(1).float()], dim=1)
            s = self.norm(s)
            if self.training:
                self.norm._mean = self.norm._mean.detach()
                self.norm._M2 = self.norm._M2.detach()
        s = self.sequential(s)

        z = torch.cat([B["z"], B["astro"]], dim=-1) if self.has_astro else B["z"]

        if self.feature_mode == "split":
            s1 = s.reshape(-1, self.num_params, self.num_feat_param)
            s2 = torch.stack(
                [torch.cat([s1[:, i, :], s1[:, j, :]], dim=-1) for i, j in self.marginals], dim=1
            )
            logratios1 = self.logratios1(s1, z)
            logratios2 = self.logratios2(s2, z)
        else:  # shared
            logratios1 = self.logratios1(s, z)
            logratios2 = self.logratios2(s, z)
        return logratios1, logratios2


def build_network(config: RunConfig) -> DarkSirenNetwork:
    return DarkSirenNetwork(
        config.network,
        config.histogram.n_bins,
        config.histogram.n_frac_bins,
        inferred_param_names(config),
    )


def load_network_from_checkpoint(config: RunConfig, checkpoint_path) -> DarkSirenNetwork:
    # DarkSirenNetwork doesn't call self.save_hyperparameters() (net_config isn't a plain
    # picklable primitive), so the constructor args must be passed explicitly here.
    return DarkSirenNetwork.load_from_checkpoint(
        str(checkpoint_path),
        net_config=config.network,
        n_bins=config.histogram.n_bins,
        n_frac_bins=config.histogram.n_frac_bins,
        param_names=inferred_param_names(config),
    )
