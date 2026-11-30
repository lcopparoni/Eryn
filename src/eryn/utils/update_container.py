import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import cholesky
import corner

# -*- coding: utf-8 -*-

ADAPTER_REGISTRY = {}


def register_adapter(*move_names):
    """Register an adapter class for one or more sampler move class names.

    Once decorated, ``Update_container`` discovers and drives the adapter
    automatically for any matching move in ``sampler.moves`` - no changes
    to ``Update_container`` are needed to wire up a new adapter.
    """

    def deco(cls):
        for name in move_names:
            ADAPTER_REGISTRY[name] = cls
        return cls

    return deco


def _gamma_step(updater, move):
    """Shared gamma adaptation of ``DERescale`` / ``DESnookerRescale``
    (cold chain acceptance since the last call)."""
    if updater.time > 0:
        mean_af = np.mean(
            (move.accepted[0] - updater.previously_accepted)
            / (move.num_proposals - updater.previous_iter)
        )
        step = 1.0
        if np.isnan(mean_af):
            pass
        elif mean_af > 0.31:
            if updater.scale < 2.0:
                step = 1.1
        elif mean_af < 0.2:
            if updater.scale > 0.20:
                step = 0.9
        else:
            step = np.sqrt(mean_af / updater.target_acceptance)
        updater.scale *= step
        for key in move.gamma0.keys():
            move.gamma0[key] *= step
        if updater.verbose:
            print(f"[{type(move).__name__}] acceptance {mean_af:.3f}, gamma scale {updater.scale:.3f}")
    updater.previously_accepted = move.accepted[0].copy()
    updater.previous_iter = move.num_proposals


@register_adapter("MHDEMove")
class MHDERescale(object):
    """Updater of :class:`MHDEMove`: gamma adaptation as ``DERescale`` and
    refresh of the per-temperature archives with the samples of every
    temperature given by ``Update_container`` (``needs_all_temps``).

    Args:
        target_acceptance (float, optional): (default: ``0.234``)
        update_archive (bool, optional): Refresh the archive at every call.
            (default: ``True``)
        archive_window (int, optional): During the adaptation, build the archive
            from the last ``archive_window`` iterations only (rolling archive).
            ``None`` uses the chain cut of ``Update_container`` (last 20% of the
            run). At the end of the adaptation (``stop_update``) the archive is
            refreshed once more with that cut and then stays fixed.
            (default: ``None``)
        verbose (bool, optional): (default: ``False``)

    """

    default_update_interval = 50
    needs_chain = True
    needs_all_temps = True

    def __init__(self, target_acceptance=0.234, update_archive=True, archive_window=None, verbose=False):
        self.target_acceptance = target_acceptance
        self.update_archive = update_archive
        if archive_window is not None and int(archive_window) < 1:
            raise ValueError(f"archive_window must be a positive number of iterations, got {archive_window}")
        self.archive_window = None if archive_window is None else int(archive_window)
        self.verbose = verbose
        self.time = 0
        self.scale = 1.0
        self.previously_accepted = 0
        self.previous_iter = 0

    def __call__(self, move, chain):
        _gamma_step(self, move)
        if self.update_archive and chain is not None:
            for name in move.gamma0.keys():
                if name in chain:
                    # chain[name]: (ntemps, n, ndim), one archive per temperature
                    move.set_archive(name, chain[name])
            if self.verbose:
                for name in move.archive:
                    print(f"[MHDEMove] {name}: archive per mode {move.archive_counts(name)}")
        self.time += 1

    def get_state(self, move):
        return {"scale": self.scale, "gamma0": dict(move.gamma0), "archive": dict(move.archive)}

    def set_state(self, move, state):
        move.gamma0.update(state["gamma0"])
        move.archive.update(state.get("archive", dict()))
        self.scale = state["scale"]



@register_adapter("MHDESnookerMove")
class MHDESnookerRescale(object):
    """Updater of :class:`MHDESnookerMove`: gamma adaptation as
    ``DESnookerRescale`` and refresh of the per-temperature archives with the
    samples of every temperature given by ``Update_container``
    (``needs_all_temps``). The per-mode scales of the move are recomputed from
    the new archive.

    Args:
        target_acceptance (float, optional): (default: ``0.30``)
        update_archive (bool, optional): Refresh the archive at every call.
            (default: ``True``)
        verbose (bool, optional): (default: ``False``)

    """

    default_update_interval = 50
    needs_chain = True
    needs_all_temps = True

    def __init__(self, target_acceptance=0.30, update_archive=True, verbose=False):
        self.target_acceptance = target_acceptance
        self.update_archive = update_archive
        self.verbose = verbose
        self.time = 0
        self.scale = 1.0
        self.previously_accepted = 0
        self.previous_iter = 0

    def __call__(self, move, chain):
        _gamma_step(self, move)
        if self.update_archive and chain is not None:
            for name in move.gamma0.keys():
                if name in chain:
                    # chain[name]: (ntemps, n, ndim), one archive per temperature
                    move.set_archive(name, chain[name])
            if self.verbose:
                for name in move.archive:
                    print(f"[MHDESnookerMove] {name}: archive per mode {move.archive_counts(name)}")
        self.time += 1

    def get_state(self, move):
        return {"scale": self.scale, "gamma0": dict(move.gamma0), "archive": dict(move.archive)}

    def set_state(self, move, state):
        move.gamma0.update(state["gamma0"])
        move.archive.update(state.get("archive", dict()))
        move.mode_scale.clear()
        self.scale = state["scale"]


@register_adapter("MALAMove")
class MALARescale(object):
    """Adaptive updater for :class:`MALAMove`, compatible with
    ``Update_container``'s per-move updater dispatch (same call
    convention as ``AdjustAMProposalScale`` / ``DESnookerRescale``:
    ``__call__(self, move, chain)``).

    Adapts the MALA step size ``epsilon`` towards ``target_acceptance``
    (0.574 is optimal for MALA, Roberts & Rosenthal 1998) using a
    Robbins-Monro schedule, and periodically refreshes the metric
    (mass matrix) from the current chain when the move uses a
    constant metric.
    """

    default_update_interval = 1 
    needs_chain = True

    def __init__(
        self,
        target_acceptance=0.574,
        window=100,
        cov_update=50,
        cov_update_scale=1.1,
        cov_function = np.cov,
        verbose=False,
    ):
        self.target_acceptance = target_acceptance
        self.window = window
        self.cov_update = cov_update
        self.cov_update_scale = cov_update_scale
        self.verbose = verbose
        self.cov_fn = cov_function

        self.time = 0
        self.last_cov_update = 0

    def __call__(self, move, chain=None):
        iteration = move.num_proposals

        # --- step size adaptation ---
        alpha = move.alpha
        if alpha.size > 0:
            window = min(self.window, alpha.size)
            alpha_cond = np.mean(np.exp(np.clip(alpha[-window:], -1e300, 0.0)))

            for name, eps in move.epsilon.items():
                delta_h = min(0.001 * eps, 1.0 / max(iteration, 1))
                if alpha_cond > self.target_acceptance:
                    move.epsilon[name] = eps + delta_h
                else:
                    move.epsilon[name] = eps - delta_h

                if self.verbose:
                    print(
                        f"[MALARescale] {name}: alpha={alpha_cond:.3f} "
                        f"eps={move.epsilon[name]:.5g}"
                    )

        # --- metric (mass matrix) refresh, only meaningful for constant_metric ---
        if (
            move.constant_metric
            and chain is not None
            and (iteration - self.last_cov_update) > self.cov_update
        ):
            for name in move.grad_function.keys():
                if name not in chain:
                    continue
                metric = self.cov_fn(chain[name], rowvar=False)
                move.metric[name] = metric
                move.L[name] = cholesky((metric + metric.T) / 2, lower=True)

            self.last_cov_update = iteration
            self.cov_update *= self.cov_update_scale

        self.time += 1

    def get_state(self, move):
        state = {"epsilon": dict(move.epsilon)}
        # the fixed metric is adapted from the chain, store it to resume
        if move.constant_metric:
            state["metric"] = {name: np.asarray(m) for name, m in move.metric.items()}
        return state

    def set_state(self, move, state):
        move.epsilon.update(state["epsilon"])
        # move.num_proposals restarts at 0 on resume, so the counter must too
        self.last_cov_update = 0
        if move.constant_metric:
            # .get keeps older move files (without metric) loadable
            for name, metric in state.get("metric", {}).items():
                move.metric[name] = metric
                move.L[name] = cholesky((metric + metric.T) / 2, lower=True)


@register_adapter("FisherMove")
class FisherRescale(object):

    """Docstring for FisherRescale. """

    default_update_interval = 50
    needs_chain = False

    def __init__(
            self,
            target_acceptance = 0.234,
            fisher_matrix_function = None,
            recompute_fisher = False,
            verbose = False
            ):

        """Adjusted scale for Fisher proposal based on cold chain acceptance rate,
        if the method is provided  can also recompute the fisher

        """
        self.target_acceptance = target_acceptance
        self.verbose = verbose

        self.time = 0
        self.log_change = 0.0

        self.previously_accepted = 0
        self.previous_iter =  0
        """
        if fisher_matrix_function is None:
            self.recompute_fisher = False
        else:
            self.recompute_fisher = recompute_fisher
            self.fisher_matrix_function = fisher_matrix_function
        """
    def __call__(self, move, x0 = None):

        mean_af = 0.0
        if self.time > 0:
            # cold chain -> 0
            mean_af = np.mean(
                (move.accepted[0] - self.previously_accepted)
                / (move.num_proposals - self.previous_iter)
                )

            if not np.isnan(mean_af):
                scale = 1./np.sqrt(self.time) * (mean_af - self.target_acceptance)
                self.log_change += scale
                for p in list(move.all_proposal.keys()):
                    move.all_proposal[p].svd *= np.exp(scale)
                    move.all_proposal[p].scale *= np.exp(2*scale)

            #TODO add recompute the fisher

        self.previously_accepted = move.accepted[0].copy()
        self.previous_iter = move.num_proposals
        self.time += 1

    def get_state(self, move):
        return {"log_change": self.log_change}

    def set_state(self, move, state):
        log_scale = state["log_change"]
        for p in list(move.all_proposal.keys()):
            move.all_proposal[p].scale *= np.exp(2 * log_scale)
            move.all_proposal[p].svd *= np.exp(log_scale)
        self.log_change = log_scale


@register_adapter("DEMove")
class DERescale(object):

    default_update_interval = 50
    needs_chain = False

    def __init__(
            self,
            target_acceptance = 0.234,
            verbose=False,
            ):

        """Adjusted scale for Fisher proposal based on cold chain acceptance rate,
        if the method is provided  can also recompute the fisher

        """
        self.target_acceptance = target_acceptance
        self.verbose = verbose

        self.time = 0
        self.scale = 1.0
        self.previously_accepted = 0
        self.previous_iter =  0
    def __call__(self, move):

        mean_af = 0.0
        if self.time > 0:
            # cold chain -> 0
            mean_af = np.mean(
                (move.accepted[0] - self.previously_accepted)
                / (move.num_proposals - self.previous_iter)
                )
            # one multiplicative step shared by all branches, so that
            # self.scale tracks the actual gamma multiplier
            step = 1.0
            if np.isnan(mean_af):
                pass
            elif mean_af > 0.31:
                if self.scale < 2.0:
                    step = 1.1
            elif mean_af < 0.2:
                if self.scale > 0.20:
                    step = 0.9
            else:
                step = np.sqrt(mean_af / self.target_acceptance)
            self.scale *= step
            for key in move.gamma0.keys():
                move.gamma0[key] *= step
        self.previously_accepted = move.accepted[0].copy()
        self.previous_iter = move.num_proposals
        self.time += 1

    def get_state(self, move):
        return {"scale": self.scale, "gamma0": dict(move.gamma0)}

    def set_state(self, move, state):
        if "gamma0" in state:
            move.gamma0.update(state["gamma0"])
        else:
            # old dumps: only the multiplier is stored
            for key in move.gamma0.keys():
                move.gamma0[key] *= state["scale"]
        self.scale = state["scale"]


@register_adapter("DESnookerMove")
class DESnookerRescale(object):

    default_update_interval = 50
    needs_chain = True

    def __init__(
            self,
            target_acceptance = 0.30,
            verbose=False,
            cov_function = dict(),# only updates when cov function is given
            update_scales = dict()

            ):

        """Adjust gamma of the DE snooker move based on the cold chain acceptance rate.

        Every 5 updates, the per-parameter ``move.scale`` of the branches listed in
        ``update_scales`` is refreshed with the standard deviations of the chain,
        computed with ``cov_function[branch]`` (default ``np.cov``).

        """
        self.target_acceptance = target_acceptance
        self.update_scales = dict(update_scales)
        self.cov_function = dict()
        for key in self.update_scales.keys():
            self.cov_function[key] = cov_function.get(key,np.cov)

        self.verbose = verbose
        self.scale = 1.0
        self.time = 0

        self.previously_accepted = 0
        self.previous_iter =  0
    def __call__(self, move, chain):

        mean_af = 0.0
        if self.time > 0:
            # cold chain -> 0
            mean_af = np.mean(
                (move.accepted[0] - self.previously_accepted)
                / (move.num_proposals - self.previous_iter)
                )
            # one multiplicative step shared by all branches, so that
            # self.scale tracks the actual gamma multiplier
            step = 1.0
            if np.isnan(mean_af):
                pass
            elif mean_af > 0.31:
                if self.scale < 2.0:
                    step = 1.1
            elif mean_af < 0.2:
                if self.scale > 0.20:
                    step = 0.9
            else:
                step = np.sqrt(mean_af / self.target_acceptance)
            self.scale *= step
            for key in move.gamma0.keys():
                move.gamma0[key] *= step


            if self.time % 5 == 0:
                for key, cov_function in self.cov_function.items():
                    self.update_scales[key] = np.sqrt(np.diag(cov_function(chain[key], rowvar = False)))
                    move.scale[key] = self.update_scales[key]


        self.previously_accepted = move.accepted[0].copy()
        self.previous_iter = move.num_proposals
        self.time += 1

    def get_state(self, move):
        return {"scale": self.scale, "gamma0": dict(move.gamma0), "move_scale": dict(move.scale)}

    def set_state(self, move, state):
        if "gamma0" in state:
            move.gamma0.update(state["gamma0"])
        else:
            # old dumps: only the multiplier is stored
            for key in move.gamma0.keys():
                move.gamma0[key] *= state["scale"]
        if "move_scale" in state:
            move.scale.update(state["move_scale"])
            for key in self.update_scales.keys():
                self.update_scales[key] = move.scale[key]
        self.scale = state["scale"]


@register_adapter("SCAMMove")
class AdjustAMProposalScale(object):

    default_update_interval = 50
    needs_chain = True

    def __init__(
        self,
        cov_function = np.cov,
        target_acceptance=0.234,
        recompute_cov = True,
        verbose=False,
    ):
        """Adjusted scale for stretch proposal based on cold chain acceptance rate"""
        self.target_acceptance = target_acceptance
        self.verbose = verbose
        self.cov_function = cov_function
        self.recompute_cov = recompute_cov

        self.time = 0

        self.previously_accepted = 0
        self.previous_iter =  0
    def __call__(self, move, chain):

        mean_af = 0.0
        if self.time > 0:
            # cold chain -> 0
            mean_af = np.mean(
                (move.accepted[0] - self.previously_accepted)
                / (move.num_proposals - self.previous_iter)
                )
            #TODO make this cleaner
            if np.isnan(mean_af):
                mean_af = 0.0
            if not np.isnan(mean_af):
                if self.recompute_cov and mean_af > self.target_acceptance:
                    for p in list(move.cov.keys()):
                        cov_new = self.cov_function(chain[p], rowvar=False)
                        try:
                            U, S, V = np.linalg.svd(cov_new)
                            move.svd[p] = (U, S, V)
                            move.cov[p] = cov_new
                        except Exception as e:
                            print("WARNING: ", e, "unable to update covariance matrix for branch ", p )
                else:
                    # below target (or covariance frozen): Robbins-Monro rescaling
                    scale = 1./np.sqrt(self.time) * (mean_af - self.target_acceptance)
                    for p in list(move.cov.keys()):

                        U, S, v = move.svd[p]
                        S *= np.exp(2*scale)
                        move.svd[p] = (U, S,v)
                        move.cov[p] *= np.exp(2*scale)


        self.previously_accepted = move.accepted[0].copy()
        self.previous_iter = move.num_proposals
        self.time += 1

    def get_state(self, move):
        return {p: move.cov[p] for p in move.cov.keys()}

    def set_state(self, move, state):
        for p, cov in state.items():
            move.cov[p] = cov
            move.svd[p] = np.linalg.svd(cov)


@register_adapter("StretchMove")
class Stretch_Update(object):

    default_update_interval = 100000
    needs_chain = False

    def __init__(
        self,
        target_acceptance=0.22,
        supression_factor=0.1,
        max_change=0.15,
        a_max = 3.0,
        a_min = 1.5,
        verbose=False,
    ):
        """
            Reimplementation of the default version in eryn

        Adjusted scale for stretch proposal based on cold chain acceptance rate"""
        self.target_acceptance = target_acceptance
        self.verbose = verbose
        self.max_change, self.supression_factor = max_change, supression_factor

        self.time = 0
        self.a_min = a_min
        self.a_max = a_max
        self.previously_accepted = 0
        self.previous_iter =  0
    def __call__(self, move):

        mean_af = 0.0
        change = 1.0
        if self.time > 0:
            # cold chain -> 0
            mean_af = np.mean(
                (move.accepted[0] - self.previously_accepted)
                / (move.num_proposals - self.previous_iter)
            )

            if mean_af > self.target_acceptance:
                factor = self.supression_factor * (mean_af / self.target_acceptance)
                if factor > self.max_change:
                    factor = self.max_change
                change = 1 + self.supression_factor * factor

            else:
                factor = self.supression_factor * (self.target_acceptance / mean_af)
                if factor > self.max_change:
                    factor = self.max_change
                change = 1 - factor


            if np.isnan(change):
                pass
            else:
                new_a = move.a * change
                if new_a > self.a_min and new_a < self.a_max:
                    move.a = new_a


        self.previously_accepted = move.accepted[0].copy()
        self.previous_iter = move.num_proposals
        self.time += 1

    def get_state(self, move):
        return {"a": move.a}

    def set_state(self, move, state):
        move.a = state["a"]


def _iter_moves(moves, prefix=()):
    """Recursively walk a sampler move list, descending into any move that
    exposes a ``.moves`` attribute (e.g. ``CombineMove``), so adapter
    discovery does not need to special-case container move types by name.

    Yields ``(inds, move)`` where ``inds`` is an int for a top-level move
    or a tuple of ints for a move nested inside container move(s).
    """
    for i, mv in enumerate(moves):
        inds = prefix + (i,)
        sub_moves = getattr(mv, "moves", None)
        if sub_moves is not None:
            yield from _iter_moves(sub_moves, inds)
        else:
            yield (inds[0] if len(inds) == 1 else inds), mv


def _resolve_move(sampler_moves, inds):
    """Inverse of ``_iter_moves``: fetch the move object for an ``inds`` key."""
    if isinstance(inds, tuple):
        mv = sampler_moves[inds[0]]
        for j in inds[1:]:
            mv = mv.moves[j]
        return mv
    return sampler_moves[inds]


class Update_container(object):

    """Sampler update wrapper.

    Drives every registered adapter (see ``register_adapter``) found among
    ``sampler.moves`` without needing to know about specific adapter or move
    types - adding a new adapter class elsewhere in this module is enough
    for it to be picked up here automatically.
    """

    def __init__(self,
                 sampler,
                 updater_kwargs = None,
                 update_intervals = None,
                 plot_iteration = 250,
                 backend_dir  = None,
                 acc_rate_step = 25,
                 plot_kwargs  = None,
                 stop_update = int(3e4),
                 dump_interval = 50,
                 ):
        """
        :sampler: the eryn sampler this container will be called on
        :updater_kwargs: dict of {move_class_name: kwargs} passed to that
            move's registered adapter constructor
        :update_intervals: dict of {move_class_name: interval} overriding
            the adapter's ``default_update_interval``
        :plot_iteration: outputs a corner plot every x steps
        :acc_rate_step: how often to log the acceptance rate
        :dump_interval: how often to dump adapter state to disk
        :stop_update: end update procedure after given steps
        """
        self._plot_iteration = plot_iteration
        self._acc_rate_step = acc_rate_step
        self._stop_update = stop_update
        self._final_archive_done = False
        self._dump_interval = dump_interval
        self.plot_kwargs = plot_kwargs if plot_kwargs is not None else dict()
        updater_kwargs = updater_kwargs if updater_kwargs is not None else dict()
        update_intervals = update_intervals if update_intervals is not None else dict()

        if backend_dir is None:
            print("HEY NO MOVE BACKEND, setting it as move_backend")
            self.backend_dir = "MCMC_raw"
        else:
            self.backend_dir = backend_dir

        # discover and instantiate an adapter for every move with a
        # registered adapter class, at any nesting depth
        self.updaters = {}
        self.update_intervals = {}
        for inds, mv in _iter_moves(sampler.moves):
            move_name = mv.__class__.__name__
            adapter_cls = ADAPTER_REGISTRY.get(move_name)
            if adapter_cls is None:
                continue
            self.updaters[inds] = adapter_cls(**updater_kwargs.get(move_name, {}))
            self.update_intervals[inds] = update_intervals.get(
                move_name, adapter_cls.default_update_interval
            )

    def _dump_move_info(self, sampler):
        output = {}
        for inds, updater in self.updaters.items():
            move = _resolve_move(sampler.moves, inds)
            output[inds] = updater.get_state(move)
        np.save(self.backend_dir + "/moves", output)

    def _load_move_info(self, sampler):
        output = np.load(self.backend_dir + "/moves.npy", allow_pickle=True).item()
        for inds, updater in self.updaters.items():
            if inds not in output:
                continue
            move = _resolve_move(sampler.moves, inds)
            updater.set_state(move, output[inds])

    @staticmethod
    def _build_chain(samp, discard):
        samples = samp.get_chain(discard=discard)
        return {
            p: samples[p][:, 0, :, 0].reshape(-1, samp.ndims[p])
            for p in samp.branch_names
        }

    @staticmethod
    def _build_chain_all_temps(samp, discard):
        """Samples of every temperature, ``{name: (ntemps, n, ndim)}``."""
        samples = samp.get_chain(discard=discard)
        out = {}
        for p in samp.branch_names:
            x = samples[p][:, :, :, 0]  # (nsteps, ntemps, nwalkers, ndim)
            out[p] = x.transpose(1, 0, 2, 3).reshape(x.shape[1], -1, samp.ndims[p])
        return out

    def _final_archive_refresh(self, samp, discard):
        """Last archive refresh of the updaters with a rolling ``archive_window``,
        with the standard chain cut ``discard``."""
        rolling = [(inds, updater) for inds, updater in self.updaters.items()
                   if getattr(updater, "archive_window", None) is not None
                   and getattr(updater, "update_archive", False)]
        if not rolling:
            return
        chain_all_temps = self._build_chain_all_temps(samp, discard)
        for inds, updater in rolling:
            move = _resolve_move(samp.moves, inds)
            for name in move.gamma0.keys():
                if name in chain_all_temps:
                    move.set_archive(name, chain_all_temps[name])
            if getattr(updater, "verbose", False):
                for name in move.archive:
                    print(f"[{type(move).__name__}] {name}: final archive (discard {discard}) "
                          f"per mode {move.archive_counts(name)}")

    def _write_acc_rate(self, samp, current_it):
        acc_rates_txt = [f"{np.mean(mv.acceptance_fraction[0]):.5f}" for mv in samp.moves]
        swaps_rate = "\t".join([f"{x:.5f}" for x in samp.swap_acceptance_fraction[:3]])
        with open(self.backend_dir + "/acc_rate.txt", "a") as f0:
            f0.write(f"{current_it}\t" + "\t".join(acc_rates_txt) + "\t" + swaps_rate + "\n")

    def _make_corner_plots(self, samp, discard):
        samples = samp.get_chain(discard=discard)
        logl = samp.get_log_like(discard=discard)[:, 0].flatten()
        for p in samp.branch_names:
            chain = np.hstack((samples[p][:, 0].reshape(-1, samp.ndims[p]), logl[:, None]))
            corner_kwargs = self.plot_kwargs.get(p, dict())
            fig = corner.corner(
                    chain,
                     bins = 30,
                     plot_datapoints = False,
                     levels = [0.39346934, 0.86466472, 0.988891  ],
                     label_kwargs = {"size": 28},
                     **corner_kwargs
                     )
            fig.suptitle(self.backend_dir + f"/corner_branch_{p}.png", size = 25)

            fig.savefig(self.backend_dir + f"/corner_branch_{p}.png", bbox_inches = "tight")
            plt.close()

    def __call__(self, i, last, samp):
        current_it = samp.iteration
        discard = int(samp.iteration * 0.8)

        # Print the current acceptance rate
        if (current_it > self._acc_rate_step) and (current_it % self._acc_rate_step == 0):
            self._write_acc_rate(samp, current_it)

        if current_it < self._stop_update:
            due_updaters = [
                (inds, updater)
                for inds, updater in self.updaters.items()
                if current_it > self.update_intervals[inds]
                and current_it % self.update_intervals[inds] == 0
            ]

            chain = None
            chain_all_temps = {}  # discard -> samples of every temperature
            if any(updater.needs_chain and not getattr(updater, "needs_all_temps", False)
                   for _, updater in due_updaters):
                chain = self._build_chain(samp, discard)

            for inds, updater in due_updaters:
                move = _resolve_move(samp.moves, inds)
                if getattr(updater, "needs_all_temps", False):
                    # rolling archive: only the last archive_window iterations
                    window = getattr(updater, "archive_window", None)
                    d = discard if window is None else max(0, current_it - window)
                    if d not in chain_all_temps:
                        chain_all_temps[d] = self._build_chain_all_temps(samp, d)
                    updater(move, chain_all_temps[d])
                elif updater.needs_chain:
                    updater(move, chain)
                else:
                    updater(move)
        elif not self._final_archive_done:
            # end of the adaptation: rolling archives go back to the standard chain
            # cut once, then stay fixed (gamma is no longer adapted)
            self._final_archive_refresh(samp, discard)
            self._final_archive_done = True

        if (current_it > 1) and (current_it % self._dump_interval == 0):
            self._dump_move_info(samp)

        # plot the corner
        if (current_it % self._plot_iteration == 0) and (current_it > 0):
            self._make_corner_plots(samp, discard)
