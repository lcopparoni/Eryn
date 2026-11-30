# -*- coding: utf-8 -*-
import numpy as np
from functools import lru_cache
from itertools import permutations

from eryn.moves.red_blue import RedBlueMove
from .mh import MHMove
from .DE import _ModeArchive
import copy

__all__ = ["DESnookerMove", "MHDESnookerMove"]



@lru_cache(maxsize=1)
def _get_noindiagonal_triplets(n: int) -> np.ndarray:
    """All (i, j, k) where i, j, k in [0, n) and all different."""
    idx = np.array(list(permutations(range(n), 3)))
    return idx

class DESnookerMove(RedBlueMove):

    """A RedBlueMove step with a Differential Evolution Snooker Move on the 
    Emcee code
    or bilby code 

    Args:
        gamma (dict): scale for the DE component
        sigma0 (float) jittering of the gammas
        modehopping (float=0.0) : probability of modehopping jump (gamma = 1.0)

    Raises:
        ValueError: If the proposal dimensions are invalid or if any of any of
            the other arguments are inconsistent.



    """

    def __init__(
                self,
                gamma_all = dict(),
                scale_all = dict(),
                sigma = 1e-5,
                factor = 100.0,
                method = "emcee",
                **kwargs
                ):
        names =  list(gamma_all.keys())
        self.gamma0 = dict()
        self.scale = dict()
        self.modehopping = dict()
        self.sigma = sigma
        self.log_factor = np.log(factor)
        if method == "emcee":
            self.get_factor = self._get_factor_emcee
        elif method == "bilby":
            self.get_factor = self._get_factor_bilby
        else:
            raise ValueError(f"method {method} is not available, only bilby and emcee are available")
        for name in names:
            # Parse the proposal type.
            self.gamma0[name] = gamma_all[name]
            self.scale[name] = scale_all.get(name, 1)
       
        #kwargs["n_splits"]  = kwargs.get("n_splits", 4)
      
        RedBlueMove.__init__(self, **kwargs) 


    def _get_factor_emcee(self, ntemps, Ns, rng):
        return 1 + self.sigma * rng.randn(ntemps,Ns,1, 1)

    def _get_factor_bilby(self, ntemps, Ns, rng):
        scale0 = rng.randn(ntemps,Ns,1, 1)
        rescale = rng.uniform(-1.0,1.0, size = (ntemps,Ns,1, 1))* self.log_factor
        return scale0 * np.exp(rescale)
        # add a factorscale 

    def get_proposal(self, s_all, c_all, random, gibbs_ndim=None, **kwargs):
        """Generate DE snooker proposal

        Args:
            s_all (dict): Keys are ``branch_names`` and values are coordinates
                for which a proposal is to be generated.
            c_all (dict): Keys are ``branch_names`` and values are lists. These
                lists contain all the complement array values.
            random (object): Random state object.
            gibbs_ndim (int or np.ndarray, optional): If Gibbs sampling, this indicates
                the true dimension. If given as an array, must have shape ``(ntemps, nwalkers)``.
                See the tutorial for more information.
                (default: ``None``)

        Returns:
            tuple: First entry is new positions. Second entry is detailed balance factors.

        Raises:
            ValueError: Issues with dimensionality.

        """

        # needs to be set before we reach the end
        random_number_generator = random if not self.use_gpu else self.xp.random
        newpos = {}
        new_factor = {}
        # iterate over branches

        for i, name in enumerate(s_all):
            # get points to move
            s = self.xp.asarray(s_all[name])

            if not isinstance(c_all[name], list):
                raise ValueError("c_all for each branch needs to be a list.")

            # get compliment possibilities
            c = [self.xp.asarray(c_tmp) for c_tmp in c_all[name]]

            ntemps, nwalkers, nleaves_max, ndim_here = s.shape
            c = self.xp.concatenate(c, axis=1)

            Ns, Nc = s.shape[1], c.shape[1]
            # gets rid of any values of exactly zero
            ndim_temp = nleaves_max * ndim_here

            # need to properly handle ndim
            if i == 0:
                ndim = ndim_temp
                Ns_check = Ns
                self.gamma_factor = self.get_factor(ntemps,Ns, random_number_generator)
                # Get the pair indices
                triplets = _get_noindiagonal_triplets(Nc)
                indices = random_number_generator.choice(triplets.shape[0], size = Ns, replace = True)
                self.triplets = triplets[indices]
            else:
                ndim += ndim_temp
                if Ns_check != Ns:
                    raise ValueError("Different number of walkers across models.")

            # use DE to get new proposals
            newpos[name], new_factor[name] = self.get_new_points_factors(
                name, s, c, Ns, s.shape, i, random_number_generator
            )
        # proper factors
        #factors = self.xp.zeros((ntemps, nwalkers), dtype=self.xp.float64)
        factors = sum(new_factor.values())
        if self.use_gpu and not self.return_gpu:
            factors = factors.get()
        return newpos, factors

    

    def get_new_points_factors(
        self, name, s, c, Ns, branch_shape, branch_i, random_number_generator
    ):
        """Get mew points in DE move.

        Takes compliment and uses it to get new points for those being proposed.

        Args:
            name (str): Branch name.
            s (np.ndarray): Points to be moved with shape ``(ntemps, Ns, nleaves_max, ndim)``.
            c (np.ndarray): Compliment to move points with shape ``(ntemps, Ns, nleaves_max, ndim)``.
            Ns (int): Number to generate.
            branch_shape (tuple): Full branch shape.
            branch_i (int): Which branch in the order is being run now. This ensures that the
                randomly generated quantity per walker remains the same over branches.
            random_number_generator (object): Random state object.

        Returns:
            np.ndarray: New proposed points with shape ``(ntemps, Ns, nleaves_max, ndim)``.


        """
        ntemps, nwalkers, nleaves_max, ndim_here = branch_shape
        mode_hop = random_number_generator.random()
        g0 = self.gamma0[name] * self.gamma_factor
        # get proper distance

        # Get the two complement points for each walker
        c0 = self.xp.take_along_axis(c, self.triplets[:, 0][None, :, None, None], axis=1)  # (ntemps, Ns, nleaves_max, ndim)
        c1 = self.xp.take_along_axis(c, self.triplets[:, 1][None, :, None, None], axis=1)  # (ntemps, Ns, nleaves_max, ndim)
        c2 = self.xp.take_along_axis(c, self.triplets[:, 2][None, :, None, None], axis=1)  # (ntemps, Ns, nleaves_max, ndim)
        if self.periodic is not None:
            delta = self.periodic.distance(
            {name: s.reshape(ntemps * Ns, nleaves_max, ndim_here)},
            {name: c0.reshape(ntemps * Ns, nleaves_max, ndim_here)},
            xp=self.xp,
            )[name].reshape(ntemps, Ns, nleaves_max, ndim_here) / self.scale[name]
        else:
            delta = (s - c0) / self.scale[name]
        
        norm = np.sqrt(np.sum(delta* delta, axis = -1))
        delta /= norm[...,None]
        z1 = np.sum(delta* c1/self.scale[name], axis = -1)
        z2 = np.sum(delta* c2/self.scale[name], axis = -1)

        temp = s + g0 * delta * self.scale[name] * (z1 - z2)[:,:,:,None]
        # wrap periodic values

        if self.periodic is not None:
            temp = self.periodic.wrap(
                {name: temp.reshape(ntemps * nwalkers, nleaves_max, ndim_here)},
                xp=self.xp,
            )[name].reshape(ntemps, nwalkers, nleaves_max, ndim_here)
            new_delta = self.periodic.distance(
                {name: temp.reshape(ntemps * nwalkers, nleaves_max, ndim_here)},
                {name: c0.reshape(ntemps * nwalkers, nleaves_max, ndim_here)},
                xp=self.xp,
            )[name].reshape(ntemps, nwalkers, nleaves_max, ndim_here) /self.scale[name]
        else:
            new_delta = (temp - c0) / self.scale[name]
        new_norm = np.sqrt(np.sum(new_delta*new_delta,axis = -1))
        factor = np.sum((ndim_here-1.0)*(np.log(new_norm) - np.log(norm)),axis =-1)
        # get from gpu or not
        if self.use_gpu and not self.return_gpu:
            temp = temp.get()
            factor = factor.get()
        #breakpoint()
        return temp, factor


class MHDESnookerMove(MHMove, _ModeArchive):
    """DE snooker move (MH version of ``DESnooker.DESnookerMove``) with the
    per-temperature archive of mode samples.

    The standard jump uses three other walkers at the same temperature and the
    scales ``scale[name]``. The archive jump uses three archive points of the
    walker's mode, at the walker's temperature, and the per-mode scales
    ``mode_scale[name]`` (shape ``(nt_archive, nmodes, ndim)``): the standard
    deviation of each mode in the archive (periodic parameters measured from
    the first point of the mode). They are computed from the archive when first
    needed, and again after every ``set_archive``.

    Args:
        gamma_all (dict): scale for the DE component
        scale_all (dict, optional): Per-parameter scales of the standard snooker
            jump. (default: ``1``)
        mode_label, archive, max_archive, min_points: as in :class:`MHDEMove`.
        sigma, factor, method: as in ``DESnookerMove``.

    """

    def __init__(
        self,
        gamma_all=dict(),
        scale_all=dict(),
        mode_label=None,
        archive=dict(),
        max_archive=1000,
        min_points=10,
        sigma=1e-5,
        factor=100.0,
        method="emcee",
        **kwargs
    ):
        names = list(gamma_all.keys())
        self.gamma0 = dict()
        self.scale = dict()
        self.mode_scale = dict()
        self.sigma = sigma
        self.log_factor = np.log(factor)
        if method == "emcee":
            self.get_factor = self._get_factor_emcee
        elif method == "bilby":
            self.get_factor = self._get_factor_bilby
        else:
            raise ValueError(f"method {method} is not available, only bilby and emcee are available")
        for name in names:
            self.gamma0[name] = gamma_all[name]
            self.scale[name] = scale_all.get(name, 1)

        MHMove.__init__(self, **kwargs)
        self._init_archive(mode_label, archive, max_archive, min_points)

    def _get_factor_emcee(self, ntemps, Ns, rng):
        return 1 + self.sigma * rng.randn(ntemps, Ns, 1, 1)

    def _get_factor_bilby(self, ntemps, Ns, rng):
        scale0 = rng.randn(ntemps, Ns, 1, 1)
        rescale = rng.uniform(-1.0, 1.0, size=(ntemps, Ns, 1, 1)) * self.log_factor
        return scale0 * np.exp(rescale)

    def set_archive(self, name, samples, rng=np.random):
        """As :meth:`_ModeArchive.set_archive`, the per-mode scales of ``name``
        are recomputed when next needed."""
        _ModeArchive.set_archive(self, name, samples, rng=rng)
        self.mode_scale.pop(name, None)

    def _get_mode_scale(self, name):
        """Per-mode scales of ``name``, shape ``(nt_archive, nmodes, ndim)``
        (``nan`` for modes with too few points to be used)."""
        if name in self.mode_scale:
            return self.mode_scale[name]
        min_size = max(self.min_points, 3)
        arch = self.archive[name]
        ndim = next(x_k.shape[-1] for arch_t in arch for x_k in arch_t if x_k.ndim == 2)
        out = np.full((len(arch), self.nmodes, ndim), np.nan)
        for t, arch_t in enumerate(arch):
            for k, x_k in enumerate(arch_t):
                if len(x_k) < min_size:
                    continue
                if self.periodic is not None:
                    n = len(x_k)
                    d = self.periodic.distance(
                        {name: np.broadcast_to(x_k[:1], x_k.shape).reshape(n, 1, ndim)},
                        {name: x_k.reshape(n, 1, ndim)},
                    )[name].reshape(n, ndim)
                else:
                    d = x_k - x_k[0]
                out[t, k] = np.std(d, axis=0)
        self.mode_scale[name] = out
        return out

    def get_new_points(self, name, s, rng):
        """Snooker jump for all walkers, shape ``(ntemps, nwalkers, nleaves_max, ndim)``.

        The three points defining the jump are three other walkers at the same
        temperature (standard snooker), replaced by three archive points of the
        walker's mode, from the archive of the walker's temperature, when that
        mode has enough archive points.

        Returns:
            tuple: new points and log factors, shape ``(ntemps, nwalkers)``
                (``-inf`` for archive jumps landing in a different mode).

        """
        ntemps, nwalkers, nleaves_max, ndim_here = s.shape
        N = ntemps * nwalkers

        def dist(a, b):
            """b - a, with the periodic distance."""
            if self.periodic is None:
                return b - a
            return self.periodic.distance(
                {name: a.reshape(N, nleaves_max, ndim_here)},
                {name: b.reshape(N, nleaves_max, ndim_here)},
            )[name].reshape(ntemps, nwalkers, nleaves_max, ndim_here)

        g0 = self.gamma0[name] * self.gamma_factor

        # standard snooker: triplet of distinct walkers, all different from the walker
        triplets = _get_noindiagonal_triplets(nwalkers - 1)
        p = triplets[rng.choice(len(triplets), size=(ntemps, nwalkers))]
        p += p >= np.arange(nwalkers)[None, :, None]
        c0, c1, c2 = (
            np.take_along_axis(s, p[..., j][..., None, None], axis=1) for j in range(3)
        )
        sc = np.broadcast_to(
            np.atleast_1d(np.asarray(self.scale[name], dtype=float)), s.shape
        ).copy()

        ok = None
        if name in self.archive:
            x = self._archive_rows(s, name)
            k = self.mode_label(x)
            z, ok = self._draw(name, k, 3, rng)
            if z is not None:
                c0[ok] = z[ok, 0][:, None, :]
                c1[ok] = z[ok, 1][:, None, :]
                c2[ok] = z[ok, 2][:, None, :]
                t_idx, w_idx = np.nonzero(ok)
                sc[t_idx, w_idx, 0] = self._get_mode_scale(name)[t_idx, k[t_idx, w_idx]]
            else:
                ok = None

        delta = dist(c0, s) / sc
        norm = np.sqrt(np.sum(delta * delta, axis=-1))
        # c0 equal to the walker (an archive point can be the walker itself):
        # no snooker direction, the proposal is rejected
        degenerate = np.any(norm == 0.0, axis=-1)
        norm = np.where(norm == 0.0, 1.0, norm)
        delta /= norm[..., None]
        dz = np.sum(delta * dist(c2, c1) / sc, axis=-1)
        temp = s + g0 * delta * sc * dz[..., None]

        if self.periodic is not None:
            temp = self.periodic.wrap(
                {name: temp.reshape(N, nleaves_max, ndim_here)}
            )[name].reshape(ntemps, nwalkers, nleaves_max, ndim_here)

        new_delta = dist(c0, temp) / sc
        new_norm = np.sqrt(np.sum(new_delta * new_delta, axis=-1))
        with np.errstate(divide="ignore"):
            factors = np.sum((ndim_here - 1.0) * (np.log(new_norm) - np.log(norm)), axis=-1)
        factors[degenerate] = -np.inf

        # archive jumps must stay in the walker's mode
        if ok is not None:
            changed = ok & (self.mode_label(temp[:, :, 0, :]) != k)
            factors[changed] = -np.inf

        # get from gpu or not
        if self.use_gpu and not self.return_gpu:
            temp = temp.get()
        return temp, factors

    def get_proposal(self, branches_coords, random, branches_inds=None, **kwargs):
        """Standard snooker proposal, replaced by the archive jump for the walkers
        whose temperature and mode are in the archive."""
        q = {}
        factors = 0.0

        for name, coords in zip(branches_coords.keys(), branches_coords.values()):
            ntemps, nwalkers, nleaves_max, _ = coords.shape
            self.gamma_factor = self.get_factor(ntemps, nwalkers, random)
            if branches_inds is None:
                inds = np.ones((ntemps, nwalkers, nleaves_max), dtype=bool)
            else:
                inds = branches_inds[name]

            inds_here = np.where(inds == True)
            q[name] = coords.copy()

            new_coords, new_factors = self.get_new_points(name, coords, random)
            q[name][inds_here] = new_coords[inds_here]
            factors = factors + new_factors

        return q, factors
