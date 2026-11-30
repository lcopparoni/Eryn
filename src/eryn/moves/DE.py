# -*- coding: utf-8 -*-

import numpy as np
from functools import lru_cache

from .red_blue import RedBlueMove
from .mh import MHMove
import copy

__all__ = ["DEMove", "DESnookerMove"]


def ensure_sphere_boundary(costheta, phi):
    """This function makes sure that if theta is proposed outside of the boundary 
    we need to flip phi, the ranges are (theta in 0 pi), (phi in 0 2pi)"""
    theta = np.arccos(costheta)
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    new_theta = np.arccos(z/np.sqrt(x*x + y*y+z*z))
    new_phi = np.sign(y)*np.arccos(x/np.sqrt(x*x + y*y))
    mask = (new_phi < 0.0)
    new_phi[mask] = new_phi[mask] + 2*np.pi
    return np.cos(new_theta), new_phi


def reflect_cosines_array(cos_ins,angle_ins,rotfac=np.pi,modfac=2*np.pi):
    """helper to reflect cosines of coordinates around poles  to get them between -1 and 1,
        which requires also rotating the signal by rotfac each time, then mod the angle by modfac"""
    for itrk in range(cos_ins.size):
        if cos_ins[itrk] < -1.:
            cos_ins[itrk] = -1.+(-(cos_ins[itrk]+1.))%4
            angle_ins[itrk] += rotfac
        if cos_ins[itrk] > 1.:
            cos_ins[itrk] = 1.-(cos_ins[itrk]-1.)%4
            angle_ins[itrk] += rotfac
            #if this reflects even number of times, params_in[1] after is guaranteed to be between -1 and -3, so one more correction attempt will suffice
            if cos_ins[itrk] < -1.:
                cos_ins[itrk] = -1.+(-(cos_ins[itrk]+1.))%4
                angle_ins[itrk] += rotfac
        angle_ins[itrk] = angle_ins[itrk]%modfac
    return cos_ins,angle_ins


class DEMove(RedBlueMove):

    """A Metropoplis step with a Differential Evolution Move based on the 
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
                sigma = 1e-5,
                factor = 100.0,
                modehopping = -1.0,
                method = "emcee",
                **kwargs
                ):
        names =  list(gamma_all.keys())
        self.gamma0 = dict()
        self.modehopping = dict()
        self.sigma = sigma
        self.log_factor = np.log(factor)
        if method == "emcee":
            self.get_factor = self._get_factor_emcee
        elif method == "bilby":
            self.get_factor = self._get_factor_bilby
        else:
            raise ValueError(f"method {method} is not available, only bilby and emcee are available")
        if isinstance(modehopping, float):
            self.modehopping = {name: modehopping for name in names}
            self.gamma0 = gamma_all
        else:
            for name in names:
            # Parse the proposal type.
                self.gamma0[name] = gamma_all[name]
                self.modehopping[name] = modehopping.get(name, -1.0)

      
        RedBlueMove.__init__(self, **kwargs) 




    def get_new_points(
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
        if mode_hop < self.modehopping[name]:
            #allow for mode hopping jump
            g0 = 1.0
        else:
            g0 = self.gamma0[name] * self.gamma_factor
        # get proper distance

        # Get the two complement points for each walker
        c1 = self.xp.take_along_axis(c, self.pairs[:, 0][None, :, None, None], axis=1)  # (ntemps, Ns, nleaves_max, ndim)
        c2 = self.xp.take_along_axis(c, self.pairs[:, 1][None, :, None, None], axis=1)  # (ntemps, Ns, nleaves_max, ndim)

        # Compute diff vectors
        if self.periodic is not None:
            diff = self.periodic.distance(
                {name: c1.reshape(ntemps * Ns, nleaves_max, ndim_here)},
                {name: c2.reshape(ntemps * Ns, nleaves_max, ndim_here)},
                xp=self.xp,
            )[name].reshape(ntemps, Ns, nleaves_max, ndim_here)
        else:
            diff = c2 - c1
        temp = s + g0 * diff        
        # wrap periodic values

        if self.periodic is not None:
            temp = self.periodic.wrap(
                {name: temp.reshape(ntemps * nwalkers, nleaves_max, ndim_here)},
                xp=self.xp,
            )[name].reshape(ntemps, nwalkers, nleaves_max, ndim_here)

        # get from gpu or not
        if self.use_gpu and not self.return_gpu:
            temp = temp.get()
        return temp
    def _get_factor_emcee(self, ntemps, Ns, rng):
        return 1 + self.sigma * rng.randn(ntemps,Ns,1, 1)

    def _get_factor_bilby(self, ntemps, Ns, rng):
        scale0 = rng.randn(ntemps,Ns,1, 1)
        rescale = rng.uniform(-1.0,1.0, size = (ntemps,Ns,1, 1))* self.log_factor
        return scale0 * np.exp(rescale)
        # add a factorscale 

    def get_proposal(self, s_all, c_all, random, gibbs_ndim=None, **kwargs):
        """Generate DE proposal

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
                pairs = _get_nondiagonal_pairs(Nc)
                indices = random_number_generator.choice(pairs.shape[0], size = Ns, replace = True)
                self.pairs = pairs[indices]
            else:
                ndim += ndim_temp
                if Ns_check != Ns:
                    raise ValueError("Different number of walkers across models.")

            # use DE to get new proposals
            newpos[name] = self.get_new_points(
                name, s, c, Ns, s.shape, i, random_number_generator
            )
        # proper factors
        factors = self.xp.zeros((ntemps, nwalkers), dtype=self.xp.float64)
        if self.use_gpu and not self.return_gpu:
            factors = factors.get()
        return newpos, factors


class _ModeArchive(object):
    """Archive of chain samples shared by the DE moves. Template class, 
    If mode label is specified It allows for sampling in Mode subsets
    """

    def _init_archive(self,
                      mode_label = None,
                      archive = dict(), 
                      max_archive = 1000,
                      min_points = 10
        ):
        if mode_label is None:
            self.mode_label = lambda x: np.zeros(np.shape(x)[:-1], dtype=np.int64)
            self.nmodes = 1
        else:
            self.mode_label = mode_label
            self.nmodes = mode_label.nmodes
        self.max_archive = max_archive
        self.min_points = min_points
        self.archive = dict()
        for name, samples in archive.items():
            self.set_archive(name, samples)

    def set_archive(self, name, samples, rng=np.random):
        """Set the archive of ``name`` from ``samples`` of shape ``(nt, n, ndim)``
        (one block per temperature, from the cold one) or ``(n, ndim)`` (cold
        only). Each temperature is split by mode, keeping at most
        ``max_archive`` random points per mode."""
        samples = np.asarray(samples)
        if samples.ndim == 2:
            samples = samples[None]
        out = []
        for samples_t in samples:
            labels = self.mode_label(samples_t)
            out_t = []
            for k in range(self.nmodes):
                x_k = samples_t[labels == k]
                if len(x_k) > self.max_archive:
                    x_k = x_k[rng.choice(len(x_k), self.max_archive, replace=False)]
                out_t.append(np.array(x_k))
            out.append(out_t)
        self.archive[name] = out

    def archive_counts(self, name):
        if name not in self.archive:
            return np.zeros((0, self.nmodes), dtype=int)
        return np.array([[len(x_k) for x_k in arch_t] for arch_t in self.archive[name]])

    def _draw(self, name, k, npts, rng):
        """Draw npts distinct archive points of the walker's mode for each walker
        and temperature, from the archive of the walker's temperature
        (temperatures without an archive are skipped). ``k`` are the walker modes, shape ``(n_temps, n_walkers)``.

        Returns:
            tuple: points ``(n_temps, n_walkers, npts, ndim)`` (``None`` if no walker
                uses the archive) and the mask of walkers using the archive.
        """
        arch = self.archive[name]
        n_temps, n_walkers = k.shape
    
        ok = np.zeros((n_temps, n_walkers), dtype=bool)
        pts = None
    
        min_size = max(self.min_points, npts)
    
        for t in range(min(n_temps, len(arch))):
            for mode in np.unique(k[t]):
                walkers = np.flatnonzero(k[t] == mode)
                x = arch[t][mode]
    
                if len(x) < min_size:
                    continue
    
                if pts is None:
                    pts = np.empty(
                        (n_temps, n_walkers, npts, x.shape[-1]),
                        dtype=x.dtype
                    )
    
                for i in walkers:
                    pts[t, i] = x[rng.choice(len(x), npts, replace=False)]
    
                ok[t, walkers] = True
    
        return pts, ok

    def _archive_rows(self, s, name):
        """Walkers of all temperatures, shape ``(ntemps, Ns, ndim)``."""
        ntemps, Ns, nleaves_max, ndim = s.shape
        if nleaves_max != 1:
            raise ValueError("Archive DE moves support only nleaves_max = 1.")
        return s[:, :, 0, :]

class MHDEMove(MHMove, _ModeArchive):
    """
    DE move which samples from an archive of samples
    Args:
        gamma_all (dict): scale for the DE component
        mode_label (SkyModeLabel): Sky mode of each point.
        archive (dict, optional): Keys are branch names, values are the initial
            archive samples, shape ``(nt, n, ndim)`` (one block per temperature,
            from the cold one) or ``(n, ndim)`` (cold only). Temperature ``t``
            draws from its own archive. (default: ``{}``, the standard DE
            proposal is used until the updater fills the archive)
        max_archive (int, optional): Maximum archive points per mode. (default: ``1000``)
        min_points (int, optional): Minimum archive points in a mode to use it.
            (default: ``10``)
        sigma, factor, modehopping, method: as in ``DEMove``.

    """

    def __init__(
        self,
        gamma_all=dict(),
        mode_label=None,
        archive=dict(),
        max_archive=1000,
        min_points=10,
        sigma=1e-5,
        factor=100.0,
        modehopping=-1.0,
        method="emcee",
        **kwargs
    ):
        names = list(gamma_all.keys())
        self.gamma0 = dict()
        self.modehopping = dict()
        self.sigma = sigma
        self.log_factor = np.log(factor)
        if method == "emcee":
            self.get_factor = self._get_factor_emcee
        elif method == "bilby":
            self.get_factor = self._get_factor_bilby
        else:
            raise ValueError(f"method {method} is not available, only bilby and emcee are available")
        if isinstance(modehopping, float):
            self.modehopping = {name: modehopping for name in names}
            self.gamma0 = dict(gamma_all)
        else:
            for name in names:
                self.gamma0[name] = gamma_all[name]
                self.modehopping[name] = modehopping.get(name, -1.0)

        self._init_archive(mode_label, archive, max_archive, min_points)
        MHMove.__init__(self, **kwargs)

    def _get_factor_emcee(self, ntemps, Ns, rng):
        return 1 + self.sigma * rng.randn(ntemps, Ns, 1, 1)

    def _get_factor_bilby(self, ntemps, Ns, rng):
        scale0 = rng.randn(ntemps, Ns, 1, 1)
        rescale = rng.uniform(-1.0, 1.0, size=(ntemps, Ns, 1, 1)) * self.log_factor
        return scale0 * np.exp(rescale)

    def get_new_points(self, name, s, rng):
        """DE jump for all walkers, shape ``(ntemps, nwalkers, 1, ndim)``.

        The two points defining the jump are two other walkers at the same
        temperature (standard DE), replaced by two archive points of the walker's
        mode, from the archive of the walker's temperature, when that mode has
        enough archive points.

        Returns:
            tuple: new points and log factors, shape ``(ntemps, nwalkers)``
                (``-inf`` for archive jumps landing in a different mode).

        """
        ntemps, nwalkers, nleaves_max, ndim_here = s.shape
        if rng.random() < self.modehopping[name]:
            g0 = 1.0
        else:
            g0 = self.gamma0[name] * self.gamma_factor

        # Ensamble DE: pair of distinct walkers, both different from the walker
        pairs = _get_nondiagonal_pairs(nwalkers - 1)
        p = pairs[rng.choice(len(pairs), size=(ntemps, nwalkers))]
        p += p >= np.arange(nwalkers)[None, :, None]
        z1 = np.take_along_axis(s, p[..., 0][..., None, None], axis=1)
        z2 = np.take_along_axis(s, p[..., 1][..., None, None], axis=1)

        factors = np.zeros((ntemps, nwalkers))
        ok = None
        if name in self.archive:
            x = self._archive_rows(s, name)
            k = self.mode_label(x)
            z, ok = self._draw(name, k, 2, rng)
            if z is not None:
                z1[ok] = z[ok, 0][:, None, :]
                z2[ok] = z[ok, 1][:, None, :]
            else:
                ok = None

        if self.periodic is not None:
            diff = self.periodic.distance(
                {name: z1.reshape(ntemps * nwalkers, nleaves_max, ndim_here)},
                {name: z2.reshape(ntemps * nwalkers, nleaves_max, ndim_here)},
            )[name].reshape(ntemps, nwalkers, nleaves_max, ndim_here)
        else:
            diff = z2 - z1
        temp = s + g0 * diff

        # archive jumps must stay in the walker's mode
        if ok is not None:
            if self.periodic is not None:
                temp_w = self.periodic.wrap(
                    {name: temp.reshape(ntemps * nwalkers, nleaves_max, ndim_here)}
                )[name].reshape(temp.shape)
            else:
                temp_w = temp
            changed = ok & (self.mode_label(temp_w[:, :, 0, :]) != k)
            factors[changed] = -np.inf

        # get from gpu or not
        if self.use_gpu and not self.return_gpu:
            temp = temp.get()
        return temp, factors

    def get_proposal(self, branches_coords, random, branches_inds=None, **kwargs):

        """Standard DE proposal, replaced by the archive jump for the walkers
        whose temperature and mode are in the archive."""
        q = {}
        factors = 0.0

        for name, coords in zip(branches_coords.keys(), branches_coords.values()):
            ntemps, nwalkers, nleaves_max, _ = coords.shape
            # setup inds accordingly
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

        # handle periodic parameters
        if self.periodic is not None:
            q = self.periodic.wrap(
                {
                    name: tmp.reshape((ntemps * nwalkers,) + tmp.shape[-2:])
                    for name, tmp in q.items()
                },
                xp=self.xp,
            )

            q = {
                name: tmp.reshape(
                    (
                        ntemps,
                        nwalkers,
                    )
                    + tmp.shape[-2:]
                )
                for name, tmp in q.items()
            }

        return q, factors





@lru_cache(maxsize=1)
def _get_nondiagonal_pairs(n: int) -> np.ndarray:
    """Get the indices of a square matrix with size n, excluding the diagonal."""
    rows, cols = np.tril_indices(n, -1)  # -1 to exclude diagonal

    # Combine rows-cols and cols-rows pairs
    pairs = np.column_stack(
        [np.concatenate([rows, cols]), np.concatenate([cols, rows])]
    )

    return pairs

