"""
Mock observation tools for MCRaT simulations.

This module provides utilities to convert MCRaT photon output into mock
observables for a distant detector, including:

- Isotropic-equivalent and flux light curves.
- Time-integrated and time-resolved spectra (with optional Band/COMP fits).
- Linear polarization degree and angle as a function of time or energy.

The core classes are
--------------------
ObservedPhotonList
    Photon container with detection times and optional comoving and Stokes data.
Instrument
    Convenience class to specify energy bandpasses for spectra, light curves,
    and polarization.
MockObservation
    Main interface for constructing mock observations from a loaded McratSimLoad
    object or a previously saved event file.
"""


import numpy as np
import scipy.stats as ss
from astropy import constants as const
from astropy import units as unit
from astropy.cosmology import FLRW, FlatLambdaCDM, Planck18
from astropy.modeling import InputParameterError
from astropy.stats import bayesian_blocks
from astropy.units import UnitsError
from scipy.optimize import curve_fit

from processmcrat import McratSimLoad, PhotonList, curdir

from .mclib import *
from .mclib import _has_energy_in_denominator

#section for typing, setting aliases
import numpy.typing as npt
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
from ._types import (
    EnergyRange,
    FrameType,
    FloatArray,
    IntArray,
    OutputType,
    QuantityLike,
    TimeRange,
)



class ObservedPhotonList(PhotonList):
    """
    Container for photons detected by a mock observer.

    This extends :class:`processmcrat.PhotonList` with an additional
    `detection_time` attribute giving the time each photon would be
    recorded by a virtual detector at a fixed radius and viewing angle.

    Parameters
    ----------
    r0, r1, r2 : array-like or `~astropy.units.Quantity`
        Photon positions in Cartesian coordinates (x, y, z).
    p0, p1, p2, p3 : array-like or `~astropy.units.Quantity`
        Photon four-momentum components.
    weight : array-like or `~astropy.units.Quantity`
        Statistical weights associated with each photon.
    scatterings : array-like or `~astropy.units.Quantity`
        Number of scatterings each photon has undergone.
    file_index : array-like or `~astropy.units.Quantity`
        Index of each photon in the original MCRaT mcdata file.
    t_detect : array-like or `~astropy.units.Quantity`
        Detection time of each photon at the mock observer.
    comv_p0, comv_p1, comv_p2, comv_p3 : array-like or `~astropy.units.Quantity`, optional
        Comoving-frame four-momentum components (if available).
    s0, s1, s2, s3 : array-like or `~astropy.units.Quantity`, optional
        Stokes parameters for polarized simulations.
    photon_type : array-like, optional
        Photon type flag as defined in the MCRaT documentation.
    """

    def __init__(
            self,
            r0: QuantityLike,
            r1: QuantityLike,
            r2: QuantityLike,
            p0: QuantityLike,
            p1: QuantityLike,
            p2: QuantityLike,
            p3: QuantityLike,
            weight: QuantityLike,
            scatterings: QuantityLike,
            file_index: QuantityLike,
            t_detect: QuantityLike,
            comv_p0: Optional[QuantityLike] = None,
            comv_p1: Optional[QuantityLike] = None,
            comv_p2: Optional[QuantityLike] = None,
            comv_p3: Optional[QuantityLike] = None,
            s0: Optional[QuantityLike] = None,
            s1: Optional[QuantityLike] = None,
            s2: Optional[QuantityLike] = None,
            s3: Optional[QuantityLike] = None,
            photon_type: Optional[Sequence[Any]] = None,
    ) -> None:
        """
        Creates a list of photons that have been mock detected by a specified observer.

        :param r0: numpy/astropy quantity array of the photons' x position (in cartestian coordinates)
        :param r1: numpy/astropy quantity array of the photons' y position (in cartestian coordinates)
        :param r2: numpy/astropy quantity array of the photons' z position (in cartestian coordinates)
        :param p0: numpy/astropy quantity array of the photons' four momentum p0
        :param p1: numpy/astropy quantity array of the photons' four momentum p1
        :param p2: numpy/astropy quantity array of the photons' four momentum p2
        :param p3: numpy/astropy quantity array of the photons' four momentum p3
        :param weight: numpy/astropy quantity array of the photons' weights
        :param scatterings: numpy/astropy quantity array of the photons' scatterings that they have undergone
        :param file_index: numpy/astropy quantity of the index of the photons in the mcdata file
        :param t_detect: numpy/astropy quantity of the times when each photon would be detected by the observer
        :param comv_p0: Default None or numpy/astropy quantity array of the photons' comoving four momentum p0
        :param comv_p1: Default None or numpy/astropy quantity array of the photons' comoving four momentum p1
        :param comv_p2: Default None or numpy/astropy quantity array of the photons' comoving four momentum p2
        :param comv_p3: Default None or numpy/astropy quantity array of the photons' comoving four momentum p3
        :param s0: Default None or numpy/astropy quantity array of the photons' stokes s0 parameter.
        :param s1: Default None or numpy/astropy quantity array of the photons' stokes s1 parameter.
        :param s2: Default None or numpy/astropy quantity array of the photons' stokes s2 parameter.
        :param s3: Default None or numpy/astropy quantity array of the photons' stokes s3 parameter.
        :param photon_type: Default None or numpy/astropy quantity array of the photons' type (see MCRaT documentation for each photon type)
        """
        super().__init__(
            r0,
            r1,
            r2,
            p0,
            p1,
            p2,
            p3,
            weight,
            scatterings,
            file_index,
            comv_p0=comv_p0,
            comv_p1=comv_p1,
            comv_p2=comv_p2,
            comv_p3=comv_p3,
            s0=s0,
            s1=s1,
            s2=s2,
            s3=s3,
            photon_type=photon_type,
        )
        self.detection_time: QuantityLike = t_detect


class Instrument(object):
    """
    Specification of detector energy bandpasses for mock observations.

    An `Instrument` encodes the energy ranges used for:
    - Spectral calculations and spectral fitting.
    - Light-curve calculations.
    - Polarization calculations.

    Once created, an `Instrument` can be loaded into a `MockObservation`
    instance via :meth:`MockObservation.load_instrument`, after which its
    energy ranges are used as defaults for the corresponding methods.
    """

    @unit.quantity_input(
        spectral_energy_range=["energy", "length"],
        lightcurve_energy_range=["energy", "length"],
        polarization_energy_range=["energy", "length"],
    )
    def __init__(
            self,
            name: str = "default instrument",
            spectral_energy_range: Optional[EnergyRange] = None,
            lightcurve_energy_range: Optional[EnergyRange] = None,
            polarization_energy_range: Optional[EnergyRange] = None,
    ) -> None:
        """
        Create an instrument definition with optional bandpasses.

        Parameters
        ----------
        name : str, optional
            Human-readable name for this instrument.
        spectral_energy_range : `~astropy.units.Quantity`, optional
            Two-element array-like ``[E_min, E_max]`` giving the energy range
            used for spectra and spectral fitting. If `None`, spectrum-related
            methods fall back to their own defaults.
        lightcurve_energy_range : `~astropy.units.Quantity`, optional
            Two-element array-like ``[E_min, E_max]`` giving the energy range
            used for light-curve calculations. If `None`, `lightcurve` uses
            its own default or an explicitly passed range.
        polarization_energy_range : `~astropy.units.Quantity`, optional
            Two-element array-like ``[E_min, E_max]`` giving the energy range
            used for polarization calculations. If `None`, `polarization`
            uses its own default or an explicitly passed range.
        """

        self.name: str = name
        self.spectral_energy_range: Optional[EnergyRange] = spectral_energy_range
        self.lightcurve_energy_range: Optional[EnergyRange] = lightcurve_energy_range
        self.polarization_energy_range: Optional[EnergyRange] = polarization_energy_range


class MockObservation(object):
    def __init__(
            self,
            theta_observer: float,
            acceptancetheta_observer: float,
            r_observer: float,
            frames_per_sec: float,
            hydrosim_dim: int = 2,
            phi_observer: float = 0.0,
            acceptancephi_observer: float = 0.0,
            mcratsimload_obj: Optional[McratSimLoad] = None,
            id: Optional[str] = None,
            directory: Optional[str] = None,
            z: float = 0.0,
            cosmology: FLRW = Planck18,
    ) -> None:

        """
        Construct a mock observation for a given MCRaT simulation output.

        This sets the observer geometry (viewing angle, acceptance cone,
        detector radius) and hydrodynamic simulation parameters. Photon data
        can be provided either via a `McratSimLoad` object or by loading a
        previously saved event file.


        Parameters
        ----------
        theta_observer : float
            Polar angle of the observer relative to the jet axis (degrees).
        acceptancetheta_observer : float
            Full opening angle of the polar acceptance cone (degrees). Only
            photons with propagation directions within this cone are collected.
        r_observer : float
            Radius of the virtual detector from the central engine (cm).
        frames_per_sec : float
            Hydrodynamic simulation frame rate (frames per second). Must match
            the value used in the original MCRaT run.
        hydrosim_dim : {2, 3}, optional
            Dimensionality of the hydrodynamic simulation (2D axisymmetric
            or full 3D). Affects how photon directions and solid angle are
            computed.
        phi_observer : float, optional
            Azimuthal angle of the observer (degrees). Used only if
            ``hydrosim_dim == 3``.
        acceptancephi_observer : float, optional
            Full opening angle of the azimuthal acceptance cone (degrees),
            used only in 3D simulations.
        mcratsimload_obj : `McratSimLoad`, optional
            Loaded MCRaT data frame to be used as the source photon list.
            If provided, photons are filtered and converted into an
            `ObservedPhotonList`.
        id : str, optional
            Simulation identifier used in event file names (when loading
            from disk instead of from `mcratsimload_obj`).
        directory : str, optional
            Directory containing a previously saved event file. Used together
            with `id` to load an existing mock observation.
        z : float, optional
            Cosmological redshift of the source. Required for observer-frame
            outputs or flux-like quantities.
        cosmology : `~astropy.cosmology.FLRW`, optional
            Cosmology used for distance calculations. Defaults to
            `astropy.cosmology.Planck18`.
        """

        self.theta_observer = theta_observer
        self.acceptancetheta_observer = acceptancetheta_observer
        if phi_observer < 0.0 or phi_observer > 360.0:
            self.phi_observer = (
                phi_observer + 360
            ) % 360  # put it in domain of 0-360 degrees
        else:
            self.phi_observer = phi_observer
        self.acceptancephi_observer = acceptancephi_observer
        self.r_observer = r_observer
        self.fps = frames_per_sec
        self.hydrosim_dim = hydrosim_dim
        self.is_instrument_loaded = False
        self.is_set_spectral_fit_parameters = False

        self.z: float
        self.cosmology: FLRW
        self._one_plus_z: float
        self._dl: Optional[unit.Quantity]
        self._dm: Optional[unit.Quantity]
        self._inv_fourpi_dl2: Optional[float]
        self._inv_fourpi_dm2: Optional[float]

        self.set_cosmology(z, cosmology)

        self.detected_photons: ObservedPhotonList

        if mcratsimload_obj is not None:
            self.read_stokes = mcratsimload_obj.read_stokes
            self.read_comv = mcratsimload_obj.read_comv
            self.read_type = mcratsimload_obj.read_type
            self.frame_num = mcratsimload_obj.frame_num

            loaded_photons = mcratsimload_obj.loaded_photons

            # test if the photon with the maximum radius is at a larger distance than the observer distance
            r_max = loaded_photons.get_spherical_coordinates(hydrosim_dim)[0].max()

            if r_max > r_observer:
                raise ValueError(
                    "The observer needs to be located further than the location of the furthest photon in \
                the simulation which has a radius of %e."
                    % (r_max)
                )

            """ old way of calculating detection times
            # calculate projection of photons position vector onto vector in the observer's direction
            photon_radius = np.sqrt(loaded_photons.r0 ** 2 + loaded_photons.r1 ** 2 + loaded_photons.r2 ** 2)
            photon_theta_position = np.arctan2(np.sqrt(loaded_photons.r0 ** 2 + loaded_photons.r1 ** 2),
                                               loaded_photons.r2)
            position_theta_relative = photon_theta_position - np.deg2rad(self.theta_observer)
            projected_photon_radius = photon_radius * np.cos(position_theta_relative)

            photon_theta_velocity = np.arctan2(np.sqrt(loaded_photons.p1 ** 2 + loaded_photons.p2 ** 2),
                                               loaded_photons.p3)

            # identify photons moving in direction of observer
            jj = np.where((photon_theta_velocity >= np.deg2rad(self.theta_observer) - np.deg2rad(
                self.acceptancetheta_observer) / 2.) \
                          & (photon_theta_velocity < np.deg2rad(self.theta_observer) + np.deg2rad(
                self.acceptancetheta_observer) / 2.))
            # before had jj = np.where((theta_pho >= theta - dtheta / 2.) & (theta_pho < theta + dtheta / 2.) & (RR_prop >= r_obs) )

            self.total_observed_photons = jj[0].size

            # calculate the detection time of each photon based on the frame time, the time for the photon to reach the
            # detector, and the time for a virtual photon to reach the detector at time =0
            frame_time = self.frame_num / self.fps
            dr = projected_photon_radius[jj] - self.r_observer
            projected_velocity = const.c.cgs.value * np.cos(photon_theta_velocity[jj] - np.deg2rad(self.theta_observer))
            photon_travel_time = dr / projected_velocity
            detection_times = np.abs(photon_travel_time) + frame_time - (self.r_observer / const.c.cgs.value)
            """

            # calculate observer coordinates based on inputs from user and set up photon quantities to be in 2D or full 3D
            if hydrosim_dim == 2:
                observer_position = self.r_observer * np.array(
                    [
                        np.sin(np.deg2rad(self.theta_observer)),
                        np.cos(np.deg2rad(self.theta_observer)),
                    ]
                )
                photon_position = np.array(
                    [
                        np.sqrt(loaded_photons.r0**2 + loaded_photons.r1**2),
                        loaded_photons.r2,
                    ]
                )
                photon_velocity = (
                    np.array(
                        [
                            np.sqrt(loaded_photons.p1**2 + loaded_photons.p2**2),
                            loaded_photons.p3,
                        ]
                    )
                    * const.c.cgs.value
                    / loaded_photons.p0
                )
                photon_theta_velocity = np.rad2deg(
                    np.arctan2(photon_velocity[0], photon_velocity[1])
                )
            else:
                observer_position = self.r_observer * np.array(
                    [
                        np.cos(np.deg2rad(self.phi_observer))
                        * np.sin(np.deg2rad(self.theta_observer)),
                        np.sin(np.deg2rad(self.phi_observer))
                        * np.sin(np.deg2rad(self.theta_observer)),
                        np.cos(np.deg2rad(self.theta_observer)),
                    ]
                )
                photon_position = np.array(
                    [loaded_photons.r0, loaded_photons.r1, loaded_photons.r2]
                )
                photon_velocity = (
                    np.array([loaded_photons.p1, loaded_photons.p2, loaded_photons.p3])
                    * const.c.cgs.value
                    / loaded_photons.p0
                )
                photon_theta_velocity = np.rad2deg(
                    np.arccos(
                        photon_velocity[2] / np.linalg.norm(photon_velocity, axis=0)
                    )
                )
                # convert arctan angle to degrees from 0-360 degrees for phi
                photon_phi_velocity = (
                    np.rad2deg(np.arctan2(photon_velocity[1], photon_velocity[0])) + 360
                ) % 360

            # identify which photons are moving towards the observer, angles are all in degrees
            jj = np.where(
                (
                    photon_theta_velocity
                    >= self.theta_observer - self.acceptancetheta_observer / 2.0
                )
                & (
                    photon_theta_velocity
                    < self.theta_observer + self.acceptancetheta_observer / 2.0
                )
            )[0]
            if self.hydrosim_dim == 3:
                phi_min = (
                    self.phi_observer - self.acceptancephi_observer / 2.0 + 360
                ) % 360
                phi_max = (
                    self.phi_observer + self.acceptancephi_observer / 2.0 + 360
                ) % 360

                # see if the acceptance phi goes from a negative number to a positive number
                if phi_min > phi_max:
                    # if it is, make the condiiton be or to collect the values between the two limits which etend past the 0 degree limit
                    kk = np.where(
                        (photon_phi_velocity >= phi_min)
                        | (photon_phi_velocity < phi_max)
                    )[0]
                else:
                    kk = np.where(
                        (photon_phi_velocity >= phi_min)
                        & (photon_phi_velocity < phi_max)
                    )[0]
                jj = np.intersect1d(
                    jj, kk
                )  # combine both requirements and get indexes of photons that meet both

            # Calculate the difference between the location of the detector and the photon
            dr = observer_position[:, np.newaxis] - photon_position

            # project photon velocity onto the displacement vector dr
            photon_velocity_project_dr = (
                observer_position[:, np.newaxis]
                * np.dot(observer_position, photon_velocity)
                / r_observer**2
            )

            # calculate photon travel time as distance divided by speed
            photon_travel_time = np.linalg.norm(dr, axis=0) / np.linalg.norm(
                photon_velocity_project_dr, axis=0
            )

            # calculate detection time
            frame_time = self.frame_num / self.fps
            detection_times = (
                np.abs(photon_travel_time)
                + frame_time
                - (self.r_observer / const.c.cgs.value)
            )

            # apply condition
            detection_times = detection_times[jj]

            self.total_observed_photons = jj.size

            #project MCRAT stokes values into observer frame
            s0_sel = loaded_photons.s0[jj]
            s1_sel = loaded_photons.s1[jj]
            s2_sel = loaded_photons.s2[jj]
            s3_sel = loaded_photons.s3[jj]

            if self.read_stokes and (s1_sel is not None):
                s1_sel, s2_sel = self._rotate_stokes_to_observer_frame(
                    loaded_photons.p1[jj], loaded_photons.p2[jj], loaded_photons.p3[jj],
                    s1_sel, s2_sel,
                    self.theta_observer, self.phi_observer if self.hydrosim_dim == 3 else 0.0,
                    self.hydrosim_dim,
                    axisymmetric_revolve=False, #(self.hydrosim_dim == 2),
                )


            self.detected_photons = ObservedPhotonList(
                loaded_photons.r0[jj] * unit.cm,
                loaded_photons.r1[jj] * unit.cm,
                loaded_photons.r2[jj] * unit.cm,
                loaded_photons.p0[jj],
                loaded_photons.p1[jj],
                loaded_photons.p2[jj],
                loaded_photons.p3[jj],
                loaded_photons.weight[jj],
                loaded_photons.scatterings[jj],
                loaded_photons.file_index[jj],
                detection_times,
                comv_p0=loaded_photons.comv_p0[jj],
                comv_p1=loaded_photons.comv_p1[jj],
                comv_p2=loaded_photons.comv_p2[jj],
                comv_p3=loaded_photons.comv_p3[jj],
                s0=s0_sel,
                s1=s1_sel,
                s2=s2_sel,
                s3=s3_sel,
                photon_type=loaded_photons.photon_type[jj],
            )

        else:
            obs_id = self.create_obs_id(id)
            self.read_event_file(obs_id, directory=directory)

    def set_cosmology(self, z: float, cosmology: FLRW = Planck18) -> None:
        """Set or update cosmology post-init."""
        self.z = z
        self.cosmology = cosmology
        self._update_cosmology_factors()

    def _update_cosmology_factors(self) -> None:
        """Cache commonly-used cosmology scalars to avoid repeated astropy calls."""
        self._one_plus_z = 1.0 + float(self.z)
        if self.z > 0:
            # D_L used for energy flux conversions
            self._dl = self.cosmology.luminosity_distance(self.z).to(unit.cm)
            self._inv_fourpi_dl2 = 1.0 / (4.0 * np.pi * (self._dl.value**2))

            # D_M used for number flux conversions (geometric area without the (1+z) energy factor)
            self._dm = self.cosmology.comoving_transverse_distance(self.z).to(unit.cm)
            self._inv_fourpi_dm2 = 1.0 / (4.0 * np.pi * (self._dm.value**2))
        else:
            self._dl = None
            self._dm = None
            self._inv_fourpi_dl2 = None
            self._inv_fourpi_dm2 = None

    def _validate_frame_output(
            self, frame: FrameType, output: OutputType
        ) -> Tuple[FrameType, OutputType]:
        frame = str(frame).lower()
        output = str(output).lower()
        if frame not in ("source", "observer"):
            raise ValueError("frame must be 'source' or 'observer'.")
        if output not in ("iso", "flux"):
            raise ValueError("output must be 'iso' or 'flux'.")
        if (frame == "observer" or output == "flux") and self.z <= 0:
            raise ValueError("z must be > 0 to use frame='observer' or output='flux'.")
        if output == "flux" and self.cosmology is None:
            raise ValueError("cosmology must be provided when output='flux'.")
        return frame, output

    def _time_to_source(self, t: Union[float, Sequence[float]], frame: FrameType) -> FloatArray:
        """Convert a scalar/array time from requested frame to source frame."""
        if frame == "observer":
            return np.asarray(t) / self._one_plus_z
        return np.asarray(t)

    def _time_to_observer(self, t: Union[float, Sequence[float]], frame: FrameType) -> FloatArray:
        """Convert a scalar/array time from source frame to requested frame."""
        if frame == "observer":
            return np.asarray(t) * self._one_plus_z
        return np.asarray(t)

    def _energy_to_source(
        self, energy_range: Union[float, Sequence[float]], frame: FrameType
        ) -> Optional[FloatArray]:
        """
        Convert an energy array [Emin, Emax] from requested frame to source frame.

        Notes
        -----
        - Only meaningful for lab-frame photon energies (calc_comv=False).
        - If `frame='observer'`, an observed band [Emin_obs, Emax_obs] corresponds to
          emitted [Emin_obs*(1+z), Emax_obs*(1+z)].
        """
        if energy_range is None:
            return None
        energy_range = np.asarray(energy_range, dtype=float)
        if frame == "observer":
            return energy_range * self._one_plus_z
        return energy_range

    def _energy_to_observer(
        self, energy_vals: Union[float, Sequence[float]], frame: FrameType
        ) -> Optional[FloatArray]:
        """Convert energy axis values from source to requested frame."""
        if frame == "observer":
            return np.asarray(energy_vals) / self._one_plus_z
        return np.asarray(energy_vals)

    def _cosmo_energy_flux_scale(self) -> float:
        """
        Scale factor for converting isotropic-equivalent energy luminosity to observed energy flux.

        Returns
        -------
        float
            Multiply an isotropic-equivalent luminosity-like quantity (erg/s) by this to get
            a flux-like quantity (erg/s/cm^2).
        """
        return self._inv_fourpi_dl2

    def _cosmo_photon_rate_scale(self) -> float:
        """
        Scale factor for converting isotropic-equivalent photon rate to observed photon flux rate.

        Convention implemented:
        - photon arrival rate is time-dilated by (1+z)
        - geometric area uses comoving transverse distance D_M

        Ndot_obs = Ndot_iso / (4π D_M^2 (1+z))

        Returns
        -------
        float
            Multiply a photon-rate-like quantity (counts/s) by this to get counts/s/cm^2.
        """
        return self._inv_fourpi_dm2 / self._one_plus_z

    def _cosmo_photon_spectrum_scale(self) -> float:
        """
        Scale factor for converting isotropic-equivalent photon spectrum (counts/s/keV) to observed.

        Convention implemented:
        - For dN/(dt dE), the dt and dE redshift factors cancel when converting to observer variables.
        - geometric area uses comoving transverse distance D_M

        (dN/dt/dE)_obs = (dN/dt/dE)_iso / (4π D_M^2)

        Returns
        -------
        float
            Multiply a photon-spectrum-like quantity (counts/s/keV) by this to get counts/s/keV/cm^2.
        """
        return self._inv_fourpi_dm2

    def _cosmo_energy_spectrum_density_scale(self, frame: FrameType) -> float:
        """
        Scale factor for converting isotropic-equivalent energy spectrum density to observed flux density.

        If you have L_E (erg/s/keV) vs emitted energy E_emit, then the usual observer-frame flux
        density F_Eobs obeys a (1+z) factor because dE transforms.

        For 'observer' frame outputs, apply:
            F_Eobs(E_obs) = L_Eemit(E_emit=(1+z)E_obs) / (4π D_L^2 * (1+z))

        For 'source' frame outputs with output='flux', no extra (1+z) is applied because the axis
        is not being transformed to observer energy.

        Returns
        -------
        float
            Multiply L_E by this factor to get F_E in the requested frame.
        """
        if frame == "observer":
            return self._inv_fourpi_dl2 / self._one_plus_z
        return self._inv_fourpi_dl2

    def create_obs_id(self, id: str) -> str:
        """
        A convenience function to create the observation id which is used to specify the id that the user provides for
        the MCRaT simulation that is being observed, the observer viewing angle, and the detector location

        :param id: string to denote a unique identifier that is used with the location of the observer to create a unique
            event file name
        :return: string of the created event file name
        """
        if self.hydrosim_dim == 2:
            return (
                str(id)
                + "_"
                + "%.2e" % self.r_observer
                + "_"
                + str(self.theta_observer)
            )
        else:
            return (
                str(id)
                + "_"
                + "%.2e" % self.r_observer
                + "_"
                + str(self.theta_observer)
                + "_"
                + str(self.phi_observer)
            )

    def load_instrument(self, instrument_object: Instrument) -> None:
        """
        Function that loads in an Instrument object that defines spectral, light curve, and polarization energy ranges

        :param instrument_object: An Instrument object that has been created with the user specified energy ranges
        :return: None
        """
        self.loaded_instrument_name = instrument_object.name
        if instrument_object.spectral_energy_range is not None:
            self.instrument_spectral_energy_range = (
                instrument_object.spectral_energy_range.value
            )
            # self.instrument_spectral_energy_unit = instrument_object.spectral_energy_unit
            self.instrument_spectral_energy_unit = (
                instrument_object.spectral_energy_range.unit
            )
        else:
            self.instrument_spectral_energy_range = None
            self.instrument_spectral_energy_unit = None

        if instrument_object.lightcurve_energy_range is not None:
            self.instrument_lightcurve_energy_range = (
                instrument_object.lightcurve_energy_range.value
            )
            # self.instrument_lightcurve_energy_unit = instrument_object.lightcurve_energy_unit
            self.instrument_lightcurve_energy_unit = (
                instrument_object.lightcurve_energy_range.unit
            )
        else:
            self.instrument_lightcurve_energy_range = None
            self.instrument_lightcurve_energy_unit = None

        if instrument_object.polarization_energy_range is not None:
            self.instrument_polarization_energy_range = (
                instrument_object.polarization_energy_range.value
            )
            # self.instrument_polarization_energy_unit = instrument_object.polarization_energy_unit
            self.instrument_polarization_energy_unit = (
                instrument_object.polarization_energy_range.unit
            )
        else:
            self.instrument_polarization_energy_range = None
            self.instrument_polarization_energy_unit = None

        self.is_instrument_loaded = True

    def unload_instrument(self) -> None:
        """
        Function that unloads a previously loaded instrument and prevents its energy ranges from being used.
        The class then goes back to defaulting to calculating energy integrated quantities, unless energy range is passed
        to each method of the class.
        :return: None
        """
        self.is_instrument_loaded = False
        self.loaded_instrument_name = ""
        self.instrument_spectral_energy_range = None
        self.instrument_spectral_energy_unit = None
        self.instrument_lightcurve_energy_range = None
        self.instrument_lightcurve_energy_unit = None
        self.instrument_polarization_energy_range = None
        self.instrument_polarization_energy_unit = None

    def save_event_file(
            self, id: str, save_directory: Optional[str] = None, appendfile: bool = False
        ) -> None:

        """
        Save observed photons into text file. this allows the user to simply read this file in the future by providing
        the unique id and the directory where the event file is located.

        :param id: string which is the unique identifier that is combined with the observer location to create a unique
            event filename
        :param save_directory: None or string to denote the directory where the event file should be saved. The default
            of None means that the file will be saved in the current working directory
        :param appendfile: Future development! Boolean to denote if the code should append data to this file if it
            already exists.
        :return: None
        """
        obs_id = self.create_obs_id(id)
        file_name = obs_id + ".evt"

        if save_directory is None:
            dir = curdir()
        else:
            dir = save_directory

        outarr = np.zeros([self.total_observed_photons, 20], dtype=object)
        outarr[:, 0] = self.detected_photons.r0
        outarr[:, 1] = self.detected_photons.r1
        outarr[:, 2] = self.detected_photons.r2
        outarr[:, 3] = self.detected_photons.p0
        outarr[:, 4] = self.detected_photons.p1
        outarr[:, 5] = self.detected_photons.p2
        outarr[:, 6] = self.detected_photons.p3
        outarr[:, 7] = self.detected_photons.weight
        outarr[:, 8] = self.detected_photons.scatterings
        outarr[:, 9] = self.detected_photons.file_index
        outarr[:, 10] = self.detected_photons.detection_time

        if self.read_comv:
            outarr[:, 11] = self.detected_photons.comv_p0
            outarr[:, 12] = self.detected_photons.comv_p1
            outarr[:, 13] = self.detected_photons.comv_p2
            outarr[:, 14] = self.detected_photons.comv_p3
        else:
            outarr[:, 11] = np.zeros(self.detected_photons.r0.size)
            outarr[:, 12] = np.zeros(self.detected_photons.r0.size)
            outarr[:, 13] = np.zeros(self.detected_photons.r0.size)
            outarr[:, 14] = np.zeros(self.detected_photons.r0.size)

        if self.read_stokes:
            outarr[:, 15] = self.detected_photons.s0
            outarr[:, 16] = self.detected_photons.s1
            outarr[:, 17] = self.detected_photons.s2
            outarr[:, 18] = self.detected_photons.s3
        else:
            outarr[:, 15] = np.zeros(self.detected_photons.r0.size)
            outarr[:, 16] = np.zeros(self.detected_photons.r0.size)
            outarr[:, 17] = np.zeros(self.detected_photons.r0.size)
            outarr[:, 18] = np.zeros(self.detected_photons.r0.size)

        if self.read_type:
            outarr[:, 19] = self.detected_photons.photon_type
        else:
            outarr[:, 19] = np.zeros(self.detected_photons.r0.size)

        np.savetxt(
            dir + file_name,
            outarr,
            fmt="%.18e %.18e %.18e %.18e %.18e %.18e %.18e %.18e %d %d %.18e %.18e %.18e %.18e %.18e %.18e %.18e %.18e %.18e %s",
        )

    def read_event_file(self, obs_id: str, directory: Optional[str] = None) -> None:
        """
        function to read in an event file

        :param obs_id: string unique event file name for the event file that should be loaded. Should exclude the '.evt' ending.
        :param directory: None or string that denotes the directory that contains the event file of interest. None denotes that the
            file exists in the current working directory.
        :return: None
        """
        if directory is None:
            dir = curdir()
        else:
            dir = directory

        (
            r0,
            r1,
            r2,
            p0,
            p1,
            p2,
            p3,
            weight,
            scatterings,
            file_index,
            t_detect,
            comv_p0,
            comv_p1,
            comv_p2,
            comv_p3,
            s0,
            s1,
            s2,
            s3,
        ) = np.loadtxt(dir + obs_id + ".evt", unpack=True, usecols=np.arange(0, 19))
        pt = np.loadtxt(
            dir + obs_id + ".evt", unpack=True, usecols=[19], dtype="|S15"
        ).astype(str)

        if np.sum(comv_p0) == 0:
            self.read_comv = False
        else:
            self.read_comv = True

        if np.sum(s0) == 0:
            self.read_stokes = False
        else:
            self.read_stokes = True

        try:
            if np.int_(pt).sum() == 0:
                self.read_type = False
                pt = np.full(weight.size, None)
        except ValueError:
            self.read_type = True

        self.detected_photons = ObservedPhotonList(
            r0,
            r1,
            r2,
            p0,
            p1,
            p2,
            p3,
            weight,
            scatterings,
            file_index,
            t_detect,
            comv_p0=comv_p0,
            comv_p1=comv_p1,
            comv_p2=comv_p2,
            comv_p3=comv_p3,
            s0=s0,
            s1=s1,
            s2=s2,
            s3=s3,
            photon_type=pt,
        )

    def _select_photons(
            self,
            times: TimeRange,
            photon_type: Optional[str] = None,
            energy_range: Optional[Sequence[float]] = None,
            energy_unit: unit.Unit = unit.keV,
            calc_comv: bool = False,
            frame: FrameType = "source",
        ) -> Tuple[IntArray]:
        """
        Select photons in a given time and energy interval, with optional
        filtering by photon type.

        Time and (lab-frame) energy cuts can be specified either in the
        source frame or the observer frame. Internally, all selections are
        performed in the source frame.

        Parameters
        ----------
        times : array-like
            Two-element array-like ``[t_min, t_max]`` giving the time interval
            in the requested `frame`.
        photon_type : str or None, optional
            If given, restrict selection to photons with this type label as
            defined by the MCRaT simulation.
        energy_range : array-like or None, optional
            Two-element array-like ``[E_min, E_max]`` giving lab-frame
            energy cuts in the requested `frame`. If `None`, no energy
            selection is applied.
        energy_unit : `~astropy.units.Unit`, optional
            Unit of `energy_range` and of the internal energy cuts.
        calc_comv : bool, optional
            If `True`, energy cuts are applied in the comoving frame using
            `get_comv_energies`; no cosmological conversion is applied.
            If `False`, cuts are applied in the lab frame with appropriate
            redshift handling.
        frame : {'source', 'observer'}, optional
            Interpretation of `times` and (lab-frame) `energy_range`.

        Returns
        -------
        idx : ndarray
            Index array of photons that satisfy the time, type, and energy
            selections, suitable for direct indexing into `detected_photons`.
        """

        frame = str(frame).lower()
        if frame not in ("source", "observer"):
            raise ValueError("frame must be 'source' or 'observer'.")

        # Convert interval to source frame for selection
        t_src = self._time_to_source(np.asarray(times, dtype=float), frame)

        # Energy selection: only apply cosmological conversion for lab-frame energies
        e_range_src = energy_range
        if (energy_range is not None) and (not calc_comv):
            e_range_src = self._energy_to_source(energy_range, frame)

        if e_range_src is not None:
            if calc_comv:
                ph_energy = self.detected_photons.get_comv_energies(unit=energy_unit)
            else:
                ph_energy = self.detected_photons.get_energies(unit=energy_unit)

        if photon_type is None:
            if e_range_src is None:
                idx = np.where(
                    (self.detected_photons.detection_time >= t_src[0])
                    & (self.detected_photons.detection_time < t_src[1])
                    & (~np.isnan(self.detected_photons.s0))
                )
            else:
                idx = np.where(
                    (self.detected_photons.detection_time >= t_src[0])
                    & (self.detected_photons.detection_time < t_src[1])
                    & (~np.isnan(self.detected_photons.s0))
                    & (ph_energy >= e_range_src[0])
                    & (ph_energy < e_range_src[1])
                )
        else:
            if e_range_src is None:
                idx = np.where(
                    (self.detected_photons.detection_time >= t_src[0])
                    & (self.detected_photons.detection_time < t_src[1])
                    & (~np.isnan(self.detected_photons.s0))
                    & (self.detected_photons.photon_type == photon_type)
                )
            else:
                idx = np.where(
                    (self.detected_photons.detection_time >= t_src[0])
                    & (self.detected_photons.detection_time < t_src[1])
                    & (~np.isnan(self.detected_photons.s0))
                    & (self.detected_photons.photon_type == photon_type)
                    & (ph_energy >= e_range_src[0])
                    & (ph_energy < e_range_src[1])
                )

        return idx

    def _time_iterator(
            self,
            times: Sequence[float],
            lc_unit: unit.Unit,
            photon_type: Optional[str] = None,
            energy_range: Optional[Sequence[float]] = None,
            energy_unit: unit.Unit = unit.keV,
            fit_spectrum: bool = False,
            spectrum_energy_range: Optional[Sequence[float]] = [10**-7, 10**5],
            spectrum_delta_energy: float = 1.25,
            spectrum_energy_unit: unit.Unit = unit.keV,
            spectral_sample_num: int = 10 ** 3,
            frame: FrameType = "source",
            output: OutputType = "iso",
        ) -> Tuple[
            FloatArray,  # lc
            FloatArray,  # lc_err
            FloatArray,  # ph_num
            FloatArray,  # num_scatt
            FloatArray,  # pol_deg
            FloatArray,  # stokes_i
            FloatArray,  # stokes_q
            FloatArray,  # stokes_u
            FloatArray,  # stokes_v
            FloatArray,  # pol_angle
            FloatArray,  # pol_err
            FloatArray,  # fit
            FloatArray,  # fit_error
            npt.NDArray[np.str_],  # model_use
        ]:

        """
        Iterate over time bins and compute light-curve and time-resolved
        polarization (and optionally spectra) in each bin.

        See Also
        --------
        _lightcurve_calc : Public wrapper that also applies the geometric
            solid-angle correction.
        lightcurve : High-level user-facing interface.

        :param times: array of time bin edges
        :param lc_unit: astropy unit of the calculated light curve. Can only be erg/s or counts/s.
        :param photon_type: Default None or a string denoting a photon type of interest. (See MCRaT documentation for each photon type)
        :param energy_range: None or array of energy bin edges for the energy range of interest. None means that there
            will be no energy cuts made
        :param energy_unit: Default keV or any astropy units that denote the unit of the energy range that is specified
        :param fit_spectrum: Default False. Boolean to denote if the spectra collected in each energy bin should be fit
            with the Band and cutoff power law (COMP) functions. There can be no photon type cuts made for the spectral fits
        :param spectrum_energy_range: None or array of energy bin edges for the energy range where the fitting will be done.
            None means that there will be no energy cuts made. If there is an instrument loaded then the spectral energy limits
            specified in the instrument will automatically be used.
        :param spectrum_delta_energy: The energy bin width
        :param spectrum_energy_unit: The astropy unit denoting the units of the energy range bin edges
        :param spectral_sample_num: The number of bootstrap samples that should be taken to determine errors on the
            fitted spectral parameters
        :param frame: {'source','observer'}
            Interpretation of time and energy selections.
        :param output: {'iso','flux'}
            'iso' produces isotropic-equivalent output.
            'flux' returns flux-like values per cm^2 (requires z>0).
        :return: numpy arrays for the various mock observable quantities of interest.
        """

        frame, output = self._validate_frame_output(frame, output)

        times = np.asarray(times, dtype=float)

        pol_deg = np.empty(times.size) * np.nan
        pol_angle = np.empty(times.size) * np.nan
        stokes_i = (
            np.empty(times.size) * np.nan
        )  # should always be one but keep it as a check of the MCRaT code
        stokes_q = np.empty(times.size) * np.nan
        stokes_u = np.empty(times.size) * np.nan
        stokes_v = (
            np.empty(times.size) * np.nan
        )  # should always be zero, but including it for potential future use
        pol_err = np.empty((times.size, 2)) * np.nan
        lc = np.zeros(times.size)  # *np.nan
        lc_err = np.empty(times.size) * np.nan
        ph_num = np.empty(times.size) * np.nan
        num_scatt = np.zeros(times.size) * np.nan
        fit = np.zeros((times.size, 4)) * np.nan
        fit_error = np.zeros((times.size, 3)) * np.nan
        model_use = np.array([""] * times.size)

        for i in range(times.size - 1):
            # apply various constraints
            idx = self._select_photons(
                [times[i], times[i + 1]],
                photon_type=photon_type,
                energy_range=energy_range,
                energy_unit=energy_unit,
                calc_comv=False,
                frame=frame,
            )

            if idx[0].size > 0:
                # Compute source-frame bin width (even if frame='observer', selection is done in source times)
                t_src_edges = self._time_to_source(
                    np.array([times[i], times[i + 1]]), frame
                )
                dt_src = t_src_edges[1] - t_src_edges[0]

                if lc_unit == unit.erg / unit.s:
                    # Energy is always taken from source photon energies; if frame='observer', the band selection was shifted.
                    e_src = self.detected_photons.get_energies(unit=unit.erg)[idx]
                    lc_val_iso = (
                        np.sum(self.detected_photons.weight[idx] * e_src) / dt_src
                    )
                elif lc_unit == unit.count / unit.s:
                    lc_val_iso = np.sum(self.detected_photons.weight[idx]) / dt_src
                else:
                    raise UnitsError(
                        "The light curve unit can only be set as erg/s or count/s currently."
                    )

                lc_err_iso = (
                    np.sqrt(
                        np.mean(self.detected_photons.weight[idx] ** 2)
                        / np.mean(self.detected_photons.weight[idx]) ** 2
                    )
                    * lc_val_iso
                    / np.sqrt(idx[0].size)
                )

                lc[i] = lc_val_iso
                lc_err[i] = lc_err_iso
                ph_num[i] = idx[0].size
                num_scatt[i] = np.average(
                    self.detected_photons.scatterings[idx],
                    weights=self.detected_photons.weight[idx],
                )

                if self.read_stokes:
                    (
                        stokes_i[i],
                        stokes_q[i],
                        stokes_u[i],
                        stokes_v[i],
                        pol_deg[i],
                        pol_angle[i],
                        pol_err[i, 0],
                        pol_err[i, 1],
                    ) = self._calc_polarization(
                        self.detected_photons.s0[idx],
                        self.detected_photons.s1[idx],
                        self.detected_photons.s2[idx],
                        self.detected_photons.s3[idx],
                        self.detected_photons.weight[idx],
                    )

                if fit_spectrum:
                    # Time-resolved spectra are computed in the same requested frame/output.
                    spect_dict = self.spectrum(
                        times[i],
                        times[i + 1],
                        spectrum_unit=unit.count / unit.s / unit.keV,
                        energy_range=(spectrum_energy_range * spectrum_energy_unit),
                        delta_energy=(spectrum_delta_energy * spectrum_energy_unit),
                        energy_bins=None,
                        photon_type=None,
                        fit_spectrum=True,
                        sample_num=spectral_sample_num,
                        calc_comv=False,
                        frame=frame,
                        output=output,
                    )
                    fit[i, :] = (
                        spect_dict["fit"]["alpha"],
                        spect_dict["fit"]["beta"],
                        spect_dict["fit"]["break_energy"]
                        .to(spectrum_energy_unit)
                        .value,
                        spect_dict["fit"]["normalization"],
                    )
                    fit_error[i, :] = (
                        spect_dict["fit_errors"]["alpha_errors"],
                        spect_dict["fit_errors"]["beta_errors"],
                        spect_dict["fit_errors"]["break_energy_errors"]
                        .to(spectrum_energy_unit)
                        .value,
                    )
                    model_use[i] = spect_dict.get("model_use", "")

            # Cosmology conversion to flux if requested
        if output == "flux":
            if lc_unit == unit.erg / unit.s:
                scale = self._cosmo_energy_flux_scale()
            else:
                scale = self._cosmo_photon_rate_scale()

            lc = lc * scale
            lc_err = lc_err * scale

        return (
            lc,
            lc_err,
            ph_num,
            num_scatt,
            pol_deg,
            stokes_i,
            stokes_q,
            stokes_u,
            stokes_v,
            pol_angle,
            pol_err,
            fit,
            fit_error,
            model_use,
        )

    def _solid_angle(self) -> float:
        """
        Calculate the solid angle geometric factor to make the observations isotropic equivalent quantities.

        :return: None
        """
        if self.hydrosim_dim == 2:  # include this factor in the spectra
            factor = (
                2
                * np.pi
                * (
                    np.cos(
                        np.deg2rad(
                            self.theta_observer - self.acceptancetheta_observer / 2.0
                        )
                    )
                    - np.cos(
                        np.deg2rad(
                            self.theta_observer + self.acceptancetheta_observer / 2.0
                        )
                    )
                )
            )
        elif self.hydrosim_dim == 3:
            # this isnt fully implemented yet but is is added on for future support
            factor = np.deg2rad(self.acceptancephi_observer) * (
                np.cos(
                    np.deg2rad(
                        self.theta_observer - self.acceptancetheta_observer / 2.0
                    )
                )
                - np.cos(
                    np.deg2rad(
                        self.theta_observer + self.acceptancetheta_observer / 2.0
                    )
                )
            )

        return factor

    def _lightcurve_calc(
        self,
        times,
        lc_unit,
        photon_type=None,
        energy_range=None,
        energy_unit=unit.keV,
        fit_spectrum=False,
        spectral_sample_num=1e4,
        frame="source",
        output="iso",
    ):
        """
        Compute an isotropic-equivalent light curve and time-resolved
        polarization over a set of time bins.

        This is a thin wrapper around :meth:`_time_iterator` that additionally
        applies the geometric solid-angle factor corresponding to the
        observer's acceptance cone.

        :param times:  array of time bin edges
        :param lc_unit: astropy unit of the calculated light curve. Can only be erg/s or counts/s.
        :param photon_type: Default None or a string denoting a photon type of interest. (See MCRaT documentation for each photon type)
        :param energy_range: None or array of energy bin edges for the energy range of interest. None means that there
            will be no energy cuts made.
        :param energy_unit: Default keV or any astropy units that denote the unit of the energy range that is specified
        :param fit_spectrum: Default False. Boolean to denote if the spectra collected in each energy bin should be fit
            with the Band and cutoff power law (COMP) functions. There can be no photon type cuts made for the spectral fits.
            If set to True, the default energy range for spectral fitting is from 8-40e3 keV (see
            set_spectral_fit_parameters() method), otherwise an instrument needs to be loaded to change these defaults.
        :param spectrum_energy_range: None or array of energy bin edges for the energy range where the fitting will be done.
        :param spectral_sample_num: The number of bootstrap samples that should be taken to determine errors on the
            fitted spectral parameters
        :param frame: {'source','observer'}
            Interpretation of time and energy selections.
        :param output: {'iso','flux'}
            'iso' produces isotropic-equivalent output.
            'flux' returns flux-like values per cm^2 (requires z>0).

        :return: numpy arrays for the various mock observable quantities of interest.
        """

        (
            lc,
            lc_err,
            ph_num,
            num_scatt,
            pol_deg,
            stokes_i,
            stokes_q,
            stokes_u,
            stokes_v,
            pol_angle,
            pol_err,
            fit,
            fit_errors,
            model_use,
        ) = self._time_iterator(
            times,
            lc_unit,
            photon_type=photon_type,
            energy_range=energy_range,
            energy_unit=energy_unit,
            fit_spectrum=fit_spectrum,
            spectral_sample_num=spectral_sample_num,
            frame=frame,
            output=output,
        )

        # apply solid angle correction. Note that the cosmological correction is applied in _time_iterator
        factor = self._solid_angle()
        lc = lc / factor
        lc_err = lc_err / factor

        return (
            lc,
            lc_err,
            ph_num,
            num_scatt,
            pol_deg,
            stokes_i,
            stokes_q,
            stokes_u,
            stokes_v,
            pol_angle,
            pol_err,
            fit,
            fit_errors,
            model_use,
        )

    @unit.quantity_input(energy_range=["energy", "length"])
    def lightcurve(
            self,
            time_start: float = 0.0,
            time_end: float = 0.0,
            dt: float = 0.0,
            time_array: Optional[Sequence[float]] = None,
            lc_unit: unit.Unit = unit.erg / unit.s,
            photon_type: Optional[str] = None,
            energy_range: Optional[EnergyRange] = None,
            variable_t_bins: bool = False,
            fit_spectrum: bool = False,
            spectral_sample_num: int = 10 ** 4,
            frame: FrameType = "source",
            output: OutputType = "iso",
        ) -> Dict[str, Any]:
        """
        Calculate a mock light curve and associated time-resolved quantities.

        The light curve is computed either on uniform bins defined by
        ``time_start``, ``time_end``, and ``dt``, or on user-specified bins
        given by `time_array`. Optionally, Bayesian blocks can be used to
        construct adaptive time bins.

        If frame=observer, time and energy cuts are converted to the lab frame and are applied
        to the observed photons in that frame.

        Parameters
        ----------
        time_start : float, optional
            Start time of the light curve in seconds (requested `frame`).
        time_end : float, optional
            End time of the light curve in seconds (requested `frame`).
        dt : float, optional
            Uniform time-bin width in seconds, if `time_array` is not supplied.
        time_array : array-like, optional
            Array of time-bin edges. If provided, `time_start`, `time_end`,
            and `dt` are ignored.
        lc_unit : `~astropy.units.Unit`, optional
            Output unit of the light curve. Must be either ``erg/s`` or
            ``count/s``.
        photon_type : str or None, optional
            If given, restrict all quantities to photons of this type.
        energy_range : `~astropy.units.Quantity` or None, optional
            Two-element array-like ``[E_min, E_max]`` defining the lab-frame
            energy band. If `None`, no energy cuts are applied unless an
            `Instrument` is loaded with a light-curve bandpass.
        variable_t_bins : bool, optional
            If `True`, use Bayesian blocks to define variable-width time bins
            based on an initial uniform-binned light curve.
        fit_spectrum : bool, optional
            If `True`, perform Band/COMP spectral fitting in each time bin
            using :meth:`spectrum`. Requires that spectral fit parameters
            have been set with :meth:`set_spectral_fit_parameters`.
        spectral_sample_num : int, optional
            Number of bootstrap samples used when estimating spectral fit
            parameter uncertainties.
        frame : {'source', 'observer'}, optional
            Interpretation of `time_start`, `time_end`, `dt`, and `time_array`.
        output : {'iso', 'flux'}, optional
            If 'iso', return isotropic-equivalent luminosities. If 'flux',
            convert to flux-like units at redshift `z` using the configured
            cosmology.

        Returns
        -------
        lc_dict : dict
            Dictionary containing light-curve arrays and associated metadata.
            Keys include 'lightcurve', 'lightcurve_errors', 'ph_num',
            'num_scatt', 'times', 'theta_observer', 'frame', 'output', 'z',
            and, if available, polarization and spectral-fit quantities.
        """

        frame, output = self._validate_frame_output(frame, output)

        if (lc_unit != unit.erg / unit.s) & (lc_unit != unit.count / unit.s):
            raise UnitsError(
                "The light curve unit can only be set as erg/s or counts/s currently."
            )

        # see if an instrument has been loaded and if the energy range parameter is none, if energy_range!=None then
        # we use the explicitly defined energy_range
        if (
            self.is_instrument_loaded
            and energy_range is None
            and self.instrument_lightcurve_energy_range is not None
        ):
            # load the instrumental constraints
            energy_range = self.instrument_lightcurve_energy_range
            energy_unit = self.instrument_lightcurve_energy_unit
        else:
            if energy_range is None:
                energy_unit = unit.keV
            else:
                energy_unit = energy_range.unit
                energy_range = energy_range.value

        # Build time edges in requested frame, then convert to source for computation where needed
        if variable_t_bins:
            if (time_start + time_end + dt == 0) and time_array is not None:
                test_times = time_array
            else:
                test_times = np.arange(time_start, time_end, dt)

            test_times = self._time_to_source(test_times, frame)

            data_init = self._lightcurve_calc(
                test_times,
                lc_unit,
                photon_type=photon_type,
                energy_range=energy_range,
                energy_unit=energy_unit,
                fit_spectrum=False,
                spectral_sample_num=spectral_sample_num,
                frame=frame,
                output=output,
            )

            lc_init = data_init[0]
            lc_err_init = data_init[1]

            times = bayesian_blocks(
                test_times[~np.isnan(lc_err_init)],
                lc_init[~np.isnan(lc_err_init)],
                sigma=lc_err_init[~np.isnan(lc_err_init)],
                fitness="measures",
            )

            if (time_start + time_end + dt == 0) and time_array is not None:
                if times[-1] < test_times[-1]:
                    times[-1] = test_times[-1]

                if times[0] > test_times[0]:
                    times[0] = test_times[0]
            else:
                if times[-1] < time_end:
                    times[-1] = time_end

                if times[0] > time_start:
                    times[0] = time_start

        else:
            if (time_start + time_end + dt == 0) and time_array is not None:
                times = time_array
            else:
                times = np.arange(time_start, time_end, dt)

        (
            lc,
            lc_err,
            ph_num,
            num_scatt,
            pol_deg,
            stokes_i,
            stokes_q,
            stokes_u,
            stokes_v,
            pol_angle,
            pol_err,
            fit,
            fit_errors,
            model_use,
        ) = self._lightcurve_calc(
            times,
            lc_unit,
            photon_type=photon_type,
            energy_range=energy_range,
            energy_unit=energy_unit,
            fit_spectrum=fit_spectrum,
            spectral_sample_num=spectral_sample_num,
            frame=frame,
            output=output,
        )

        # if output= flux add cm^-2 to the lc_unit
        if output == "flux":
            lc_unit /= self._dl.unit**2

        # return lc, lc_err, ph_num, num_scatt, pol_deg, stokes_i, stokes_q, stokes_u, stokes_v, pol_angle, pol_err, fit, fit_errors, model_use, times
        lc_dict = dict(
            lightcurve=lc * lc_unit,
            lightcurve_errors=lc_err * lc_unit,
            ph_num=ph_num * unit.dimensionless_unscaled,
            num_scatt=num_scatt * unit.dimensionless_unscaled,
            times=times * unit.s,
            theta_observer=self.theta_observer * unit.deg,
            frame=frame,
            output=output,
            z=self.z,
        )

        if self.read_stokes:
            lc_dict["pol_deg"] = pol_deg * unit.dimensionless_unscaled
            lc_dict["stokes_i"] = stokes_i * unit.dimensionless_unscaled
            lc_dict["stokes_q"] = stokes_q * unit.dimensionless_unscaled
            lc_dict["stokes_u"] = stokes_u * unit.dimensionless_unscaled
            lc_dict["stokes_v"] = stokes_v * unit.dimensionless_unscaled
            lc_dict["pol_angle"] = pol_angle * unit.deg
            lc_dict["pol_deg_errors"] = pol_err[:, 0] * unit.dimensionless_unscaled
            lc_dict["pol_angle_errors"] = pol_err[:, 1] * unit.deg

        if fit_spectrum:
            lc_dict["fit"] = dict(
                alpha=fit[:, 0],
                beta=fit[:, 1],
                break_energy=fit[:, 2] * energy_unit,
                normalization=fit[:, 3],
            )
            lc_dict["fit_errors"] = dict(
                alpha_errors=fit_errors[:, 0],
                beta_errors=fit_errors[:, 1],
                break_energy_errors=fit_errors[:, 2] * energy_unit,
            )
            lc_dict["model_use"] = model_use

        return lc_dict

    def _energy_iterator(
            self,
            time_min: float,
            time_max: float,
            spectrum_unit: unit.Unit,
            energy_min: FloatArray,
            energy_max: FloatArray,
            energy_unit: unit.Unit = unit.keV,
            photon_type: Optional[str] = None,
            calc_comv: bool = False,
            frame: FrameType = "source",
            output: OutputType = "iso",
            integrated: bool = False,
        ) -> Tuple[
            FloatArray,  # spectrum
            FloatArray,  # spectrum_error
            FloatArray,  # ph_num
            FloatArray,  # num_scatt
            FloatArray,  # pol_deg
            FloatArray,  # stokes_i
            FloatArray,  # stokes_q
            FloatArray,  # stokes_u
            FloatArray,  # stokes_v
            FloatArray,  # pol_angle
            FloatArray,  # pol_err
    ]:

        """
        Iterates over a range of energies to calculate spectra and energy dependent polarization.
        Normalizes spectrum by the solid angle subtended by the detector to get isotropic equivalent values.

        :param time_min: min time in seconds to get the spectrum for
        :param time_max: max time in seconds to get the spectrum for
        :param spectrum_unit: astropy unit of the constructed spectrum. the units can only be erg/s/energy_unit or
            counts/s/energy_unit as of now.
        :param energy_min: min energy of the constructed spectrum
        :param energy_max: max energy of the constructed spectrum
        :param energy_unit: astropy unit of the energy_min and energy_max parameters
        :param photon_type: Default None or a string denoting a photon type of interest. (See MCRaT documentation for each photon type)
            The spectrum will be constructed for only photons of this type.
        :param calc_comv: Default False. Boolean to denote if the energy range cuts should be determined from the lab
            frame energy of the photons or the comoving frame energy of the photons
        :param frame: {'source','observer'}
            Interpretation of time and energy selections.
        :param output: {'iso','flux'}
            'iso' produces isotropic-equivalent output.
            'flux' returns flux-like values per cm^2 (requires z>0).
        :param integrated: Default False. Boolean to denote if the produced spectrum has differential or integrated units
            erg/s/energy_unit versus erg/s


        :return: numpy arrays for the various mock observable quantities of interest.
        """
        frame, output = self._validate_frame_output(frame, output)

        # Convert time bounds to source frame
        t_src = self._time_to_source(np.array([time_min, time_max], dtype=float), frame)
        tmin_src, tmax_src = t_src[0], t_src[1]

        # Convert energy bounds to source frame (lab energies only)
        # the energy bin widths are different in the source versus observer frames
        e_min_src = np.asarray(energy_min, dtype=float)
        e_max_src = np.asarray(energy_max, dtype=float)
        if (frame == "observer") and (not calc_comv):
            e_min_src = self._energy_to_source(e_min_src, frame=frame)
            e_max_src = self._energy_to_source(e_max_src, frame=frame)

        delta_energy_src = e_max_src - e_min_src
        delta_t_src = tmax_src - tmin_src

        spectrum = np.zeros(e_max_src.size)
        spectrum_error = np.zeros(e_max_src.size)

        pol_deg = np.empty(e_max_src.size) * np.nan
        pol_angle = np.empty(e_max_src.size) * np.nan
        stokes_i = np.empty(e_max_src.size) * np.nan
        stokes_q = np.empty(e_max_src.size) * np.nan
        stokes_u = np.empty(e_max_src.size) * np.nan
        stokes_v = np.empty(e_max_src.size) * np.nan
        pol_err = np.empty((e_max_src.size, 2)) * np.nan

        num_scatt = np.zeros(e_max_src.size)
        ph_num = np.zeros(e_max_src.size)

        for i in range(e_max_src.size):
            # select_photons converts the times to
            idx = self._select_photons(
                [tmin_src, tmax_src],
                photon_type=photon_type,
                energy_range=[e_min_src[i], e_max_src[i]],
                energy_unit=energy_unit,
                calc_comv=calc_comv,
                frame="source",  # already converted above
            )

            if idx[0].size > 0:
                if "erg" in spectrum_unit.to_string():
                    if not calc_comv:
                        e_src = self.detected_photons.get_energies(unit=unit.erg)[idx]
                    else:
                        e_src = self.detected_photons.get_comv_energies(unit=unit.erg)[
                            idx
                        ]

                    spectrum[i] = (
                        np.sum(self.detected_photons.weight[idx] * e_src)
                        / delta_energy_src[i]
                        / delta_t_src
                    )
                elif "ct" in spectrum_unit.to_string():
                    spectrum[i] = (
                        np.sum(self.detected_photons.weight[idx])
                        / delta_energy_src[i]
                        / delta_t_src
                    )
                else:
                    raise UnitsError("Spectrum unit must contain erg or ct.")

                if integrated:
                    # get rid of inclusion of energy bin width
                    spectrum[i] *= delta_energy_src[i]

                spectrum_error[i] = (
                    np.sqrt(
                        np.mean(self.detected_photons.weight[idx] ** 2)
                        / np.mean(self.detected_photons.weight[idx]) ** 2
                    )
                    * spectrum[i]
                    / np.sqrt(idx[0].size)
                )

                ph_num[i] = idx[0].size
                num_scatt[i] = np.average(
                    self.detected_photons.scatterings[idx],
                    weights=self.detected_photons.weight[idx],
                )

                if self.read_stokes:
                    (
                        stokes_i[i],
                        stokes_q[i],
                        stokes_u[i],
                        stokes_v[i],
                        pol_deg[i],
                        pol_angle[i],
                        pol_err[i, 0],
                        pol_err[i, 1],
                    ) = self._calc_polarization(
                        self.detected_photons.s0[idx],
                        self.detected_photons.s1[idx],
                        self.detected_photons.s2[idx],
                        self.detected_photons.s3[idx],
                        self.detected_photons.weight[idx],
                    )

        factor = self._solid_angle()
        spectrum = spectrum / factor
        spectrum_error = spectrum_error / factor

        # Cosmology conversion for flux depending on the units that the user requested
        if output == "flux":
            if "erg" in spectrum_unit.to_string():
                if integrated:
                    scale = self._cosmo_energy_flux_scale()
                else:
                    scale = self._cosmo_energy_spectrum_density_scale(frame)
            else:  # 'ct'
                if integrated:
                    scale = self._cosmo_photon_rate_scale()
                else:
                    scale = self._cosmo_photon_spectrum_scale()

            spectrum *= scale
            spectrum_error *= scale

        return (
            spectrum,
            spectrum_error,
            ph_num,
            num_scatt,
            pol_deg,
            stokes_i,
            stokes_q,
            stokes_u,
            stokes_v,
            pol_angle,
            pol_err,
        )

    @unit.quantity_input(
        energy_range=["energy", "length"],
        delta_energy=["energy", "length"],
        energy_bins=["energy", "length"],
    )
    def spectrum(
            self,
            time_start: float,
            time_end: float,
            spectrum_unit: unit.Unit = unit.erg / unit.s / unit.keV,
            energy_range: EnergyRange = [10 ** -7, 10 ** 5] * unit.keV,
            delta_energy: unit.Quantity = 10 ** 0.1 * unit.keV,
            energy_bins: Optional[unit.Quantity] = None,
            photon_type: Optional[str] = None,
            fit_spectrum: bool = False,
            sample_num: int = 10 ** 4,
            calc_comv: bool = False,
            frame: FrameType = "source",
            output: OutputType = "iso",
            integrated: Optional[bool] = None,
        ) -> Dict[str, Any]:
        """
        Calculate a time-integrated spectrum and energy-resolved quantities
        over a specified time interval. Time and energy cuts are converted to
        the lab frame and are applied to the observed photons in that frame.

        The spectrum can be returned either as a differential quantity
        (per unit energy, e.g. erg/s/keV or ct/s/keV) or as an energy-integrated
        quantity (erg/s or ct/s). If `fit_spectrum=True`, Band or COMP
        models are fit to the counts spectrum within a configurable
        energy range.

        Parameters
        ----------
        time_start, time_end : float
            Start and end times (seconds) of the integration interval in
            the requested `frame`.
        spectrum_unit : `~astropy.units.Unit`, optional
            Desired output unit of the spectrum. Differential spectra must
            include an energy unit in the denominator (e.g. ``erg/s/keV``,
            ``ct/s/keV``). Integrated spectra must not
            (e.g. ``erg/s``, ``ct/s``).
        energy_range : `~astropy.units.Quantity`, optional
            Two-element array-like ``[E_min, E_max]`` specifying the frame
            energy range over which to construct the spectrum. Photons outside
            this range are ignored.
        delta_energy : `~astropy.units.Quantity`, optional
            Scalar energy-bin width used to construct logarithmically spaced
            bins between `energy_range[0]` and `energy_range[1]` if
            `energy_bins` is `None`.
        energy_bins : `~astropy.units.Quantity` or None, optional
            Explicit array of energy-bin edges. If provided, it overrides
            `energy_range` and `delta_energy`.
        photon_type : str or None, optional
            If given, restrict the spectrum to photons of this type.
        fit_spectrum : bool, optional
            If `True`, fit Band and COMP models to the counts spectrum using
            :meth:`spectral_fit`. Only supported for differential count
            spectra (ct/s/keV).
        sample_num : int, optional
            Number of bootstrap samples used to estimate spectral parameter
            uncertainties.
        calc_comv : bool, optional
            If `True`, perform energy cuts in the comoving frame using
            `get_comv_energies`. Otherwise, cuts are in the lab frame.
        frame : {'source', 'observer'}, optional
            Interpretation of `time_start`, `time_end`, and any
            energy ranges.
        output : {'iso', 'flux'}, optional
            If 'iso', return isotropic-equivalent quantities. If 'flux',
            apply cosmological conversion to flux-like units.
        integrated : bool or None, optional
            If `None` (default), inferred from `spectrum_unit`: differential
            for units with energy in the denominator, integrated otherwise.
            If not `None`, must be consistent with `spectrum_unit`.

        Returns
        -------
        spec_dict : dict
            Dictionary with keys including 'spectrum', 'spectrum_errors',
            'ph_num', 'num_scatt', 'energy_bin_center', 'theta_observer',
            'frame', 'output', 'z', and, if Stokes parameters are present,
            polarization quantities. If `fit_spectrum=True`, best-fit
            spectral parameters and errors are also included.
        """

        frame, output = self._validate_frame_output(frame, output)

        # Normalize unit
        spectrum_unit = unit.Unit(spectrum_unit)

        has_per_energy = _has_energy_in_denominator(spectrum_unit)
        inferred_integrated = not has_per_energy  # True for erg/s, False for erg/s/keV

        if integrated is None:
            integrated = inferred_integrated
        else:
            # Enforce consistency if user explicitly passed integrated
            if integrated != inferred_integrated:
                raise UnitsError(
                    "Inconsistent spectrum_unit and integrated flag. "
                    "Differential spectra must have units like erg/s/keV or ct/s/keV; "
                    "integrated spectra must have units like erg/s or ct/s."
                )

        if integrated:
            # Expect erg/s or ct/s–style units
            if ("erg" not in spectrum_unit.to_string()) and (
                "ct" not in spectrum_unit.to_string()
            ):
                raise UnitsError(
                    "For integrated=True, spectrum_unit must be erg/s or ct/s."
                )
        else:
            # Original constraint: must be erg/s/E or ct/s/E
            if ("erg" not in spectrum_unit.to_string()) and (
                "ct" not in spectrum_unit.to_string()
            ):
                raise UnitsError(
                    "Spectrum unit must be erg/s/energy_unit or counts/s/energy_unit for differential spectra."
                )

        if energy_range.unit != delta_energy.unit:
            raise UnitsError(
                "The units of the energy range and the energy bin sizes have to match."
            )

        if (np.sum(self.detected_photons.comv_p0) == 0) and calc_comv:
            raise InputParameterError(
                "The comoving photon data has not been loaded to produce a comoving spectrum."
            )

        if fit_spectrum and integrated:
            raise ValueError(
                "fit_spectrum=True is only supported for differential spectra (ct/s/keV or erg/s/keV)."
            )

        # Instrument defaults (interpretation: in the same frame as this call)
        if (
            self.is_instrument_loaded
            and (np.equal([10**-7, 10**5], energy_range.value).sum() == 2)
            and (self.instrument_spectral_energy_range is not None)
        ):
            energy_unit_use = self.instrument_spectral_energy_unit
            energy_range_vals = np.asarray(
                self.instrument_spectral_energy_range, dtype=float
            )
        else:
            energy_unit_use = energy_range.unit
            energy_range_vals = np.asarray(energy_range.value, dtype=float)

        # Construct energy bins in source frame
        if energy_bins is None:
            log_energy_range = np.log10(energy_range_vals)
            delta_log_energy = np.log10(delta_energy.value)

            energy_min = 10 ** np.arange(
                log_energy_range[0], log_energy_range[1], delta_log_energy
            )
            energy_max = energy_min * 10**delta_log_energy
            energy_bin_center = np.sqrt(energy_min * energy_max)
        else:
            # energy_bins are provided in requested frame
            energy_bins_use = energy_bins.to(energy_unit_use).value

            energy_min = energy_bins_use[:-1].copy()
            energy_max = energy_bins_use[1:].copy()
            energy_bin_center = energy_min + 0.5 * (energy_max - energy_min)

        # The conversions to source frame and selections in that frame are done within this method
        (
            spectrum,
            spectrum_error,
            ph_num,
            num_scatt,
            pol_deg,
            stokes_i,
            stokes_q,
            stokes_u,
            stokes_v,
            pol_angle,
            pol_err,
        ) = self._energy_iterator(
            time_start,
            time_end,
            spectrum_unit,
            energy_min,
            energy_max,
            energy_unit=energy_unit_use,
            photon_type=photon_type,
            calc_comv=calc_comv,
            frame=frame,
            output=output,
            integrated=integrated,
        )

        # The output energy bin centers are in whatever frame the user has specified
        energy_bin_center_out = energy_bin_center

        # Fit spectrum ( requires counts spectrum)
        fit, fit_errors, model_use = np.zeros(4) * np.nan, np.zeros(3) * np.nan, ""
        if fit_spectrum and ("ct" in spectrum_unit.to_string()):
            fit, fit_errors, model_use = self.spectral_fit(
                spectrum,
                spectrum_error,
                ph_num,
                energy_bin_center_out * energy_unit_use,
                sample_num=sample_num,
            )
        elif fit_spectrum:
            raise ValueError(
                "The units of the spectrum needs to be ct/s/energy_unit to fit the spectrum."
            )

        # if output= flux add cm^-2 to the spectrum unit
        if output == "flux":
            spectrum_unit /= self._dl.unit**2

        spec_dict = dict(
            spectrum=spectrum * spectrum_unit,
            spectrum_errors=spectrum_error * spectrum_unit,
            ph_num=ph_num * unit.dimensionless_unscaled,
            num_scatt=num_scatt * unit.dimensionless_unscaled,
            energy_bin_center=energy_bin_center_out * energy_unit_use,
            theta_observer=self.theta_observer * unit.deg,
            frame=frame,
            output=output,
            z=self.z,
        )

        if self.read_stokes:
            spec_dict["pol_deg"] = pol_deg * unit.dimensionless_unscaled
            spec_dict["stokes_i"] = stokes_i * unit.dimensionless_unscaled
            spec_dict["stokes_q"] = stokes_q * unit.dimensionless_unscaled
            spec_dict["stokes_u"] = stokes_u * unit.dimensionless_unscaled
            spec_dict["stokes_v"] = stokes_v * unit.dimensionless_unscaled
            spec_dict["pol_angle"] = pol_angle * unit.deg
            spec_dict["pol_deg_errors"] = pol_err[:, 0] * unit.dimensionless_unscaled
            spec_dict["pol_angle_errors"] = pol_err[:, 1] * unit.deg

        if fit_spectrum and ("ct" in spectrum_unit.to_string()):
            spec_dict["fit"] = dict(
                alpha=fit[0],
                beta=fit[1],
                break_energy=fit[2] * energy_unit_use,
                normalization=fit[3],
            )
            spec_dict["fit_errors"] = dict(
                alpha_errors=fit_errors[0],
                beta_errors=fit_errors[1],
                break_energy_errors=fit_errors[2] * energy_unit_use,
            )
            spec_dict["model_use"] = model_use

        return spec_dict

    @staticmethod
    def _rotate_stokes_to_observer_frame(p1, p2, p3,
                                         s1, s2,
                                         theta_observer_deg, phi_observer_deg,
                                         hydrosim_dim,
                                         rng=None,
                                         axisymmetric_revolve=False,
                                         diagnostic=True):
        """
        Rotate each photon's local-frame Stokes (Q=s1, U=s2) into a single common
        observer basis so that summing Q,U over the azimuthal ring correctly
        cancels for a symmetric source and correctly combines for an asymmetric
        one. Without this, per-photon Q measured relative to each photon's own
        (-phi_hat, -theta_hat) axes fails to cancel over azimuth, producing a
        spurious net Q/U — the frame-summation artefact.

        CONSISTENCY WITH THE MCRaT C CODE
        ---------------------------------
        This routine is now bit-for-bit consistent with the lab-frame Stokes
        convention used in mc_cyclosynch.c (init_bin_stats /
        accumulate_bin_statistics) and mcrat_scattering.c:

          * Stored +Q axis of each photon:  eQ_i   = -phi_hat(theta_i, phi_i)
                                                    = -(z_hat x k_i)/|...|
          * Common reference +Q axis:        eQ_obs = -phi_hat(theta_obs,phi_obs)
                                                    = (z_hat x n_obs)/|...|
          * Rotation angle psi measured RIGHT-HANDED about +k_i from eQ_i to the
            projection of eQ_obs into the photon's transverse plane (matching the
            C stokes_plane_rotation_angle = atan2((eQ_old x eQ_new).k, eQ_old.eQ_new)).
          * Mueller rotation M(+psi) IDENTICAL to the C mullerMatrixRotation:
                Q' = cos(2psi) Q - sin(2psi) U
                U' = sin(2psi) Q + cos(2psi) U

        Convention (MCRaT / Lundman et al. 2014):
          +Q along -phi_hat, -Q along -theta_hat, +U 45 deg CLOCKWISE from +Q,
          chi measured clockwise from +Q toward +U. phi_hat, theta_hat are the
          azimuthal/polar unit vectors of the spherical system whose radial axis
          is the photon momentum k.

        Parameters
        ----------
        p1, p2, p3 : array-like
            3D Cartesian photon momentum components. The per-photon azimuth is
            carried by (p1, p2) and must be numerically resolved (see the
            diagnostic) for the rotation to cancel a spherical source's Q.
        s1, s2 : array-like
            Photon Stokes Q and U in MCRaT's local per-photon frame
            (referenced to -phi_hat(k_i); see note above).
        theta_observer_deg, phi_observer_deg : float
            Observer viewing angles (degrees); phi used only in 3D.
        hydrosim_dim : {2, 3}
            Simulation dimensionality (affects only n_obs construction).
        rng : numpy.random.Generator, optional
            RNG used ONLY when axisymmetric_revolve=True. Pass a seeded
            generator for reproducibility.
        axisymmetric_revolve : bool, optional
            Set True ONLY for genuine 2D axisymmetric data in which every photon
            is stored in a single meridional plane and REPRESENTS a full ring of
            azimuths. Do NOT enable for genuine 3D-propagated data (MCRaT
            propagates photons in full 3D even with 2D hydro): it would overwrite
            real azimuths with random ones.
        diagnostic : bool, optional
            If True, print statistics of the resolved azimuth atan2(p2,p1) and of
            the per-photon rotation angle psi. For a correctly rotated symmetric
            source, mean(psi) ~ 0 and both spread ~uniformly over [-180,180] deg
            (std ~ 104 deg). A mean(psi) pinned near +/-45 deg is the fingerprint
            of a reference-axis error; a tiny azimuth spread means the azimuth is
            numerically unresolved (near-pole observer) and no rotation can
            recover it.

        Returns
        -------
        (s1_common, s2_common) : tuple of ndarray
            Stokes Q and U rotated into the common observer frame.
        """
        if rng is None:
            rng = np.random.default_rng()

        z_hat = np.array([0.0, 0.0, 1.0])

        p1 = np.asarray(p1, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        p3 = np.asarray(p3, dtype=float)

        p = np.vstack([p1, p2, p3])
        pmag = np.linalg.norm(p, axis=0)
        N = pmag.size

        # Guard against zero-magnitude momenta (null/zero-weight photons).
        pmag_safe = np.where(pmag > 0.0, pmag, 1.0)

        # --- Build the per-photon unit propagation vector k -------------------
        if axisymmetric_revolve:
            # Genuine 2D axisymmetric data: each stored photon represents a full
            # ring of azimuths. Revolve to a random azimuth about z, revolving
            # momentum AND (implicitly, via eQ_i = -(z_hat x k)) the Stokes
            # reference axis. Assumes stored Stokes are defined at the stored
            # meridional-plane azimuth.
            p_perp = np.sqrt(p1 ** 2 + p2 ** 2)
            phi_ob = rng.uniform(0.0, 2.0 * np.pi, size=N)
            kx = (p_perp / pmag_safe) * np.cos(phi_ob)
            ky = (p_perp / pmag_safe) * np.sin(phi_ob)
            kz = p3 / pmag_safe
            k = np.vstack([kx, ky, kz])
        else:
            # Genuine 3D data: use the real per-photon momentum direction.
            k = p / pmag_safe

        # --- Observer line-of-sight unit vector n_obs -------------------------
        th = np.deg2rad(theta_observer_deg)
        if hydrosim_dim == 3:
            ph = np.deg2rad(phi_observer_deg)
            n_obs = np.array([np.sin(th) * np.cos(ph),
                              np.sin(th) * np.sin(ph),
                              np.cos(th)])
        else:
            # 2D axisymmetric: observer conventionally in the x-z plane.
            n_obs = np.array([np.sin(th), 0.0, np.cos(th)])

            # --- Photon stored +Q axis: eQ_i = -phi_hat(k) = -(z_hat x k)/|...| ----
            #     (matches mc_cyclosynch.c accumulate_bin_statistics: eQ_i = -e_phi_i)
            eQ_i = -np.cross(z_hat, k, axisa=0, axisb=0).T  # (3, N)
            eQ_norm = np.linalg.norm(eQ_i, axis=0)
            eQ_safe = eQ_norm > 1e-12
            eQ_i[:, eQ_safe] /= eQ_norm[eQ_safe]
            if np.any(~eQ_safe):
                # k (anti)parallel to z_hat: phi_hat undefined. Use x_hat projected
                # perpendicular to k as a well-defined fallback axis. (This branch
                # carries zero net polarisation for a symmetric source anyway.)
                x_hat = np.array([1.0, 0.0, 0.0])
                fb = x_hat[:, None] - np.einsum('i,ij->j', x_hat, k) * k
                fb_norm = np.linalg.norm(fb, axis=0)
                fb_norm = np.where(fb_norm > 1e-12, fb_norm, 1.0)
                fb /= fb_norm
                eQ_i[:, ~eQ_safe] = fb[:, ~eQ_safe]

            # --- Common observer +Q reference axis: eQ_obs = -phi_hat(n_obs) -------
            #     = (z_hat x n_obs)/|...|  (the post-processing analogue of the C
            #     init_bin_stats cache: s->eQ_bin = -e_phi_bin at the bin direction).
            #     This is the OBSERVER meridian, NOT the jet-axis projection; using
            #     z_hat - (z_hat.n_obs) n_obs instead would sit 90 deg (physical) =
            #     45 deg (in chi) away and produce the spurious energy-localised Pi.
            eQ_obs = np.cross(z_hat, n_obs)
            eQ_obs_norm = np.linalg.norm(eQ_obs)
            if eQ_obs_norm < 1e-12:
                # Observer exactly on the pole: phi degenerate. Any fixed sky axis
                # perpendicular to n_obs will do; Pi ~ 0 by symmetry regardless.
                eQ_obs = np.array([1.0, 0.0, 0.0])
                eQ_obs = eQ_obs - np.dot(eQ_obs, n_obs) * n_obs
                eQ_obs_norm = np.linalg.norm(eQ_obs)
            eQ_obs = eQ_obs / eQ_obs_norm

            # --- Project the FIXED eQ_obs into each photon's transverse plane ------
            eQ_obs_perp_k = eQ_obs[:, None] - np.einsum('i,ij->j', eQ_obs, k) * k
            eop_norm = np.linalg.norm(eQ_obs_perp_k, axis=0)
            eop_safe = eop_norm > 1e-12
            eQ_obs_perp_k[:, eop_safe] /= eop_norm[eop_safe]
            if np.any(~eop_safe):
                # k parallel to eQ_obs: pick a fallback perp to k. Use z_hat
                # projected perp to k (defined here, since k along z was caught by
                # eQ_safe above).
                fb2 = z_hat[:, None] - np.einsum('i,ij->j', z_hat, k) * k
                fb2_norm = np.linalg.norm(fb2, axis=0)
                fb2_norm = np.where(fb2_norm > 1e-12, fb2_norm, 1.0)
                fb2 /= fb2_norm
                eQ_obs_perp_k[:, ~eop_safe] = fb2[:, ~eop_safe]

            # --- psi about k: RIGHT-HANDED about +k, eQ_i -> eQ_obs_perp_k ---------
            #     Identical definition to the C stokes_plane_rotation_angle:
            #        psi = atan2( (eQ_i x eQ_obs_perp_k).k ,  eQ_i.eQ_obs_perp_k )
            #     NO extra negations: the sense is fixed here once and for all.
            cos_psi = np.clip(np.einsum('ij,ij->j', eQ_i, eQ_obs_perp_k), -1.0, 1.0)
            cross_ie = np.cross(eQ_i, eQ_obs_perp_k, axisa=0, axisb=0).T  # (3, N)
            sin_psi = np.einsum('ij,ij->j', cross_ie, k)
            psi = np.arctan2(sin_psi, cos_psi)

            if diagnostic:
                azi = np.rad2deg(np.arctan2(p2, p1))
                psi_deg = np.rad2deg(psi)
                print(">> [_rotate_stokes_to_observer_frame] "
                      "azimuth atan2(p2,p1) [deg]: std=%.2f min=%.2f max=%.2f"
                      % (azi.std(), azi.min(), azi.max()))
                print(">> [_rotate_stokes_to_observer_frame] "
                      "psi [deg]: std=%.2f min=%.2f max=%.2f mean=%.2f "
                      "(N=%d, revolve=%s)"
                      % (psi_deg.std(), psi_deg.min(), psi_deg.max(),
                         psi_deg.mean(), N, axisymmetric_revolve))
                if azi.std() < 1.0 and not axisymmetric_revolve:
                    print(">> [_rotate_stokes_to_observer_frame] WARNING: azimuth "
                          "spread ~0 deg. Transverse momenta are numerically "
                          "unresolved (near-pole observer?). No rotation can recover "
                          "the azimuth; Q cannot cancel by rotation. Consider a "
                          "larger viewing angle or reporting Pi ~ 0 as symmetry "
                          "requires.")
                if np.abs(psi_deg.mean()) > 20.0 and azi.std() > 1.0:
                    print(">> [_rotate_stokes_to_observer_frame] WARNING: mean(psi)="
                          "%.2f deg is far from 0 for a well-sampled ring. If the "
                          "source is symmetric this indicates a reference-axis "
                          "error (expect ~45 deg if the jet-axis projection is used "
                          "instead of the observer -phi_hat)." % psi_deg.mean())

            # --- Rotate Stokes by M(+psi) INTO the common observer frame ----------
            #     IDENTICAL to the C mullerMatrixRotation(psi, s):
            #        Q' = cos(2psi) Q - sin(2psi) U
            #        U' = sin(2psi) Q + cos(2psi) U
            c2 = np.cos(2.0 * psi)
            s2r = np.sin(2.0 * psi)

            s1 = np.asarray(s1, dtype=float)
            s2 = np.asarray(s2, dtype=float)

            s1_common = c2 * s1 - s2r * s2
            s2_common = s2r * s1 + c2 * s2

            return s1_common, s2_common


    def _calc_polarization(self, s0, s1, s2, s3, weights, mu=1):
        """
        function used to calculate the polarization and its error for a given set of mock observed photons following:
                Kislat, F., Clark, B., Beilicke, M., & Krawczynski, H. 2015, Astroparticle Physics, 68, 45
        In particular, we follow their appendix where photons have differing weights.

        :param s0: array of photons' s0
        :param s1: array of photons' s1
        :param s2: array of photons' s2
        :param s3: array of photons' s3
        :param weights: array of photons' weights
        :param mu: Default 1, this is indicative of how perfectly a detector can detect no polarization in sources where
            1 i perfect.
        :return: arrays of multiple polarization quantities
        """

        # calc the q and u normalized by I
        I = np.sum(weights)  # np.mean(weights) #np.sum(weights)
        i = np.average(s0, weights=weights)
        q = np.average(s1, weights=weights)
        u = np.average(s2, weights=weights)
        v = np.average(s3, weights=weights)
        p = np.sqrt(q**2 + u**2)
        chi = np.rad2deg(0.5 * np.arctan2(-u, q))
        W_2 = np.sum(weights**2)  # np.mean(weights**2) #np.sum(weights**2)

        mu_factor = 2 / mu
        var_factor = W_2 / I**2

        # convert q and u to reconstructed values that kislat uses
        Q_r = mu_factor * q
        U_r = mu_factor * u
        p_r = mu_factor * p

        # calculate the standard deviation in Q_R and U_r and covariance
        sigma_Q_r = np.sqrt(var_factor * (mu_factor / mu - Q_r**2))
        sigma_U_r = np.sqrt(var_factor * (mu_factor / mu - U_r**2))
        if np.isnan(sigma_Q_r):
            # in case there is some error with the argument of sqrt being negative (happens rarely and am not sure why)
            sigma_Q_r = np.sqrt(var_factor * np.abs(mu_factor / mu - Q_r**2))
        if np.isnan(sigma_U_r):
            sigma_U_r = np.sqrt(var_factor * np.abs(mu_factor / mu - U_r**2))

        cov = -var_factor * Q_r * U_r
        # print('var factor', var_factor, 'W_2', W_2, 'I', I,  'mean value of W_2', np.mean(weights**2), 'mean value of I', np.mean(weights), 'leads to', np.mean(weights**2)/np.mean(weights)**2)
        # print(Q_r, U_r, sigma_U_r, sigma_Q_r, cov)
        # calculate the partial derivatives
        partial_pr_Qr = Q_r / p_r
        partial_pr_Ur = U_r / p_r
        partial_phir_Qr = (
            -0.5 * u / p**2 / mu_factor
        )  # dq/dQ_r=2/mu, and do (d phi/dq)*(dq/dQ_r)
        partial_phir_Ur = -0.5 * q / p**2 / mu_factor

        # calculate the error in pr and chi
        sigma_pr = np.sqrt(
            (partial_pr_Qr * sigma_Q_r) ** 2
            + (partial_pr_Ur * sigma_U_r) ** 2
            + 2 * partial_pr_Qr * partial_pr_Ur * cov
        )
        sigma_chi = np.sqrt(
            (partial_phir_Qr * sigma_Q_r) ** 2
            + (partial_phir_Ur * sigma_U_r) ** 2
            + 2 * partial_phir_Qr * partial_phir_Ur * cov
        )
        if np.isnan(sigma_pr):
            sigma_pr = np.sqrt(
                np.abs(
                    (partial_pr_Qr * sigma_Q_r) ** 2
                    + (partial_pr_Ur * sigma_U_r) ** 2
                    + 2 * partial_pr_Qr * partial_pr_Ur * cov
                )
            )

        return i, q, u, v, p, chi, sigma_pr / mu_factor, np.rad2deg(sigma_chi)

    @unit.quantity_input(energy_range=["energy", "length"])
    def polarization(
            self,
            time_start: float,
            time_end: float,
            photon_type: Optional[str] = None,
            energy_range: Optional[EnergyRange] = None,
            frame: FrameType = "source",
        ) -> Dict[str, Any]:

        """
        Calculate net polarization over a specified time and energy interval.

        This method sums Stokes parameters over all selected photons and
        returns the total Stokes vector, polarization degree, and polarization
        angle, along with estimated uncertainties following Kislat et al.
        (2015, Astroparticle Physics, 68, 45).

        If `frame='observer'`, time and lab-frame energy cuts are interpreted in observer variables and
        converted internally to select the appropriate source-frame photons. Returned polarization quantities
        themselves are dimensionless/angles and are not rescaled by distance.

        Parameters
        ----------
        time_start, time_end : float
            Start and end times (seconds) of the integration interval in
            the requested `frame`.
        photon_type : str or None, optional
            If given, restrict to photons of the specified type.
        energy_range : `~astropy.units.Quantity` or None, optional
            Two-element array-like ``[E_min, E_max]`` specifying the frame
            energy band. If `None`, no energy cuts are applied unless an
            `Instrument` with a polarization bandpass is loaded.
        frame : {'source', 'observer'}, optional
            Interpretation of `time_start`, `time_end`, and
            `energy_range`.

        Returns
        -------
        pol_dict : dict
            Dictionary with Stokes parameters, polarization degree and angle,
            associated errors, and basic metadata such as `theta_observer`,
            `frame`, and `z`.
        """

        frame = str(frame).lower()
        if frame not in ("source", "observer"):
            raise ValueError("frame must be 'source' or 'observer'.")

        if not self.read_stokes:
            raise ValueError(
                "The stokes parameters have not been loaded and polarization cannot be calculated."
            )

        # Instrument defaults (interpretation: in the same frame as this call)
        if (
            self.is_instrument_loaded
            and energy_range is None
            and self.instrument_polarization_energy_range is not None
        ):
            energy_range_vals = self.instrument_polarization_energy_range
            energy_unit_use = self.instrument_polarization_energy_unit
        else:
            if energy_range is None:
                energy_unit_use = None
                energy_range_vals = None
            else:
                energy_unit_use = energy_range.unit
                energy_range_vals = energy_range.value

        idx = self._select_photons(
            [time_start, time_end],
            photon_type=photon_type,
            energy_range=energy_range_vals,
            energy_unit=energy_unit_use if energy_unit_use is not None else unit.keV,
            calc_comv=False,
            frame=frame,
        )

        (
            stokes_i,
            stokes_q,
            stokes_u,
            stokes_v,
            pol_deg,
            pol_angle,
            pol_deg_err,
            pol_angle_err,
        ) = self._calc_polarization(
            self.detected_photons.s0[idx],
            self.detected_photons.s1[idx],
            self.detected_photons.s2[idx],
            self.detected_photons.s3[idx],
            self.detected_photons.weight[idx],
        )

        return dict(
            stokes_i=stokes_i * unit.dimensionless_unscaled,
            stokes_q=stokes_q * unit.dimensionless_unscaled,
            stokes_u=stokes_u * unit.dimensionless_unscaled,
            stokes_v=stokes_v * unit.dimensionless_unscaled,
            pol_deg=pol_deg * unit.dimensionless_unscaled,
            pol_angle=pol_angle * unit.deg,
            pol_deg_errors=pol_deg_err * unit.dimensionless_unscaled,
            pol_angle_errors=pol_angle_err * unit.deg,
            theta_observer=self.theta_observer * unit.deg,
            frame=frame,
            z=self.z,
        )

    @unit.quantity_input(spectral_fit_energy_range=["energy", "length"])
    def set_spectral_fit_parameters(
            self,
            spectral_fit_energy_range: EnergyRange = [8, 40e3] * unit.keV,
            approx_gaussian_error_num: int = 10,
        ) -> None:
        """
        Configure the energy range and photon-count threshold used for
        spectral fitting.

        Parameters
        ----------
        spectral_fit_energy_range : `~astropy.units.Quantity`, optional
            Two-element array-like ``[E_min, E_max]`` giving the
            energy range over which Band/COMP fits are performed.
        approx_gaussian_error_num : int, optional
            Minimum number of photons per energy bin for which Gaussian
            error propagation is assumed in the fits.

        Notes
        -----
        If an `Instrument` with spectral fit parameters is loaded, calling
        this method with no arguments adopts those parameters as defaults.
        """

        # see if an instrument is loaded with spectral parameters set use them
        if (
            self.is_instrument_loaded
            and self.instrument_spectral_energy_range is not None
        ):
            self.spectral_fit_energy_range = self.instrument_spectral_energy_range
            self.spectral_fit_energy_unit = self.instrument_spectral_energy_unit
        else:
            self.spectral_fit_energy_range = spectral_fit_energy_range.value
            self.spectral_fit_energy_unit = spectral_fit_energy_range.unit
        self.approx_gaussian_error_num = approx_gaussian_error_num
        self.is_set_spectral_fit_parameters = True

    def unset_spectral_fit_parameters(self) -> None:
        """
        Unloads the specified spectral fit parameters, replacing them with the defaults.
        :return: None
        """
        self.spectral_fit_energy_range = [8, 40e3]
        self.spectral_fit_energy_unit = unit.keV
        self.approx_gaussian_error_num = 10
        self.is_set_spectral_fit_parameters = False

    @unit.quantity_input(energy_bin_center=["energy", "length"])
    def spectral_fit(
            self,
            spectrum: FloatArray,
            spectrum_error: FloatArray,
            ph_num: FloatArray,
            energy_bin_center: unit.Quantity,
            sample_num: int = 10 ** 4,
        ) -> Tuple[FloatArray, FloatArray, str]:

        """
        The function that takes a spectrum and fits it with either a cutoff powerlaw (COMP) or Band function in the
        specified energy range provided by the user through the set_spectral_fit_parameters() method.

        :param spectrum: array of spectral values (should be in units of counts/s/energy_unit)
        :param spectrum_error: The error in each spectral data point
        :param ph_num: The number of photons in each energy bin
        :param energy_bin_center: The center of each energy bin of the spectrum
        :param sample_num: Default 1e4. The number of bootstrap samples that should be taken to determine errors on the
            fitted spectral parameters
        :return: The best fitting spectral parameters and their errors and the type of function that provided the best fit.
            B for Band or C for Comp.
        """

        if not self.is_set_spectral_fit_parameters:
            raise InputParameterError(
                "The set_spectral_fit_parameters method needs to be called before spectral fitting can be done."
            )

        energy_bin_center = energy_bin_center.to(self.spectral_fit_energy_unit).value
        #stop

        idx = np.where(
            (energy_bin_center > self.spectral_fit_energy_range[0])
            & (energy_bin_center <= self.spectral_fit_energy_range[1])
            & (ph_num > self.approx_gaussian_error_num)
        )

        if idx[0].size > 4:

            spectrum = spectrum[idx].copy()
            spectrum_error = spectrum_error[idx].copy()
            energy_bin_center = energy_bin_center[idx].copy()

            #orig_normalization = np.trapz(spectrum, x=energy_bin_center)
            #print(f"orig_normalization is {orig_normalization}")


            #spectrum /= orig_normalization
            #spectrum_error /= orig_normalization
            normalization=np.trapz(spectrum, x=energy_bin_center)

            data_pts = spectrum.size
            ep_guess=energy_bin_center[spectrum.argmax()]

            # test the Band function fit first and make sure that the fitted energy cant be < 0
            if normalization / spectrum.max() > 5:
                normalization *= 0.1

            try:
                max_fev = 150000
                band_fit, band_matrice = curve_fit(
                    band_function,
                    energy_bin_center,
                    spectrum,
                    sigma=spectrum_error,
                    p0=[0.3, -5, ep_guess, normalization],
                    maxfev=max_fev,
                )
            except RuntimeError as e:
                max_fev = 3000000
                band_fit, band_matrice = curve_fit(
                    band_function,
                    energy_bin_center,
                    spectrum,
                    sigma=spectrum_error,
                    p0=[0.3, -5, ep_guess, normalization],
                    maxfev=max_fev,
                )

            if band_fit[2] < 0:
                band_fit, band_matrice = curve_fit(
                    band_function,
                    energy_bin_center,
                    spectrum,
                    sigma=spectrum_error,
                    p0=[0.3, -5, ep_guess, normalization],
                    maxfev=max_fev,
                    bounds=([-np.inf, -np.inf, 0, 0], [np.inf, np.inf, np.inf, np.inf]),
                )
            # calculate chi squared
            band_chi_sq = (
                (
                    band_function(
                        energy_bin_center,
                        band_fit[0],
                        band_fit[1],
                        band_fit[2],
                        band_fit[3],
                    )
                    - spectrum
                )
                ** 2
                / spectrum_error**2
            ).sum()

            # now test the comp function and make sure that the fitted energy cant be < 0
            comp_fit, comp_matrice = curve_fit(
                comptonized_function,
                energy_bin_center,
                spectrum,
                sigma=spectrum_error,
                p0=[0.3, ep_guess, normalization],
            )
            if comp_fit[1] < 0:
                comp_fit, comp_matrice = curve_fit(
                    comptonized_function,
                    energy_bin_center,
                    spectrum,
                    sigma=spectrum_error,
                    p0=[0.3, ep_guess, normalization],
                    bounds=([-np.inf, 0, 0], [np.inf, np.inf, np.inf]),
                )

            # calcualate chi squared
            comp_chi_sq = (
                (
                    comptonized_function(
                        energy_bin_center, comp_fit[0], comp_fit[1], comp_fit[2]
                    )
                    - spectrum
                )
                ** 2
                / spectrum_error**2
            ).sum()

            # test for chi sq equivalence
            if band_chi_sq != comp_chi_sq:
                # do F test
                dof_c = data_pts - 2 - 1
                dof_b = data_pts - 3 - 1
                SS_c = (
                    (
                        comptonized_function(
                            energy_bin_center, comp_fit[0], comp_fit[1], comp_fit[2]
                        )
                        - spectrum
                    )
                    ** 2
                ).sum()
                SS_b = (
                    (
                        band_function(
                            energy_bin_center,
                            band_fit[0],
                            band_fit[1],
                            band_fit[2],
                            band_fit[3],
                        )
                        - spectrum
                    )
                    ** 2
                ).sum()

                alpha = 0.05  # false positive acceptance rate 5%
                F = ((comp_chi_sq - band_chi_sq) / (dof_c - dof_b)) / (
                    band_chi_sq / dof_b
                )
                p = 1 - ss.f.cdf(F, (dof_c - dof_b), dof_b)
                # print(p, F)
                if p < alpha:
                    model_use = "b"
                    # print('Using The band function')
                else:
                    model_use = "c"
                    # print('Using the Comp function')
            else:
                # if the two chi squares are equal have to choose the simpler model aka comp
                model_use = "c"

            best_fit = np.zeros(4)
            best_fit_errors = np.zeros(3)  # have three elements for alpha, beta, e_0
            is_large_error = (
                False  # parameter to determine if errors are extremely large
            )
            # get errors in parameters
            try:
                if model_use == "c":
                    avg_fit, fit_errors = bootstrap_parameters(
                        energy_bin_center,
                        spectrum,
                        spectrum_error,
                        comptonized_function,
                        comp_fit,
                        sample_num=sample_num,
                    )
                    best_fit[0] = comp_fit[0]
                    best_fit[1] = np.nan  # the comp function has to beta parameter
                    best_fit[2] = comp_fit[1]
                    best_fit[3] = comp_fit[2]

                    best_fit_errors[0] = fit_errors[0]
                    best_fit_errors[1] = np.nan
                    best_fit_errors[2] = fit_errors[1]

                    for i in range(fit_errors.size):
                        if np.abs(fit_errors[i] + comp_fit[i]) > np.ceil(
                            np.abs(3 * comp_fit[i])
                        ):
                            is_large_error = True


                else:
                    avg_fit, fit_errors = bootstrap_parameters(
                        energy_bin_center,
                        spectrum,
                        spectrum_error,
                        band_function,
                        band_fit,
                        sample_num=sample_num,
                    )
                    best_fit = band_fit
                    best_fit_errors = fit_errors[:-1]

                    for i in range(best_fit_errors.size):
                        if np.abs(best_fit_errors[i] + best_fit[i]) > np.ceil(
                            np.abs(3 * best_fit[i])
                        ):
                            is_large_error = True

                # restore the normalization
                #print(f"before modification best_fit[3] is {best_fit[3]}")
                #best_fit[3] = orig_normalization
                #print(f"after modification best_fit[3] is {best_fit[3]}")

                # print(best_fit, fit_errors, model_use) #can get really large errors so in processing output need to deal with that

                # if we have large errors or if the error is 0 (unconstrained parameters) set things to be null
                if (np.where(best_fit_errors == 0)[0].size > 0) or (is_large_error):
                    best_fit, best_fit_errors, model_use = (
                        np.zeros(4) * np.nan,
                        np.zeros(3) * np.nan,
                        "",
                    )

            except RuntimeError:
                # errors couldnt converge therefore set fit and errors to be 0
                best_fit, best_fit_errors, model_use = (
                    np.zeros(4) * np.nan,
                    np.zeros(3) * np.nan,
                    "",
                )
        else:
            best_fit, best_fit_errors, model_use = (
                np.zeros(4) * np.nan,
                np.zeros(3) * np.nan,
                "",
            )

        return best_fit, best_fit_errors, model_use
