# Base class for all metrics that use LightCurveLynx models. The can either
# take a precomputed light curve (saved in the slicepoint) or compute it
# dynamically using LightCurveLynx.

import glob
import os
import uuid
import warnings

from pathlib import Path
from .base_metric import BaseMetric


class BaseLynxMetric(BaseMetric):
    """
    Base class for LightCurveLynx metrics, extending the BaseMetric class.

    This class can either use from the loaded "lightcurve" data (in the
    data_slice) via the `LynxResultsSlicer` or compute it dynamically using
    LightCurveLynx via the data by the `LynxSamplerSlicer`.

    Parameters
    ----------
    from_results : `bool` or `None`
        Whether to use precomputed results or compute them dynamically.
        This is a required keyword argument that must be specified as
        True or False. Default is None, which will raise an error.
    output_dir : `str`, `Path`, or `None`
        The path to the output directory for this specific run. If provided
        files will be saved in this directory.
    **kwargs
        Additional keyword arguments passed to the parent class (BaseMetric).
    """

    # The columns from the Opsim database that are required for simulations.
    _simulate_cols = [
        "fieldRA",
        "fieldDec",
        "band",
        "visitExposureTime",
        "numExposures",
        "seeingFwhmEff",
        "skyBrightness",
        "observationStartMJD",
        "airmass",
    ]

    # Keyword arguments for the LightCurveLynx simulation that the user
    # can override.
    _lynx_simulate_overridable = [
        "obstable_save_cols",
        "param_cols",
        "obs_time_window_offset",
        "rest_time_window_offset",
        "apply_saturation",
        "output_file_path",
        "drop_empty_rows",
        "rng",  # Only use this for testing.
    ]

    def __init__(self, *args, from_results=None, output_dir=None, **kwargs):
        if from_results is None:
            raise ValueError("from_results must be specified as True or False.")
        self.from_results = from_results
        self.output_dir = output_dir

        if not self.from_results:
            # Update the columns that we need to fetch from the Opsim database
            # to ensure we have all the necessary columns for the simulation.
            kwargs["col"] = list(set(kwargs.get("col", []) + self._simulate_cols))
        else:
            # All we need is the "lightcurve" column from the result data.
            kwargs["col"] = "lightcurve"

        # Extract time window (and other simulation-related parameters) from
        # kwargs if provided.
        self.lynx_simulate_params = {}
        for key in self._lynx_simulate_overridable:
            if key in kwargs:
                self.lynx_simulate_params[key] = kwargs.pop(key)

        # Output a warning if "rng" is provided, since it should only be used for testing.
        if "rng" in self.lynx_simulate_params:
            warnings.warn(
                "The 'rng' parameter is set, so the simulations will not produce "
                "random data. This is only intended for testing purposes."
            )

        # If the output directory is specified, ensure it exists.
        # Output a warning if the output directory is not empty.
        if self.output_dir is not None:
            self.output_dir = Path(self.output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            if any(self.output_dir.iterdir()):
                warnings.warn(
                    f"The output directory '{self.output_dir}' is not empty. This may indicate "
                    "it may contain files from previous simulations that will be combined with "
                    "the new results."
                )

        # Initialize the parent class with the updated keyword arguments.
        super().__init__(*args, **kwargs)

    def get_lightcurve(self, data_slice, slice_point):
        """
        Get the light curve for the given data slice and slice point. This
        may mean running a new LightCurveLynx simulation. The data is returned
        in a pandas DataFrame with columns such as mjd, flux, and fluxerr.

        Parameters
        ----------
        data_slice : `numpy.ndarray`, (N,)
           Values passed to metric by the slicer, which the metric will
           use to calculate metric values at each slice_point.
        slice_point : `dict` or None
           Dictionary of slice_point metadata passed to each metric.
           E.g. the ra/dec of the healpix pixel.

        Returns
        -------
        lightcurve : `Pandas DataFrame`
            A pandas data frame with the light curve information for the
            object.
        """
        # If twe are computing metrics from the precomputed results, return the
        # lightcurve from the data slice.
        if self.from_results:
            return data_slice[0][0]

        # Check that we have the model and the parameters.
        if "lynx_model" not in slice_point or "lynx_params" not in slice_point:
            raise ValueError("Slice point must contain 'lynx_model' and 'lynx_params'.")

        # Make sure we can use the LightCurveLynx libraries.
        try:
            from lightcurvelynx.utils.maf_api import MAFQueryTable, execute_maf_query
        except ImportError:
            raise ImportError(
                "LightCurveLynx is needed to run the LynxDetectionMetric. "
                "It is not installed by default. Install it with "
                "`pip install lightcurvelynx`."
            )

        # Convert the numpy table into a dictionary and use that to
        # initialize the MAF query table.
        data_dict = {col: data_slice[col] for col in self._simulate_cols}
        maf_query_table = MAFQueryTable(data_dict)

        # Create a copy of the simulation parameters and add the output directory
        # if it is specified.
        simulation_params = self.lynx_simulate_params.copy()
        if self.output_dir is not None:
            fname = self.output_dir / f"lynx_{uuid.uuid4().hex}.parquet"
            simulation_params["output_file_path"] = str(fname)

        # Execute the MAF query to retrieve the lightcurve data for
        # this slice point.
        lightcurve_data, _ = execute_maf_query(
            slice_point["lynx_model"],
            maf_query_table,
            graph_state=slice_point["lynx_params"],
            **simulation_params,
        )
        return lightcurve_data

    @staticmethod
    def load_results_from_dir(output_dir):
        """
        Combine all part files in a given output directory and return as a single NestedFrame.

        Parameters
        ----------
        output_dir : `str` or `Path`
            Directory containing the part files to combine.

        Returns
        -------
        results : `nested_pandas.NestedFrame`
            NestedFrame with one row per slice point, with the scalar columns
            (ra, dec, nobs, etc.) and a nested "lightcurve" column.

        Raises
        ------
        RuntimeError
            If `save_params` was not enabled, or if no part files are found
            in `self.parts_dir`.
        """
        output_dir = Path(output_dir)
        if not output_dir.exists():
            raise RuntimeError(f"Cannot find output directory: {output_dir}")

        paths = sorted(glob.glob(str(output_dir / "lynx_*.parquet")))
        if not paths:
            raise RuntimeError(f"No part files found in {output_dir}.")
        results = concat_results([read_parquet(p) for p in paths])
        return results

    @staticmethod
    def clear_results(output_dir):
        """
        Delete all Lynx part files in a given output directory. This cleans up
        any intermediate files generated by Lynx simulations.

        Parameters
        ----------
        output_dir : `str` or `Path`
            Directory containing the part files to delete.
        """
        output_dir = Path(output_dir)
        if not output_dir.exists():
            return
        for path in glob.glob(str(output_dir / "lynx_*.parquet")):
            os.remove(path)


class LynxObsCountMetric(BaseLynxMetric):
    """
    A simple test metric that will probably be removed later.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def run(self, data_slice, slice_point):
        """Calculate metric values.

        Parameters
        ----------
        data_slice : `numpy.ndarray`, (N,)
           Values passed to metric by the slicer, which the metric will
           use to calculate metric values at each slice_point.
        slice_point : `dict` or None
           Dictionary of slice_point metadata passed to each metric.
           E.g. the ra/dec of the healpix pixel.

        Returns
        -------
        metricValue : `int` `float` or `object`
            The metric value at each slice_point."""
        lc = self.get_lightcurve(data_slice, slice_point)
        if lc is None:
            return 0
        return len(lc["flux"])
