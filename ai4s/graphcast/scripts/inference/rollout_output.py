"""Write forecast trajectories and stage outputs for terminal publication."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import xarray as xr


class TrajectoryNetCDFWriter:
    """Stream physical predictions into one terminally published NetCDF file."""

    def __init__(
        self,
        output: Path,
        *,
        steps: int,
        step_hours: int,
        valid_times: xr.DataArray | None = None,
    ) -> None:
        if steps <= 0 or step_hours <= 0:
            raise ValueError("trajectory steps and step hours must be positive")
        self.output = output
        self.steps = steps
        self.step_hours = step_hours
        self.output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{output.stem}.", suffix=".tmp.nc", dir=output.parent
        )
        os.close(descriptor)
        os.unlink(temporary)
        self._temporary = Path(temporary)
        self._dataset: Any | None = None
        self._next_step = 0
        self._signature: dict[str, tuple[tuple[str, ...], tuple[int, ...]]] | None = None
        self._coordinate_values: dict[str, np.ndarray] = {}
        self._valid_times = valid_times
        if valid_times is None:
            raise ValueError("diagnostic trajectories require forcing valid times")
        time_dimensions = [
            dimension
            for dimension in ("time", "lead_time")
            if dimension in valid_times.dims
        ]
        if len(time_dimensions) != 1 or valid_times.sizes[time_dimensions[0]] != steps:
            raise ValueError("valid times must contain exactly one value per trajectory lead")
        if not np.issubdtype(valid_times.dtype, np.datetime64):
            raise ValueError("valid times must use a datetime64 dtype")
        self._valid_time_dimension = time_dimensions[0]
        reference_dimensions = tuple(
            dimension
            for dimension in valid_times.dims
            if dimension != self._valid_time_dimension
        )
        if reference_dimensions not in ((), ("batch",)):
            raise ValueError("valid times may vary only over batch and lead")
        ordered_valid_times = np.moveaxis(
            np.asarray(valid_times.values),
            valid_times.dims.index(self._valid_time_dimension),
            -1,
        )
        lead_offsets = (
            np.arange(1, steps + 1, dtype=np.int64) * np.timedelta64(step_hours, "h")
        )
        references = ordered_valid_times - lead_offsets
        if not np.all(references == references[..., :1]):
            raise ValueError(
                "valid times must be regular autoregressive leads from one initialization"
            )
        self._reference_dimensions = reference_dimensions
        self._reference_values = references[..., 0]

    @staticmethod
    def _lead_dimension(prediction: xr.Dataset) -> str | None:
        for name in ("time", "lead_time"):
            if name in prediction.dims:
                if prediction.sizes[name] != 1:
                    raise ValueError("each trajectory prediction must contain one lead")
                return name
        return None

    @staticmethod
    def _copy_attributes(destination: Any, attributes: dict[str, Any]) -> None:
        safe = {
            name: value
            for name, value in attributes.items()
            if name != "_FillValue" and isinstance(value, (str, int, float, np.number))
        }
        if safe:
            destination.setncatts(safe)

    def _initialize(self, prediction: xr.Dataset, lead_dimension: str | None) -> None:
        import netCDF4

        dataset = netCDF4.Dataset(self._temporary, mode="w", format="NETCDF4")
        dataset.setncatts(
            {
                "schema": "graphcast.inference_trajectory.v1",
                "steps": self.steps,
                "step_hours": self.step_hours,
                "performance_eligible": 0,
                "diagnostic_output_d2h_each_step": 1,
            }
        )
        dataset.createDimension("lead_time", self.steps)
        lead_coordinate = dataset.createVariable("lead_time", "i8", ("lead_time",))
        lead_coordinate[:] = np.arange(1, self.steps + 1, dtype=np.int64) * self.step_hours
        lead_coordinate.setncatts(
            {
                "units": "hours",
                "dtype": "timedelta64[ns]",
                "standard_name": "forecast_period",
            }
        )

        for dimension, size in prediction.sizes.items():
            if dimension != lead_dimension:
                dataset.createDimension(dimension, int(size))
        for name, coordinate in prediction.coords.items():
            if name == lead_dimension or lead_dimension in coordinate.dims:
                continue
            if coordinate.ndim != 1 or coordinate.dims != (name,):
                continue
            values = np.asarray(coordinate.values)
            if values.dtype.kind not in "biuf":
                continue
            variable = dataset.createVariable(name, values.dtype, (name,))
            variable[:] = values
            self._copy_attributes(variable, coordinate.attrs)
            self._coordinate_values[name] = values.copy()

        if "batch" not in dataset.dimensions:
            raise ValueError("diagnostic trajectory predictions require a batch dimension")
        if self._reference_dimensions == ():
            if len(dataset.dimensions["batch"]) != 1:
                raise ValueError("one-dimensional valid times require a single prediction batch")
            reference_values = np.asarray([self._reference_values])
            valid_time_values = np.asarray(self._valid_times.values).reshape(1, self.steps)
        else:
            if self._valid_times.sizes["batch"] != len(dataset.dimensions["batch"]):
                raise ValueError("valid-time batch size differs from prediction")
            if "batch" in self._valid_times.coords and "batch" in prediction.coords:
                if not np.array_equal(
                    np.asarray(self._valid_times["batch"].values),
                    np.asarray(prediction["batch"].values),
                ):
                    raise ValueError("valid-time batch labels differ from prediction")
            reference_values = np.asarray(self._reference_values)
            valid_time_values = np.moveaxis(
                np.asarray(self._valid_times.values),
                self._valid_times.dims.index(self._valid_time_dimension),
                -1,
            )
        forecast_reference_time = dataset.createVariable(
            "forecast_reference_time", "i8", ("batch",)
        )
        forecast_reference_time[:] = reference_values.astype("datetime64[s]").astype(
            np.int64
        )
        forecast_reference_time.setncatts(
            {
                "units": "seconds since 1970-01-01 00:00:00",
                "calendar": "proleptic_gregorian",
                "standard_name": "forecast_reference_time",
            }
        )
        valid_time = dataset.createVariable(
            "valid_time", "i8", ("batch", "lead_time")
        )
        valid_time[:] = valid_time_values.astype("datetime64[s]").astype(np.int64)
        valid_time.setncatts(
            {
                "units": "seconds since 1970-01-01 00:00:00",
                "calendar": "proleptic_gregorian",
                "standard_name": "time",
            }
        )

        signature: dict[str, tuple[tuple[str, ...], tuple[int, ...]]] = {}
        for name, array in prediction.data_vars.items():
            dimensions = tuple(
                "lead_time" if dimension == lead_dimension else dimension
                for dimension in array.dims
            )
            if lead_dimension is None:
                dimensions = ("lead_time", *dimensions)
            dataset.createVariable(
                name,
                np.asarray(array.values).dtype,
                dimensions,
                zlib=True,
                complevel=1,
            )
            self._copy_attributes(dataset.variables[name], array.attrs)
            existing = str(array.attrs.get("coordinates", "")).split()
            dataset.variables[name].setncattr(
                "coordinates",
                " ".join([*existing, "valid_time", "forecast_reference_time"]),
            )
            shape = tuple(
                int(size)
                for dimension, size in zip(array.dims, array.shape)
                if dimension != lead_dimension
            )
            signature[name] = (array.dims, shape)
        self._dataset = dataset
        self._signature = signature

    def _validate(self, prediction: xr.Dataset, lead_dimension: str | None) -> None:
        assert self._signature is not None
        if set(prediction.data_vars) != set(self._signature):
            raise ValueError("trajectory variables changed between leads")
        for name, (dimensions, shape) in self._signature.items():
            array = prediction[name]
            current_shape = tuple(
                int(size)
                for dimension, size in zip(array.dims, array.shape)
                if dimension != lead_dimension
            )
            if array.dims != dimensions or current_shape != shape:
                raise ValueError(f"trajectory layout changed for {name!r}")
        for name, expected in self._coordinate_values.items():
            if name not in prediction.coords or not np.array_equal(
                np.asarray(prediction[name].values), expected
            ):
                raise ValueError(f"trajectory coordinate changed between leads: {name}")

    def append(self, step_index: int, prediction: xr.Dataset) -> None:
        if step_index != self._next_step or step_index >= self.steps:
            raise ValueError("trajectory leads must be appended once in order")
        lead_dimension = self._lead_dimension(prediction)
        if self._dataset is None:
            self._initialize(prediction, lead_dimension)
        else:
            self._validate(prediction, lead_dimension)
        assert self._dataset is not None
        for name, array in prediction.data_vars.items():
            values = np.asarray(array.values)
            if lead_dimension is None:
                target = (step_index, *([slice(None)] * values.ndim))
            else:
                source_axis = array.dims.index(lead_dimension)
                values = np.take(values, 0, axis=source_axis)
                target = tuple(
                    step_index if dimension == lead_dimension else slice(None)
                    for dimension in array.dims
                )
            self._dataset.variables[name][target] = values
        self._dataset.sync()
        self._next_step += 1

    def seal(self) -> Path:
        if self._next_step != self.steps or self._dataset is None:
            self.abort()
            raise RuntimeError(
                f"trajectory is incomplete: wrote {self._next_step} of {self.steps} leads"
            )
        self._dataset.close()
        self._dataset = None
        return self._temporary

    def publish(self) -> None:
        if self._dataset is not None:
            self.seal()
        os.replace(self._temporary, self.output)

    def finalize(self) -> None:
        self.seal()
        self.publish()

    def abort(self) -> None:
        if self._dataset is not None:
            self._dataset.close()
            self._dataset = None
        self._temporary.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stamp_final_prediction_time(
    prediction: xr.Dataset,
    *,
    steps: int,
    step_hours: int,
    valid_times: xr.DataArray | None,
) -> xr.Dataset:
    """Label the final physical output, not the reusable one-step template."""
    if steps <= 0 or step_hours <= 0 or prediction.sizes.get("time") != 1:
        raise ValueError("final prediction requires one frame and a positive rollout horizon")
    result = prediction.drop_vars(
        [name for name in ("datetime", "valid_time", "forecast_reference_time") if name in prediction]
    ).assign_coords(time=[np.timedelta64(steps * step_hours, "h")])
    if valid_times is None:
        # Missing initialization evidence must remain missing, never copied from the template.
        return result
    if "time" not in valid_times.dims or valid_times.sizes["time"] != steps:
        raise ValueError("forcing valid times do not cover the rollout horizon")
    if valid_times.dims == ("time",):
        values = np.asarray(valid_times)[None, :]
    elif set(valid_times.dims) == {"batch", "time"}:
        values = np.asarray(valid_times.transpose("batch", "time"))
    else:
        raise ValueError("forcing valid times require time and optional batch dimensions")
    if (values.shape[0] != prediction.sizes.get("batch")
            or not np.issubdtype(values.dtype, np.datetime64) or np.isnat(values).any()):
        raise ValueError("forcing valid-time batch or dtype is invalid")
    leads = np.arange(1, steps + 1) * np.timedelta64(step_hours, "h")
    initializations = values - leads
    if not np.all(initializations == initializations[:, :1]):
        raise ValueError("forcing valid times do not describe a regular autoregressive rollout")
    return result.assign_coords(
        datetime=(("batch", "time"), values[:, -1:]),
        forecast_reference_time=("batch", initializations[:, 0]),
    )


def _stage_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically publish one JSON artifact for diagnostic-tool compatibility."""

    os.replace(_stage_json(path, payload), path)


def _stage_netcdf(path: Path, dataset: xr.Dataset) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=f".tmp{path.suffix}", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    temporary.unlink()
    try:
        dataset.to_netcdf(temporary)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _require_distinct_paths(paths: dict[str, Path]) -> None:
    seen: dict[Path, str] = {}
    for label, path in paths.items():
        canonical = path.resolve()
        if canonical in seen:
            raise ValueError(
                f"runner input and output paths must be distinct: {seen[canonical]} and {label}"
            )
        seen[canonical] = label


def _backup_existing_outputs(paths: list[Path]) -> dict[Path, Path]:
    backups: dict[Path, Path] = {}
    try:
        for path in paths:
            if not path.exists():
                continue
            descriptor, backup_name = tempfile.mkstemp(
                prefix=f".{path.name}.", suffix=".backup", dir=path.parent
            )
            os.close(descriptor)
            backup = Path(backup_name)
            backup.unlink()
            os.replace(path, backup)
            backups[path] = backup
    except BaseException:
        for original, backup in reversed(tuple(backups.items())):
            os.replace(backup, original)
        raise
    return backups


def _restore_output_backups(backups: dict[Path, Path]) -> None:
    for original, backup in reversed(tuple(backups.items())):
        original.unlink(missing_ok=True)
        os.replace(backup, original)
