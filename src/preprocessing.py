"""
preprocessing.py
================
Raster loading, clipping, and landscape metric computation.
"""

import io
import os

import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
import xarray as xr


def load_raster_as_array(filepath, band=1):
    """
    Load a raster file into a NumPy array.

    Supported formats: GeoTIFF, ASCII Grid, ERDAS IMG, NetCDF,
    and any other GDAL-readable format.

    Parameters
    ----------
    filepath : str or Path
    band : int, default 1

    Returns
    -------
    raster_array : np.ndarray  (2-D, dtype float)
    metadata : dict
        Keys: driver, crs, transform, bounds, width, height, res (for GDAL);
              driver, variables, dims, attrs (for NetCDF).
    """
    ext = os.path.splitext(str(filepath))[1].lower()
    metadata = {}

    if ext in (".tif", ".tiff", ".asc", ".img"):
        with rasterio.open(filepath) as src:
            raster_array = src.read(band)
            metadata = {
                "driver":    src.driver,
                "crs":       src.crs,
                "transform": src.transform,
                "bounds":    src.bounds,
                "width":     src.width,
                "height":    src.height,
                "res":       src.res,
                "nodata":    src.nodata,
            }

    elif ext in (".nc", ".cdf"):
        ds = xr.open_dataset(filepath)
        var_name = [v for v in ds.data_vars if ds[v].ndim == 2][0]
        raster_array = ds[var_name].values
        metadata = {
            "driver":    "NetCDF",
            "variables": list(ds.data_vars),
            "dims":      ds[var_name].dims,
            "attrs":     ds[var_name].attrs,
        }
        ds.close()

    else:
        try:
            with rasterio.open(filepath) as src:
                raster_array = src.read(band)
                metadata = {
                    "driver":    src.driver,
                    "crs":       src.crs,
                    "transform": src.transform,
                    "bounds":    src.bounds,
                    "width":     src.width,
                    "height":    src.height,
                    "res":       src.res,
                    "nodata":    src.nodata,
                }
        except Exception as exc:
            raise ValueError(
                f"Unsupported or unreadable raster format: {filepath}"
            ) from exc

    return np.array(raster_array, dtype=float), metadata


def clip_valid_raster_area(raster_array, transform=None, nodata=np.nan):
    """
    Clip *raster_array* to the bounding box of valid (non-nodata) pixels.

    Parameters
    ----------
    raster_array : np.ndarray
    transform : affine.Affine or None
    nodata : float

    Returns
    -------
    clipped : np.ndarray
    clipped_transform : affine.Affine or None
    """
    mask = (~np.isnan(raster_array)
            if np.isnan(nodata) or nodata is None
            else (raster_array != nodata))

    rows, cols = np.where(mask)
    if rows.size == 0:
        raise ValueError("No valid pixels found in raster.")

    r0, r1 = rows.min(), rows.max() + 1
    c0, c1 = cols.min(), cols.max() + 1
    clipped = raster_array[r0:r1, c0:c1]

    clipped_transform = None
    if transform is not None:
        window = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        clipped_transform = rasterio.windows.transform(window, transform)

    return clipped, clipped_transform


def prepare_landscape_description(csv_bytes, nodata_value, unique_values, sep=";"):
    """
    Read landscape description CSV from bytes, add NoData row if absent,
    and filter to values actually present in the raster.

    Parameters
    ----------
    csv_bytes : bytes
    nodata_value : numeric
    unique_values : array-like
    sep : str

    Returns
    -------
    df_filtered : pd.DataFrame
    """
    df = pd.read_csv(io.BytesIO(csv_bytes), sep=sep)

    if nodata_value not in df["Value"].values:
        df.loc[-1] = [nodata_value, "-1", "NoData", "000-000-000"]
        df = df.sort_index().reset_index(drop=True)

    return df[df["Value"].isin(unique_values)].reset_index(drop=True)


def land_raster_properties(raster_array, pixelSizeX, pixelSizeY, land_raster_description):
    """
    Compute per-habitat pixel count, area, and landscape share.

    Parameters
    ----------
    raster_array : np.ndarray (2-D, int)
    pixelSizeX, pixelSizeY : float   Pixel dimensions in map units.
    land_raster_description : pd.DataFrame
        Must contain columns 'Value' and 'Hab'.

    Returns
    -------
    df : pd.DataFrame
        Columns: hab, count, area, share (%).
    """
    # Single-pass unique value counting
    unique_vals, counts = np.unique(raster_array, return_counts=True)

    # Map raster values to habitat codes
    val_to_hab = dict(zip(land_raster_description["Value"],
                          land_raster_description["Hab"]))

    data = {
        "value": unique_vals.tolist(),
        "count": counts.tolist(),
        "hab":   [val_to_hab.get(v, "Unknown") for v in unique_vals],
    }

    df_raw = pd.DataFrame(data)
    df = (df_raw.groupby("hab", as_index=False)["count"].sum())
    df["area"]  = df["count"] * pixelSizeX * pixelSizeY
    total_area  = df["area"].sum()
    df["share"] = df["area"] / total_area * 100.0
    return df


def save_clipped_raster(output_path, data, meta, transform=None):
    """
    Write a 2-D NumPy array as a single-band raster.

    Parameters
    ----------
    output_path : str or Path
    data : np.ndarray (2-D)
    meta : dict   Metadata from load_raster_as_array.
    transform : affine.Affine or None

    Returns
    -------
    output_path or None
    """
    if "driver" not in meta:
        print("⚠️  No GDAL driver in metadata - raster not saved.")
        return None

    profile = meta.copy()
    profile.update({
        "height":    data.shape[0],
        "width":     data.shape[1],
        "count":     1,
        "transform": transform,
        "dtype":     "float32",
        "nodata":    np.nan,
    })

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(data, 1)
    return output_path
