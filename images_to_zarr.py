import os
import numpy as np
import tifffile
import dask.array as da
from dask.delayed import delayed
import zarr
from tqdm import tqdm


@delayed
def load_tiff_delayed(path):
    return tifffile.imread(path)


def discover_tiff_series(input_folder, planes_per_volume):
    tif_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".tiff")]
    tif_files = sorted(tif_files)
    total_planes = len(tif_files)
    if total_planes % planes_per_volume != 0:
        raise ValueError(
            f"Number of files ({total_planes}) not divisible by Z={planes_per_volume}"
        )
    timepoints = total_planes // planes_per_volume
    print(f"Found {total_planes} TIFF files in folder {input_folder}")
    print(f"Detected shape: (T={timepoints}, Z={planes_per_volume}, Y, X)")
    return tif_files, timepoints


def build_lazy_stack(tif_files, input_folder, timepoints, planes_per_volume):
    lazy_frames = []
    for t in tqdm(range(timepoints), desc="Preparing Dask graph"):
        z_planes = []
        for z in range(planes_per_volume):
            idx = t * planes_per_volume + z
            path = os.path.join(input_folder, tif_files[idx])
            delayed_arr = load_tiff_delayed(path)
            dask_arr = da.from_delayed(delayed_arr, shape=(1024, 1024), dtype=np.uint16)
            z_planes.append(dask_arr)
        z_stack = da.stack(z_planes, axis=0)  # (Z, Y, X)
        lazy_frames.append(z_stack)
    stack_4d = da.stack(lazy_frames, axis=0)  # (T, Z, Y, X)
    return stack_4d.rechunk((1, 1, 512, 512))  # Optional chunking


def save_to_zarr(stack, output_zarr):
    stack.to_zarr(output_zarr, overwrite=True)
    print(f"✅ Zarr hyperstack saved to {output_zarr}")


def tiff_to_zarr(input_folder, output_zarr, planes_per_volume):
    tif_files, timepoints = discover_tiff_series(input_folder, planes_per_volume)
    stack_4d = build_lazy_stack(tif_files, input_folder, timepoints, planes_per_volume)
    save_to_zarr(stack_4d, output_zarr)


def demean_zarr(input_zarr, demeaned_zarr, mean_zarr=None):
    arr = da.from_zarr(input_zarr).astype(np.float32)
    print(f"⏳ Computing mean stack of shape {arr.shape[1:]}")
    mean_stack = arr.mean(axis=0, dtype=np.float64)
    demeaned = arr - mean_stack
    if isinstance(mean_zarr, str):
        mean_stack.to_zarr(mean_zarr, overwrite=True)
        print(f"✅ Mean stack saved to {mean_zarr}")
    demeaned.to_zarr(demeaned_zarr, overwrite=True)
    print(f"✅ Demeaned Zarr saved to {demeaned_zarr}")


if __name__ == "__main__":
    zarr.config.enable_gpu()

    data_folder = os.path.join(os.path.dirname(__file__), "data/2025-10-29/Run07")
    input_folder = os.path.join(data_folder, "Images")
    output_zarr = os.path.join(data_folder, "hyperstack.zarr")
    mean_zarr = os.path.join(data_folder, "mean_stack.zarr")
    demeaned_zarr = os.path.join(data_folder, "hyperstack_demeaned.zarr")

    Z = 10

    tiff_to_zarr(input_folder, output_zarr, Z)
    demean_zarr(output_zarr, demeaned_zarr, mean_zarr)
