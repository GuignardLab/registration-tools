"""Tests for image I/O, parameter checks and the main registration paths.

The registration tests need the ``vt`` binaries (``blockmatching``,
``applyTrsf``, ...) on the PATH and are skipped otherwise.
"""

import json
import shutil

import numpy as np
import pytest

from IO import SpatialImage, imread, imsave
from registrationtools import (
    SpatialRegistration,
    TimeRegistration,
    image_path,
)
from registrationtools.spatial_registration import (
    trsf_parameters as SpatialParameters,
)
from registrationtools.time_registration import (
    trsf_parameters as TimeParameters,
)

needs_vt = pytest.mark.skipif(
    shutil.which("blockmatching") is None,
    reason="vt binaries (blockmatching) are not installed",
)


@pytest.fixture
def data(tmp_path):
    """Copy of the packaged test images in a temporary folder."""
    folder = tmp_path / "images"
    shutil.copytree(image_path, folder)
    return folder


def _image(shape=(20, 15, 5)):
    rng = np.random.default_rng(0)
    im = SpatialImage(
        rng.integers(0, 255, shape, dtype=np.uint8), voxelsize=(0.5, 0.5, 2)
    )
    return im


# --- Image I/O -------------------------------------------------------------


def test_packaged_images_exist():
    names = sorted(f.name for f in image_path.iterdir())
    assert names == [f"t{i}.tiff" for i in range(6)]


@pytest.mark.parametrize("ext", [".tif", ".tiff"])
def test_tif_roundtrip(tmp_path, ext):
    im = _image()
    path = str(tmp_path / f"im{ext}")
    imsave(path, im)
    out = imread(path)
    assert out.shape == im.shape
    np.testing.assert_array_equal(np.asarray(out), np.asarray(im))
    np.testing.assert_allclose(out.voxelsize, im.voxelsize)


@pytest.mark.parametrize("ext", [".h5", ".hdf5"])
def test_h5_roundtrip(tmp_path, ext):
    im = _image()
    path = str(tmp_path / f"im{ext}")
    imsave(path, im)
    out = imread(path)
    assert out.shape == im.shape
    np.testing.assert_array_equal(np.asarray(out), np.asarray(im))


def test_read_packaged_image():
    im = imread(str(image_path / "t0.tiff"))
    assert im.shape == (128, 111, 5)


def test_klb_is_rejected(tmp_path):
    path = tmp_path / "im.klb"
    path.touch()
    with pytest.raises(IOError, match="KLB"):
        imread(str(path))
    with pytest.raises(IOError, match="KLB"):
        imsave(str(path), _image())


def test_missing_file_raises(tmp_path):
    with pytest.raises(IOError):
        imread(str(tmp_path / "missing.tif"))


# --- Time registration parameters ------------------------------------------


def _time_params(tmp_path, **kwargs):
    params = dict(
        path_to_data=str(tmp_path) + "/",
        file_name="t{t:d}.tiff",
        trsf_folder=str(tmp_path / "trsf") + "/",
        output_format=str(tmp_path / "out") + "/",
        projection_path=None,
        voxel_size=[0.32, 0.32, 1],
        first=0,
        last=5,
        ref_TP=1,
        trsf_type="rigid",
    )
    params.update(kwargs)
    return TimeParameters(params)


@pytest.mark.parametrize(
    "output_format, expected",
    [
        ("{d}/out/reg_t{{t:d}}.tif", "{d}/out/reg_t{{t:d}}.tif"),
        ("{d}/out/", "{d}/out/t{{t:d}}.tiff"),
        ("reg_t{{t:d}}.tif", "{d}/reg_t{{t:d}}.tif"),
    ],
)
def test_time_output_format(tmp_path, output_format, expected):
    p = _time_params(tmp_path, output_format=output_format.format(d=tmp_path))
    TimeRegistration.prepare_paths(p)
    assert p.A0_out == expected.format(d=tmp_path).replace("//", "/")


def test_time_klb_output_is_rejected(tmp_path):
    p = _time_params(tmp_path, output_format=f"{tmp_path}/out/r{{t:d}}.klb")
    assert not p.check_parameters_consistancy()
    with pytest.raises(ValueError, match="KLB"):
        TimeRegistration.prepare_paths(p)


def test_time_klb_input_is_rejected(tmp_path):
    p = _time_params(tmp_path, file_name="t{t:d}.klb")
    assert not p.check_parameters_consistancy()


def test_time_valid_parameters(tmp_path):
    assert _time_params(tmp_path).check_parameters_consistancy()


# --- Spatial registration parameters ---------------------------------------


def _spatial_params(folder, **kwargs):
    params = dict(
        path_to_data=str(folder) + "/",
        ref_im="t0.tiff",
        flo_ims=["t1.tiff"],
        trsf_paths=[str(folder / "trsf") + "/"],
        ref_voxel=[0.32, 0.32, 1],
        flo_voxels=[[0.32, 0.32, 1]],
        out_voxel=[0.32, 0.32, 1],
        out_pattern=str(folder / "out") + "/",
        trsf_types=["rigid"],
    )
    params.update(kwargs)
    return SpatialParameters(params)


def test_spatial_valid_parameters(tmp_path):
    assert _spatial_params(tmp_path).check_parameters_consistancy()


def test_spatial_requires_trsf_types(tmp_path):
    p = _spatial_params(tmp_path, trsf_types=[])
    assert not p.check_parameters_consistancy()


def test_spatial_test_init_without_trsf_types(tmp_path):
    p = _spatial_params(tmp_path, trsf_types=[], test_init=True)
    assert p.check_parameters_consistancy()


def test_spatial_apply_only_without_trsf_types(tmp_path):
    p = _spatial_params(tmp_path, trsf_types=[], compute_trsf=False)
    assert p.check_parameters_consistancy()


def test_spatial_klb_is_rejected(tmp_path):
    p = _spatial_params(tmp_path, ref_im="t0.klb")
    assert not p.check_parameters_consistancy()


# --- Registration with the vt binaries --------------------------------------


def _run_time(data, **kwargs):
    p = _time_params(data, **kwargs)
    config = data / "config.json"
    config.write_text(json.dumps(p.param_dict))
    tr = TimeRegistration(str(config))
    assert len(tr.params) == 1
    for p in tr.params:
        tr.prepare_paths(p)
        if p.compute_trsf:
            tr.compute_trsfs(p)
        if p.apply_trsf and p.trsf_type != "vectorfield":
            tr.apply_trsf(p)
    return p


@needs_vt
@pytest.mark.parametrize("trsf_type", ["translation", "rigid", "affine"])
def test_time_registration(data, trsf_type):
    _run_time(data, trsf_type=trsf_type)
    for t in range(6):
        out = imread(str(data / "out" / f"t{t}.tiff"))
        assert out.shape == (128, 111, 5)
    assert (data / "trsf" / "t000003-000001.txt").exists()


@needs_vt
def test_time_registration_sequential(data):
    _run_time(data, ref_path=None, sequential=True)
    assert (data / "out" / "t5.tiff").exists()


@needs_vt
def test_time_registration_padding(data):
    _run_time(data, padding=True)
    assert (data / "trsf" / "template.tif").exists()
    template = imread(str(data / "trsf" / "template.tif"))
    out = imread(str(data / "out" / "t3.tiff"))
    assert out.shape == template.shape


@needs_vt
def test_time_registration_apply_only(data):
    _run_time(data, apply_trsf=False)
    assert not (data / "out" / "t3.tiff").exists()
    _run_time(data, compute_trsf=False)
    assert (data / "out" / "t3.tiff").exists()


@needs_vt
def test_time_keep_vectorfield(data):
    _run_time(
        data, first=0, last=2, trsf_type="vectorfield", keep_vectorfield=True
    )
    assert (data / "trsf" / "t000000-000001.inr").exists()


@needs_vt
def test_spatial_registration(data):
    p = _spatial_params(data, trsf_types=["rigid", "affine"])
    sr = SpatialRegistration(p.param_dict, force_compute=False, quiet=True)
    sr.run_trsf()
    assert (data / "out" / "t1.tiff").exists()
    assert (data / "trsf" / "A1-affine.trsf").exists()
