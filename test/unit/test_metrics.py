import os
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage as spim
from numpy.testing import assert_allclose
from skimage import io
from skimage.morphology import ball

import porespy as ps
from porespy.tools import get_edt

edt = get_edt()
ps.settings.tqdm["disable"] = True


def _direct_two_point_correlation(im, edges):
    # Count valid voxel pairs for each signed displacement independently.
    sums = np.zeros(len(edges) - 1)
    counts = np.zeros_like(sums)
    for lag in product(*(range(1 - n, n) for n in im.shape)):
        radius = np.sqrt(sum(d**2 for d in lag))
        index = np.searchsorted(edges, radius, side="right") - 1
        if not 0 <= index < len(sums):
            continue
        a = im[tuple(slice(max(0, -d), min(n, n - d)) for d, n in zip(lag, im.shape))]
        b = im[tuple(slice(max(0, d), min(n, n + d)) for d, n in zip(lag, im.shape))]
        sums[index] += np.count_nonzero(a & b) / a.size
        counts[index] += 1
    return sums / np.maximum(counts, 1)


@pytest.mark.parametrize("shape", [(5, 8), (4, 5, 11), (1, 4, 7)])
@pytest.mark.parametrize("bins", [np.int64(2), [0, 0.5, 1, np.sqrt(2), 2.4, 5, 20]])
def test_tpcf_fft_matches_direct_counts(shape, bins):
    rng = np.random.default_rng(654)
    im = rng.random(shape) < 0.4
    im.flat[0] = im.flat[-1] = True
    result = ps.metrics.two_point_correlation(im, voxel_size=0.25, bins=bins)
    edges = result.bin_edges / 0.25
    if not isinstance(bins, np.integer):
        assert_allclose(edges, bins)
    expected = _direct_two_point_correlation(im, edges)
    assert_allclose(result.probability_scaled, expected, atol=1e-14)
    assert_allclose(result.probability, expected / im.mean(), atol=1e-14)
    assert_allclose(result.pdf, expected, atol=1e-14)
    assert_allclose(result.distance, (edges[1:] + edges[:-1]) * 0.125)


def test_tpcf_fft_phase_indicator_and_empty_phase():
    labels = np.array([[1, 2, 2], [0, 1, 0], [2, 0, 1]])
    bins = [0, 1, 1.25, 1.4, 2, 3]
    result = ps.metrics.two_point_correlation(labels, bins=bins)
    expected = _direct_two_point_correlation(labels == 1, bins)
    assert_allclose(result.probability_scaled, expected)
    assert result.probability_scaled[0] == 1 / 3
    assert result.probability_scaled[2] == 0  # No displacement in this bin.
    empty = ps.metrics.two_point_correlation(labels == 3, bins=bins)
    assert np.all(empty.probability_scaled == 0)
    assert np.all(np.isnan(empty.probability))


def test_tpcf_fft_does_not_wrap_pairs():
    im = np.array([[True, False, False, False, True]])
    bins = [0, 1, 2, 4, 5, 6]
    result = ps.metrics.two_point_correlation(im, bins=bins)
    assert_allclose(result.probability_scaled, [0.4, 0, 0, 1, 0])


@pytest.mark.parametrize(
    ("shape", "bins"),
    [((5, 8), 10), ((4, 5, 11), [0, 1, np.sqrt(2), 3, 5, 20])],
)
def test_tpcf_fft_cupy_matches_direct_counts(shape, bins):
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    im = np.random.default_rng(654).random(shape) < 0.4
    from_host = ps.metrics.two_point_correlation(im, bins=bins, backend="cupy")
    device_bins = bins if isinstance(bins, int) else cp.asarray(bins)
    from_device = ps.metrics.two_point_correlation(cp.asarray(im), bins=device_bins)
    expected = _direct_two_point_correlation(im, from_host.bin_edges)
    for result in (from_host, from_device):
        assert isinstance(result.probability_scaled, np.ndarray)
        assert_allclose(result.bin_edges, from_host.bin_edges)
        assert_allclose(result.probability_scaled, expected, atol=1e-14)


class MetricsTest:
    def setup_class(self):
        np.random.seed(0)
        self.im2D = ps.generators.lattice_spheres(
            shape=[101, 101], r=5, spacing=15, lattice="square"
        )
        self.im2D_big = ps.generators.lattice_spheres(
            shape=[500, 500], r=10, spacing=25, lattice="square"
        )
        self.im3D = ps.generators.lattice_spheres(
            shape=[51, 51, 51], r=4, spacing=14, lattice="cubic"
        )
        self.blobs = ps.generators.blobs(
            shape=[101, 101, 101],
            porosity=0.500148014997559,
            blobiness=[1, 2, 3],
            seed=0,
            periodic=False,
        )
        assert self.blobs.sum() / self.blobs.size == 0.500148014997559
        path = Path(
            os.path.realpath(__file__), "../../../test/fixtures/partitioned_regions.tif"
        )
        self.regions = np.array(io.imread(path))

    def test_porosity(self):
        im = ps.generators.blobs([300, 300], porosity=0.6, seed=1)
        phi = ps.metrics.porosity(im)
        assert np.allclose(phi, 0.6)
        phi = ps.metrics.porosity(im, fill_surface=True, fill_closed=False)
        # 2,741 voxels have one connected boundary opening. The 15,591
        # nonpercolating voxels with separate openings must remain pore space.
        assert np.allclose(phi, (54000 - 2741) / 90000)
        phi = ps.metrics.porosity(im, fill_surface=False, fill_closed=True)
        assert np.allclose(phi, 0.5996222222222222)
        phi = ps.metrics.porosity(im, fill_surface=True, fill_closed=True)
        assert np.allclose(phi, (54000 - 2741 - 34) / 90000)

    @pytest.mark.parametrize("ndim", [2, 3])
    @pytest.mark.parametrize("fill_surface", [False, True])
    @pytest.mark.parametrize("fill_closed", [False, True])
    def test_porosity_filling_known_pore_components(self, ndim, fill_surface, fill_closed):
        plane = np.zeros((30, 30), dtype=bool)
        plane[:3, :3] = True  # One corner opening: 9 surface voxels.
        plane[10:12, 10:12] = True  # Closed pore: 4 voxels.
        plane[:7, 20] = plane[6, :21] = True  # Adjacent-face tunnel: 27 voxels.
        plane[20:, 5] = plane[20:, 15] = plane[20, 5:16] = True  # Same-face tunnel: 29.
        plane[:, 27] = True  # Opposite-face spanning pore: 30 voxels.
        im = plane
        if ndim == 3:
            im = np.zeros((30, 30, 5), dtype=bool)
            im[:, :, 2] = plane
        original = im.copy()
        assert im.sum() == 99
        expected = (99 - 9 * fill_surface - 4 * fill_closed) / im.size
        phi = ps.metrics.porosity(im, fill_surface=fill_surface, fill_closed=fill_closed)
        assert_allclose(phi, expected)
        assert np.array_equal(im, original)

    @pytest.mark.parametrize("dtype", [bool, int, np.uint8])
    def test_porosity_mask_excludes_outside_voxels(self, dtype):
        im = ps.generators.blobs([100, 100], porosity=0.6, seed=1)
        mask = ps.generators.cylindrical_plug(shape=[100, 100]).astype(bool)
        expected = im[mask].sum() / mask.sum()
        assert_allclose(ps.metrics.porosity(im.astype(dtype), mask=mask), expected)
        # Labelling the outside voxels with 2 must be equivalent
        im = im.astype(int)
        im[~mask] = 2
        assert_allclose(ps.metrics.porosity(im), expected)

    @pytest.mark.parametrize("fill_surface", [False, True])
    @pytest.mark.parametrize("fill_closed", [False, True])
    def test_porosity_filling_with_mask_or_labels(self, fill_surface, fill_closed):
        im = np.zeros((30, 30), dtype=bool)
        im[:3, :3] = True  # Surface pore: 9 voxels.
        im[10:12, 10:12] = True  # Closed pore: 4 voxels.
        im[:, 20] = True  # Spanning pore: 30 voxels.
        im[:, 25:] = True  # Outside of the domain.
        mask = np.ones_like(im)
        mask[:, 25:] = False
        expected = (43 - 9 * fill_surface - 4 * fill_closed) / mask.sum()
        kw = {"fill_surface": fill_surface, "fill_closed": fill_closed}
        assert_allclose(ps.metrics.porosity(im, mask=mask, **kw), expected)
        labelled = im.astype(int)
        labelled[~mask] = 2
        assert_allclose(ps.metrics.porosity(labelled, **kw), expected)

    def test_tpcf_fft_2d(self):
        tpcf_fft_1 = ps.metrics.two_point_correlation(self.im2D)
        tpcf_fft_2 = ps.metrics.two_point_correlation(self.im2D_big)
        # autocorrelation fn should level off at around the porosity
        t = 0.2
        phi1 = ps.metrics.porosity(im=self.im2D)
        assert np.sqrt((np.mean(tpcf_fft_1.probability[-5:]) - phi1) ** 2) < t
        phi2 = ps.metrics.porosity(im=self.im2D_big)
        assert np.sqrt((np.mean(tpcf_fft_2.probability[-5:]) - phi2) ** 2) < t
        # Must raise error if 1D image is supplied
        with pytest.raises(ValueError, match="2D or 3D"):
            ps.metrics.two_point_correlation(np.random.rand(10))

    def test_tpcf_fft_3d(self):
        tpcf_fft = ps.metrics.two_point_correlation(self.im3D)
        t = 0.2
        phi1 = ps.metrics.porosity(im=self.im3D)
        assert np.sqrt((np.mean(tpcf_fft.probability[-5:]) - phi1) ** 2) < t

    def test_tpcf_fft_3d_scaled(self):
        # Lattice images have an oscillatory TPC that doesn't actually decay to
        # phi**2 at finite r, so use a non-periodic blob image to check the
        # asymptote.
        im = ps.generators.blobs(shape=[80, 80, 80], porosity=0.5, seed=0)
        tpcf = ps.metrics.two_point_correlation(im=im)
        phi1 = ps.metrics.porosity(im=im)
        # The first value at r = 0 should be equal to porosity
        assert np.abs(tpcf.probability_scaled[0] - phi1) < 0.01
        # The function should decay to phi**2
        assert np.abs(np.mean(tpcf.probability_scaled[-5:] - phi1**2)) < 0.01

    def test_tpcf_fft_averages_over_all_orthants(self):
        # Regression test for #966. The FFT TPC must average S2(r, theta) over
        # all radial directions. If it summed only one orthant, the result on
        # an anisotropic image would change under axis flips. The radial
        # average is invariant under flips, so the curve must too.
        im = ps.generators.blobs(
            shape=[200, 200], porosity=0.5, blobiness=[4, 1], seed=0)
        tpcf_orig = ps.metrics.two_point_correlation(im, bins=30)
        tpcf_flip0 = ps.metrics.two_point_correlation(im[::-1], bins=30)
        tpcf_flip1 = ps.metrics.two_point_correlation(im[:, ::-1], bins=30)
        np.testing.assert_allclose(
            tpcf_orig.probability, tpcf_flip0.probability, atol=1e-10)
        np.testing.assert_allclose(
            tpcf_orig.probability, tpcf_flip1.probability, atol=1e-10)
        # And the asymptote must hit phi (so probability_scaled hits phi**2),
        # which the pre-fix periodic-FFT version missed on this image.
        phi = im.mean()
        assert abs(tpcf_orig.probability[-5:].mean() - phi) < 0.02

    def test_pore_size_distribution(self):
        mip = ps.filters.porosimetry(self.im3D)
        psd = ps.metrics.pore_size_distribution(mip)
        assert np.sum(psd.satn) == 1.0

    def test_two_point_correlation_bf(self):
        from porespy.metrics._funcs import two_point_correlation_bf

        tpcf_bf = two_point_correlation_bf(self.im2D, spacing=4)
        # autocorrelation fn should level off at around the porosity
        tol = 0.05
        phi1 = ps.metrics.porosity(im=self.im2D)
        assert np.sqrt((np.mean(tpcf_bf.probability[-5:]) - phi1) ** 2) < tol

    def test_rev(self):
        rev = ps.metrics.rev_porosity(self.blobs)
        assert (np.mean(rev.porosity) - 0.5) ** 2 < 0.05

    def test_radial_density(self):
        dt = edt(self.blobs)
        den = ps.metrics.radial_density_distribution(dt)
        assert den.cdf.max() == 1

    def test_props_to_DataFrame(self):
        label = spim.label(self.im2D)[0]
        rp = ps.metrics.regionprops_3D(label)
        ps.metrics.props_to_DataFrame(rp)

    def test_prop_to_image(self):
        label = spim.label(self.im2D)[0]
        rp = ps.metrics.regionprops_3D(label)
        ps.metrics.prop_to_image(rp, self.im2D.shape, "solidity")

    def test_porosity_profile(self):
        im = ps.generators.lattice_spheres(shape=[999, 999], r=15, spacing=38)
        p = ps.metrics.porosity_profile(im, axis=0)
        assert p.porosity.max() == 1.0
        assert_allclose(p.porosity.min(), 0.24524524524524523)

    def test_porosity_profile_ndim_check(self):
        ps.metrics.porosity_profile(self.im2D, axis=0)
        ps.metrics.porosity_profile(self.im2D, axis=1)
        with pytest.raises(Exception):
            ps.metrics.porosity_profile(self.im2D, axis=2)

    def test_porosity_profile_voxel_size(self):
        im = ps.generators.lattice_spheres(shape=[200, 200], r=15, spacing=38)
        p_vox = ps.metrics.porosity_profile(im, axis=0)
        p_phys = ps.metrics.porosity_profile(im, axis=0, voxel_size=2.5e-6)
        assert_allclose(p_phys.position, p_vox.position * 2.5e-6)
        assert_allclose(p_phys.porosity, p_vox.porosity)

    def test_linear_density(self):
        im = ps.filters.distance_transform_lin(self.im2D, axis=0, mode="both")
        ps.metrics.lineal_path_distribution(im)

    def test_chord_length_distribution_2D(self):
        chords = ps.filters.apply_chords(self.im2D)
        cld = ps.metrics.chord_length_distribution(chords, normalization="length")
        assert not hasattr(cld, "LogL")
        cld = ps.metrics.chord_length_distribution(chords, normalization="length", log=1)
        assert hasattr(cld, "LogL")
        with pytest.raises(Exception):
            cld = ps.metrics.chord_length_distribution(chords, normalization="unsupported_norm")

    def test_chord_length_distribution_3D(self):
        chords = ps.filters.apply_chords(self.im3D)
        ps.metrics.chord_length_distribution(chords, normalization="length")

    def test_chord_counts(self):
        im = np.ones([100, 50])
        crds = ps.filters.apply_chords(im, spacing=1, trim_edges=False)
        c = ps.metrics.chord_counts(crds)
        assert np.all(c == 100)
        crds = ps.filters.apply_chords(im, spacing=1, trim_edges=False, axis=1)
        c = ps.metrics.chord_counts(crds)
        assert np.all(c == 50)

    @pytest.mark.skip(reason="Passes locally, fails on GitHub!")
    def test_mesh_surface_area(self):
        region = self.regions == self.regions.max()
        mesh = ps.tools.mesh_region(region)
        a = ps.metrics.mesh_surface_area(mesh)
        # assert np.around(a, decimals=2) == 258.3
        b = ps.metrics.mesh_surface_area(verts=mesh.verts, faces=mesh.faces)
        # assert np.around(b, decimals=2) == np.around(a, decimals=2)
        with pytest.raises(Exception):
            mesh = ps.metrics.mesh_surface_area(mesh=None)

    def test_region_surface_areas(self):
        regions = self.regions
        areas = ps.metrics.region_surface_areas(regions)
        assert not np.any(np.isnan(areas))

    @pytest.mark.skip(reason="Passes locally, fails on GitHub!")
    def test_region_interface_areas(self):
        regions = self.regions
        areas = ps.metrics.region_surface_areas(regions)
        ia = ps.metrics.region_interface_areas(regions, areas)
        # assert np.all(ia.conns[0] == [2, 19])
        # assert np.around(ia.area[0], decimals=2) == 3.59

    def test_region_volumes(self):
        regions = self.regions[:50, :50, :50]
        vols_march = ps.metrics.region_volumes(regions=regions)
        vols_vox = ps.metrics.region_volumes(regions=regions, method="voxel")
        assert_allclose(
            vols_march[:5],
            [1498.85320453, 2597.90798652, 2158.34548652, 1281.17978573, 1172.39853573],
        )
        assert_allclose(vols_vox[:5], [1540.0, 2648.0, 2206.0, 1320.0, 1210.0])
        assert_allclose(np.mean(vols_march), 1907.8062788852674)
        assert_allclose(np.mean(vols_vox), 1952.125)

    def test_region_volumes_for_sphere(self):
        region = ball(10)
        vol_march = ps.metrics.region_volumes(regions=region)
        vol_vox = ps.metrics.region_volumes(region, method="voxel")
        assert_allclose(vol_march, 4102.28678846)
        assert_allclose(vol_vox, 4169.0)

    def test_phase_fraction(self):
        im = np.reshape(np.random.randint(0, 10, 1000), [10, 10, 10])
        labels = np.unique(im, return_counts=True)[1]
        counts = ps.metrics.phase_fraction(im, normed=False)
        counts = np.fromiter(counts.values(), int)
        assert np.all(labels == counts)
        fractions = ps.metrics.phase_fraction(im, normed=True)
        fractions = np.fromiter(fractions.values(), float)
        assert np.isclose(fractions.sum(), 1)
        assert np.allclose(fractions, counts / counts.sum())
        # The method must also work on boolean images
        counts = ps.metrics.phase_fraction(im.astype(bool))
        assert counts[0] == (im == 0).sum() / im.size
        assert counts[1] == (im != 0).sum() / im.size
        # The method should also work on float images
        im = np.array([0.5, 0.5, 1.5, 1.5, 12, 1.5, 12, 12, 12, 12])
        fractions = ps.metrics.phase_fraction(im, normed=True)
        k = np.fromiter(fractions.keys(), float)
        v = np.fromiter(fractions.values(), float)
        assert np.allclose(k, [0.5, 1.5, 12])
        assert np.allclose(v, [0.2, 0.3, 0.5])

    def test_rev_porosity(self):
        im = ps.generators.lattice_spheres(
            shape=[999, 999],
            r=15,
            offset=4,
            smooth=True,
            lattice="sc",
        )
        rev = ps.metrics.rev_porosity(im)
        assert_allclose(np.average(rev.porosity), im.sum() / im.size, rtol=1e-1)

        im = ps.generators.lattice_spheres(
            shape=[151, 151, 151],
            r=9,
            offset=4,
            smooth=True,
            lattice="sc",
        )
        rev = ps.metrics.rev_porosity(im)
        assert_allclose(np.average(rev.porosity), im.sum() / im.size, rtol=1e-1)

    def test_rev_porosity_with_slices(self):
        im = ps.generators.blobs(shape=[100, 100], porosity=0.5, seed=0)
        slices = ps.tools.get_slices_random(im=im, n=10)
        rev = ps.metrics.rev_porosity(im, slices=slices)
        assert len(rev.porosity) == 10
        assert len(rev.volume) == 10
        assert np.all(rev.porosity >= 0)
        assert np.all(rev.porosity <= 1)
        assert np.all(rev.volume > 0)

    def test_rev_tortuosity(self):
        im = ps.generators.blobs(shape=[100, 100], porosity=0.5, seed=0)
        rev = ps.metrics.rev_tortuosity(im, n=10, axis=0)
        assert hasattr(rev, "porosity_orig")
        assert hasattr(rev, "porosity_perc")
        assert hasattr(rev, "g")
        assert hasattr(rev, "tau")
        assert hasattr(rev, "volume")
        assert hasattr(rev, "length")
        assert hasattr(rev, "axis")
        assert hasattr(rev, "time")
        assert hasattr(rev, "slice")
        assert len(rev.porosity_orig) == 10
        assert np.all(rev.porosity_orig >= 0)
        assert np.all(rev.porosity_orig <= 1)
        assert np.all(rev.volume > 0)
        rev = ps.metrics.rev_tortuosity(im, n=10, axis=None)
        assert len(rev.porosity_orig) == 20

    def test_rev_tortuosity_with_slices(self):
        im = ps.generators.blobs(shape=[100, 100], porosity=0.5, seed=0)
        slices = ps.tools.get_slices_random(im=im, n=10)
        rev = ps.metrics.rev_tortuosity(im, slices=slices, axis=0)
        assert len(rev.porosity_orig) == 10
        assert len(rev.volume) == 10
        assert np.all(rev.porosity_orig >= 0)
        assert np.all(rev.porosity_orig <= 1)
        assert np.all(rev.volume > 0)

    def test_rev_tortuosity_3d(self):
        im = ps.generators.blobs(shape=[50, 50, 50], porosity=0.5, seed=0)
        rev = ps.metrics.rev_tortuosity(im, n=10)
        assert len(rev.porosity_orig) == 30  # 10 samples * 3 axes
        assert np.all(rev.porosity_orig >= 0)
        assert np.all(rev.porosity_orig <= 1)
        assert np.all(rev.volume > 0)

    def test_satn_profile_axis(self):
        satn = np.tile(np.atleast_2d(np.linspace(1, 0.01, 100)), (100, 1))
        satn[:25, :] = 0
        satn[-25:, :] = -1
        prof1 = ps.metrics.satn_profile(satn=satn, s=0.5, axis=1, span=1, mode="tile")
        assert len(prof1.saturation) == 100
        assert prof1.saturation[0] == 0
        assert prof1.saturation[-1] == 2 / 3
        assert prof1.saturation[49] == 0
        assert prof1.saturation[50] == 2 / 3
        prof1 = ps.metrics.satn_profile(satn=satn, s=0.5, axis=0, span=1, mode="tile")
        assert len(prof1.saturation) == 100
        assert np.isnan(prof1.saturation[0])
        assert prof1.saturation[-1] == 0
        assert prof1.saturation[50] == 0.5

    def test_satn_profile_span(self):
        satn = np.tile(np.atleast_2d(np.linspace(1, 0.01, 100)), (100, 1))
        satn[:25, :] = 0
        satn[-25:, :] = -1
        prof1 = ps.metrics.satn_profile(satn=satn, s=0.5, axis=1, span=20, mode="tile")
        assert len(prof1.saturation) == 5
        assert prof1.saturation[0] == 0
        assert prof1.saturation[-1] == 2 / 3
        assert prof1.saturation[2] == 1 / 3
        prof1 = ps.metrics.satn_profile(satn=satn, s=0.5, axis=1, span=20, mode="slide")
        # assert len(prof1.saturation) == 80
        assert prof1.saturation[31] == 1 / 30
        assert prof1.saturation[48] == 0.6

    def test_satn_profile_voxel_size(self):
        satn = np.tile(np.atleast_2d(np.linspace(1, 0.01, 100)), (100, 1))
        satn[:25, :] = 0
        satn[-25:, :] = -1
        p_vox = ps.metrics.satn_profile(satn=satn, s=0.5, axis=1, span=1)
        p_phys = ps.metrics.satn_profile(
            satn=satn, s=0.5, axis=1, span=1, voxel_size=2.5e-6)
        assert_allclose(p_phys.position, p_vox.position * 2.5e-6)
        assert_allclose(p_phys.saturation, p_vox.saturation)

    def test_satn_profile_threshold(self):
        satn = np.tile(np.atleast_2d(np.linspace(1, 0.01, 100)), (100, 1))
        satn[:25, :] = 0
        satn[-25:, :] = -1
        prof1 = ps.metrics.satn_profile(satn=satn, s=0.5, axis=1, span=1, mode="tile")
        t = (satn <= 0.5) * (satn > 0)
        im = satn != 0
        prof2 = ps.metrics.satn_profile(satn=t, im=im, axis=1, span=1, mode="tile")
        assert len(prof1.saturation) == 100
        assert len(prof2.saturation) == 100
        assert np.all(prof1.saturation == prof2.saturation)
        prof1 = ps.metrics.satn_profile(satn=satn, s=0.5, axis=1, span=10, mode="tile")
        prof2 = ps.metrics.satn_profile(satn=t, im=im, axis=1, span=10, mode="tile")
        assert np.all(prof1.saturation == prof2.saturation)
        prof1 = ps.metrics.satn_profile(satn=satn, s=0.5, axis=1, span=20, mode="slide")
        prof2 = ps.metrics.satn_profile(satn=t, im=im, axis=1, span=20, mode="slide")
        assert np.all(prof1.saturation == prof2.saturation)

    def test_satn_profile_exception(self):
        satn = np.tile(np.atleast_2d(np.linspace(0.4, 0.01, 100)), (100, 1))
        satn[:25, :] = 0
        satn[-25:, :] = -1
        with pytest.raises(Exception):
            _ = ps.metrics.satn_profile(satn=satn, s=0.5)

    def test_pc_map_to_pc_curve_drainage_with_trapping_and_residual(self):
        vx = 50e-6
        im = ps.generators.blobs(
            shape=[200, 200],
            porosity=0.5088,
            blobiness=2,
            seed=0,
            periodic=False,
        )
        assert im.sum() / im.size == 0.5088
        mio = ps.filters.porosimetry(im)
        trapped = im * (~ps.filters.fill_closed_pores(im))
        residual = im * (~trapped) * (mio < mio.mean())
        pc = ps.filters.capillary_transform(im, voxel_size=vx, sigma=0.072, theta=110)
        pc[trapped] = np.inf
        pc[residual] = -np.inf
        d = ps.metrics.pc_map_to_pc_curve(pc=pc, im=im, mode="drainage")
        assert d.snwp[0] == residual.sum() / im.sum()
        assert d.snwp[-1] == (im.sum() - trapped.sum()) / im.sum()

    def test_pc_map_to_pc_curve_invasion_with_trapping(self):
        vx = 50e-6
        im = ps.generators.blobs(
            shape=[200, 200],
            porosity=0.5088,
            blobiness=2,
            seed=0,
            periodic=False,
        )
        assert im.sum() / im.size == 0.5088
        ibip = ps.simulations.ibip(im=im)
        pc = -2 * 0.072 * np.cos(np.radians(110)) / (ibip.im_size * vx)
        trapped = ibip.im_seq == -1
        # residual = pc*im > 500
        pc[trapped] = np.inf
        seq = ibip.im_seq
        d = ps.metrics.pc_map_to_pc_curve(pc=pc, im=im, seq=seq)
        # assert d.snwp[0] == residual.sum()/im.sum()
        assert d.snwp[-1] == (im.sum() - trapped.sum()) / im.sum()

    def test_pc_map_to_pc_curve_compare_invasion_to_drainage(self):
        im = ps.generators.blobs(
            shape=[200, 200],
            porosity=0.6185,
            blobiness=1,
            seed=0,
            periodic=False,
        )
        assert im.sum() / im.size == 0.6185
        im = ps.filters.fill_invalid_pores(im, conn="max")
        inlets = ps.generators.borders(shape=im.shape, mode="faces")
        pc = ps.filters.capillary_transform(im=im, sigma=0.01, theta=180, voxel_size=1e-5)

        # Do drainage
        drn = ps.simulations.drainage(im, pc=pc, inlets=inlets, steps=None)
        d1 = ps.metrics.pc_map_to_pc_curve(pc=drn.im_pc, im=im)

        # Using the original ibip, which requires that sequence be supplied
        inv = ps.simulations.injection(im=im, pc=pc, inlets=inlets)
        d2 = ps.metrics.pc_map_to_pc_curve(pc=inv.im_pc, im=im, seq=inv.im_seq, mode="drainage")

        # Ensure the high and low saturations are all the same
        assert d1.snwp[0] == d2.snwp[0]
        assert d1.snwp[-1] == d2.snwp[-1]

        # These graphs should lie perfectly on top of each other
        # import matplotlib.pyplot as plt
        # plt.step(d1.pc, d1.snwp, 'r-o', where='post')
        # plt.step(d2.pc, d2.snwp, 'g.-', where='post')

    def test_pc_map_to_pc_curve_end_points_drainage(self):
        im = ps.generators.blobs(
            shape=[200, 200],
            porosity=0.6185,
            blobiness=1,
            seed=0,
            periodic=False,
        )
        assert im.sum() / im.size == 0.6185
        im = ps.filters.fill_invalid_pores(im, conn="max")
        inlets = ps.generators.faces(shape=im.shape, inlet=0)
        pc = ps.filters.capillary_transform(im)
        drn = ps.simulations.drainage(im=im, pc=pc, inlets=inlets)
        pc_curve = ps.metrics.pc_map_to_pc_curve(
            im=im, pc=drn.im_pc, mode="drainage", fix_ends=True
        )
        assert pc_curve.pc[0] == pc_curve.pc[1]
        assert pc_curve.snwp[0] == 0
        assert pc_curve.snwp[-1] == 1

        pc_curve = ps.metrics.pc_map_to_pc_curve(
            im=im, pc=drn.im_pc, mode="drainage", fix_ends=False
        )
        assert pc_curve.pc[0] != pc_curve.pc[1]
        assert pc_curve.snwp[0] > 0
        assert pc_curve.snwp[-1] == 1
        assert np.all(np.unique(drn.im_pc[im]) == pc_curve.pc)

    def test_pc_map_to_pc_curve_end_points_imbibition(self):
        im = ps.generators.blobs(
            shape=[200, 200],
            porosity=0.6185,
            blobiness=1,
            seed=0,
            periodic=False,
        )
        assert im.sum() / im.size == 0.6185
        im = ps.filters.fill_invalid_pores(im, conn="max")
        inlets = ps.generators.faces(shape=im.shape, inlet=0)
        pc = ps.filters.capillary_transform(im=im)
        imb = ps.simulations.imbibition(im=im, pc=pc, inlets=inlets)

        pc_curve = ps.metrics.pc_map_to_pc_curve(
            im=im, pc=imb.im_pc, mode="imbibition", fix_ends=True
        )
        assert pc_curve.pc[0] == pc_curve.pc[1]
        assert pc_curve.snwp[-1] == 0
        assert pc_curve.snwp[0] == 1

        pc_curve = ps.metrics.pc_map_to_pc_curve(
            im=im, pc=imb.im_pc, mode="imbibition", fix_ends=False
        )
        assert pc_curve.pc[0] != pc_curve.pc[1]
        assert pc_curve.snwp[-1] == 0
        assert pc_curve.snwp[0] < 1
        assert np.all(np.unique(imb.im_pc[im])[::-1] == pc_curve.pc)

        pc_curve = ps.metrics.pc_map_to_pc_curve(
            im=im, pc=imb.im_pc, seq=imb.im_seq, mode="imbibition", fix_ends=True
        )
        assert pc_curve.pc[0] == pc_curve.pc[1]
        assert pc_curve.snwp[-1] == 0
        assert pc_curve.snwp[0] == 1

    def test_qbip_and_ibip_are_equivalent(self):
        im = ps.generators.blobs(
            shape=[200, 200],
            porosity=0.6185,
            blobiness=1,
            seed=0,
            periodic=False,
        )
        assert im.sum() / im.size == 0.6185
        im = ps.filters.fill_invalid_pores(im, conn="max")
        inlets = ps.generators.borders(shape=im.shape, mode="faces")

        ibip = ps.simulations.ibip(im=im, inlets=inlets, return_sizes=True)
        qbip = ps.simulations.qbip(im=im, pc=None, inlets=inlets, return_sizes=True)
        assert np.all(ibip.im_seq == qbip.im_seq)  # Sequence images match
        assert np.all(ibip.im_size == qbip.im_size)  # Size images match

    def test_bond_number(self):
        from edt import edt
        im = ~ps.generators.borders([200, 20], mode="faces")
        delta_rho, g, sigma, vx = 1000, 9.81, 0.01, 1e-4
        kwargs = {"delta_rho": delta_rho, "g": g, "sigma": sigma, "voxel_size": vx}
        # Pinning bo to a fixed number is platform-fragile: the dt/lt distributions
        # are integer-valued, so the median sits on a cliff and tiny FP drift
        # flips it. Instead, derive R from the same source/method that
        # bond_number uses and check the closed-form Bo = |ρg|·(R·vx)²/σ.
        Bo = lambda R: abs(delta_rho * g) * (R * vx) ** 2 / sigma
        lt = ps.filters.local_thickness(im)[im]
        dt = edt(im)[im]
        bo = ps.metrics.bond_number(im=im, source="lt", **kwargs)
        assert np.isclose(bo, Bo(np.median(lt)), rtol=1e-4)
        bo = ps.metrics.bond_number(im=im, source="lt", method="min", **kwargs)
        assert np.isclose(bo, Bo(np.amin(lt)), rtol=1e-4)
        bo = ps.metrics.bond_number(im=im, source="dt", **kwargs)
        assert np.isclose(bo, Bo(np.median(dt)), rtol=1e-4)
        bo = ps.metrics.bond_number(im=im, source="dt", method="max", **kwargs)
        assert np.isclose(bo, Bo(np.amax(dt)), rtol=1e-4)

    def test_is_percolating(self):
        im = np.ones([20, 20], dtype=bool)
        im[:, 10:12] = False
        im[10, 10] = True
        im[11, 11] = True
        assert ps.metrics.is_percolating(im=im, axis=0)
        assert not ps.metrics.is_percolating(im=im, axis=1, conn="min")
        assert ps.metrics.is_percolating(im=im, axis=1, conn="max")
        assert ps.metrics.is_percolating(im=im, axis=None) == [True, False]
        assert ps.metrics.is_percolating(im=im, axis=None, conn="max") == [True, True]

    def test_pecolating_porosity(self):
        im = np.ones([20, 20], dtype=bool)
        im[:10, 10] = False
        im[10:, 11] = False
        e = im.sum() / im.size
        assert ps.metrics.percolating_porosity(im, axis=0, conn="min") == e
        assert ps.metrics.percolating_porosity(im, axis=1, conn="min") == 0
        assert ps.metrics.percolating_porosity(im, axis=0, conn="max") == e
        assert ps.metrics.percolating_porosity(im, axis=1, conn="max") == e

    def test_find_porosity_threshold(self):
        im = ps.generators.lattice_spheres([31, 51], r=15, offset=5, spacing=30)
        ep = ps.metrics.find_porosity_threshold(im, axis=0)
        assert ep.eps_thresh == 0.4484503478810879
        ep = ps.metrics.find_porosity_threshold(im, axis=1)
        assert ep.eps_thresh == 0.05439595192915876


if __name__ == "__main__":
    t = MetricsTest()
    self = t
    t.setup_class()
    for item in t.__dir__():
        if item.startswith("test"):
            print(f"Running test: {item}")
            t.__getattribute__(item)()
