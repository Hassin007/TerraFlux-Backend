from io import BytesIO
from contextlib import nullcontext
from base64 import b64decode
from unittest.mock import Mock
from urllib.parse import unquote
import warnings

import pandas as pd
import numpy as np
import pytest
from cartopy.mpl.geoaxes import GeoAxes
from fastapi.testclient import TestClient
from matplotlib.colors import to_rgb
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from PIL import Image
from shapely.geometry import Polygon
from shapely.geometry import mapping, MultiPolygon, box

from backend import main, visualization
from backend.auth import Account, require_account
from backend.tools import map_surface
from backend.tools.map_surface import MapSurface, interpolate_canvas_samples, mainland_view
from backend.visualization import data, registry
from backend.visualization.spatial import spatial_map
from tools import boundary_tool, climate_router, climate_tool, gee_climate


VARIABLE = "temperature_2m_mean"
FIGURE = {"region_name": "Test region", "latitude": 30.0, "longitude": 70.0, "variable": VARIABLE}


@pytest.fixture
def figure_client(monkeypatch):
    monkeypatch.setitem(
        main.app.dependency_overrides, require_account, lambda: Account(uid="alice", email="alice@example.test"),
    )
    monkeypatch.setattr(climate_router, "get_routing_decision", lambda *args: {"engine": "gee"})
    return TestClient(main.app)


@pytest.mark.parametrize(("figure_type", "plot_name"), [
    ("anomaly", "plot_climate_anomaly"),
    ("heatmap", "plot_year_month_heatmap"),
])
def test_figure_uses_selected_baseline_outside_chart_years(figure_client, monkeypatch, figure_type, plot_name):
    chart = {"daily": {"time": ["2023-01-01", "2024-01-01"], VARIABLE: [20.0, 30.0]}}
    monkeypatch.setattr(registry, "fetch_historical_climate_series", Mock(return_value=chart))
    observed_intervals = []

    def fetch_reference(**kwargs):
        interval = (kwargs["start_date"], kwargs["end_date"])
        observed_intervals.append(interval)
        dates = pd.date_range(*interval)
        return {"daily": {"time": dates, VARIABLE: [10.0] * len(dates)}}

    monkeypatch.setattr(data, "fetch_historical_climate_series", fetch_reference)
    plot = Mock(return_value=Figure(figsize=(1, 1)))
    monkeypatch.setattr(registry, plot_name, plot)

    response = figure_client.post("/api/figure/preview", json={
        **FIGURE, "figure_type": figure_type, "start_year": 2023, "end_year": 2024, "baseline_period": "1991-2020",
    })

    assert response.status_code == 200
    assert observed_intervals == [
        ("1991-01-01", "2000-12-31"), ("2001-01-01", "2010-12-31"), ("2011-01-01", "2020-12-31"),
    ]
    plot_args = plot.call_args.kwargs
    assert plot_args["baseline_period"] == "1991-2020"
    assert plot_args["df"]["year"].tolist() == [2023, 2024]
    if figure_type == "anomaly":
        assert plot_args["baseline_mean"] == 10.0
        assert plot_args["df"]["anomaly"].tolist() == [10.0, 20.0]
    else:
        assert plot_args["df"]["value"].tolist() == [10.0, 20.0]


@pytest.mark.parametrize(("route", "figure_type"), [("preview", "anomaly"), ("export", "heatmap")])
def test_incomplete_reference_period_returns_explanation(figure_client, monkeypatch, route, figure_type):
    dates = pd.date_range("2020-01-01", "2020-12-31")
    archive = Mock(return_value={"daily": {"time": dates, VARIABLE: [20.0] * len(dates)}})
    monkeypatch.setattr(registry, "fetch_historical_climate_series", archive)
    monkeypatch.setattr(data, "fetch_historical_climate_series", archive)

    response = figure_client.post(f"/api/figure/{route}", json={
        **FIGURE, "figure_type": figure_type, "start_year": 2020, "end_year": 2021, "baseline_period": "1991-2020",
    })

    assert response.status_code == 422
    assert "1991-2020 baseline" in response.json()["detail"]


def test_figure_reuses_chart_observations_covering_the_complete_baseline(monkeypatch):
    dates = pd.date_range("2000-01-01", "2001-12-31")
    observations = data.build_climate_dataframe({"time": dates, VARIABLE: [15.0] * len(dates)})
    fetch = Mock()
    monkeypatch.setattr(data, "fetch_historical_climate_series", fetch)

    baseline = data.load_climate_baseline(observations, VARIABLE, "2000-2000", 30.0, 70.0)

    fetch.assert_not_called()
    assert len(baseline) == 366
    assert baseline["year"].unique().tolist() == [2000]


@pytest.mark.parametrize(("dpi", "expected"), [
    (None, 300), (150, 150), (300, 300), (600, 600), (0, None), (-1, None), (601, None),
])
def test_figure_export_validates_dpi_before_render(figure_client, monkeypatch, dpi, expected):
    render = Mock(return_value=nullcontext((Figure(figsize=(1, 1)), {})))
    export = Mock(return_value=BytesIO(b"figure"))
    monkeypatch.setattr(main, "_prepare_figure_and_render_sync", render)
    monkeypatch.setattr(visualization, "export_figure_to_buffer", export)
    payload = {**FIGURE, "dpi": dpi} if dpi is not None else FIGURE

    response = figure_client.post("/api/figure/export", json=payload)

    if expected is None:
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", "dpi"]
        render.assert_not_called()
        export.assert_not_called()
    else:
        assert response.status_code == 200
        assert response.content == b"figure"
        render.assert_called_once()
        assert export.call_args.kwargs["dpi"] == expected


@pytest.mark.parametrize("name", ["Tokyo", "東京", "दिल्ली", "São Paulo"])
def test_figure_export_preserves_place_name_in_download(figure_client, monkeypatch, name):
    monkeypatch.setattr(main, "_prepare_figure_and_render_sync", lambda _: nullcontext((Figure(), {})))
    monkeypatch.setattr(visualization, "export_figure_to_buffer", lambda *args, **kwargs: BytesIO(b"figure"))

    response = figure_client.post("/api/figure/export", json={**FIGURE, "region_name": name, "format": "pdf"})

    assert response.status_code == 200
    assert response.content == b"figure"
    disposition = response.headers["content-disposition"]
    assert disposition.isascii()
    expected = f"TerraFlux_{name.replace(' ', '_')}_anomaly_1980_2026.pdf"
    if name.isascii():
        assert disposition == f'attachment; filename="{expected}"'
    else:
        fallback, encoded = disposition.split("; filename*=UTF-8''")
        assert fallback.startswith('attachment; filename="TerraFlux_')
        assert fallback.endswith('.pdf"')
        assert unquote(encoded) == expected


@pytest.mark.parametrize("route", ["preview", "export"])
def test_saved_map_uses_interactive_color_scale(figure_client, monkeypatch, route):
    boundary = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {
            "type": "Polygon", "coordinates": [[[66, 24], [68, 24], [68, 26], [66, 26], [66, 24]]],
        }}],
    }
    points = [
        {"lon": 66.5, "lat": 24.5, "value": 10.0}, {"lon": 67.5, "lat": 24.5, "value": 8.0},
        {"lon": 67.5, "lat": 25.5, "value": 5.0}, {"lon": 66.5, "lat": 25.5, "value": 6.0},
    ]
    monkeypatch.setattr(boundary_tool, "get_boundary", lambda **kwargs: (boundary, None))
    monkeypatch.setattr(GeoAxes, "add_feature", lambda *args, **kwargs: None)
    sample = Mock(return_value={"point_results": points})
    monkeypatch.setattr(climate_tool, "sample_climate_grid", sample)
    inspected = []
    render = registry.plot_spatial_climate_map

    def check_scale(**kwargs):
        figure = render(**kwargs)
        map_axes = next(axis for axis in figure.axes if isinstance(axis, GeoAxes))
        mappable = next(artist for artist in map_axes.collections if isinstance(artist, QuadContourSet))
        assert (mappable.norm.vmin, mappable.norm.vmax) == (-15.0, 35.0)
        assert mappable.to_rgba(10.0)[:3] == pytest.approx(to_rgb("#84cc16"), abs=0.005)
        colorbar = next(axis for axis in figure.axes if axis.get_title() == "°C")
        assert [tick.get_text() for tick in colorbar.get_yticklabels()] == ["-15°", "10°", "35°+"]
        inspected.append(True)
        return figure

    monkeypatch.setattr(registry, "plot_spatial_climate_map", check_scale)
    result = figure_client.post(f"/api/figure/{route}", json={
        **FIGURE, "figure_type": "spatial_map", "variable": "temperature_2m_min", "admin_level": 2,
        "start_date": "2025-12-14", "end_date": "2026-12-12", "aggregation_mode": "min",
        "preset": "publication_single_col",
        "map_color_scale": {
            "unit": "°C",
            "stops": [
                {"value": -15, "color": "#312e81", "label": "-15°", "show_tick": True},
                {"value": 4, "color": "#10b981"},
                {"value": 10, "color": "#84cc16", "label": "10°", "show_tick": True},
                {"value": 35, "color": "#6b0000", "label": "35°+", "show_tick": True},
            ],
        },
        **({"climate_grid": points} if route == "preview" else {}),
    })

    assert result.status_code == 200
    assert inspected == [True]
    if route == "export":
        assert result.headers["content-type"] == "image/png"
        assert sample.call_args.kwargs["aggregation_mode"] == "min"
    else:
        assert result.json()["image_base64"].startswith("data:image/png;base64,")
        sample.assert_not_called()


def test_saved_map_rejects_unordered_color_stops(figure_client, monkeypatch):
    render = Mock()
    monkeypatch.setattr(main, "_prepare_figure_and_render_sync", render)
    response = figure_client.post("/api/figure/preview", json={
        **FIGURE, "figure_type": "spatial_map",
        "map_color_scale": {"unit": "°C", "stops": [
            {"value": 10, "color": "#84cc16"}, {"value": 5, "color": "#10b981"},
        ]},
    })
    assert response.status_code == 422
    render.assert_not_called()


COAST = {
    "type": "FeatureCollection",
    "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [
        [[66, 24], [68, 24], [68, 26], [67, 26], [66, 24]],
        [[67.30, 24.55], [67.70, 24.55], [67.70, 24.93], [67.30, 24.93], [67.30, 24.55]],
    ]}}],
}

RAIN_MAP = {
    **FIGURE, "region_name": "Karachi Division", "variable": "precipitation_sum",
    "figure_type": "spatial_map", "admin_level": 2, "start_date": "2025-12-14", "end_date": "2026-12-12",
    "dpi": 90, "map_color_scale": {"unit": "mm", "stops": [
        {"value": 100, "color": "#a0f0ed", "label": "100", "show_tick": True},
        {"value": 500, "color": "#005555", "label": "500+", "show_tick": True},
    ]},
}


@pytest.mark.parametrize("source", ["gee_tiles", "canvas_sampling"])
def test_publication_map_clips_surface_and_uses_selected_rainfall_scale(figure_client, monkeypatch, source):
    monkeypatch.setattr(boundary_tool, "get_boundary", lambda **kwargs: (COAST, None))
    monkeypatch.setattr(GeoAxes, "add_feature", lambda *args, **kwargs: None)
    sample = Mock(side_effect=AssertionError("Do not resample an active map layer"))
    monkeypatch.setattr(climate_tool, "sample_climate_grid", sample)
    for name in ("boundary_geometry", "mainland_view"):
        prepare = Mock(wraps=getattr(map_surface, name))
        monkeypatch.setattr(map_surface, name, prepare)
        monkeypatch.setattr(spatial_map, name, prepare)
    source_data = MapSurface(np.ma.array(np.full((32, 32), 300.0)), (66, 24, 68, 26), "gee_tiles")
    fetch = Mock(return_value=source_data)
    monkeypatch.setattr(gee_climate, "fetch_map_surface", fetch)
    render = registry.plot_spatial_climate_map
    seen = []

    def check_map(**kwargs):
        fig = render(**kwargs)
        ax = next(axis for axis in fig.axes if isinstance(axis, GeoAxes))
        scale = next(axis for axis in fig.axes if axis.get_title() == "mm")
        assert ax.get_position().x1 < scale.get_position().x0
        assert [tick.get_text() for tick in scale.get_yticklabels()] == ["100", "500+"]
        assert any(text.get_text() == "Karachi Division   │   14 Dec 2025 — 12 Dec 2026" for text in fig.texts)
        fig.canvas.draw()
        pixels = np.asarray(fig.canvas.buffer_rgba())

        def pixel(lon, lat):
            x, y = ax.transData.transform((lon, lat)).astype(int)
            return pixels[pixels.shape[0] - y - 1, x, :3] / 255

        assert pixel(67.72, 25.35) == pytest.approx(to_rgb("#50a2a1"), abs=0.025)
        assert pixel(67.48, 24.74) == pytest.approx(to_rgb("#e4edf0"), abs=0.015)  # polygon hole
        assert pixel(66.20, 25.55) == pytest.approx(to_rgb("#e4edf0"), abs=0.015)  # outside coast
        seen.append(True)
        return fig

    monkeypatch.setattr(registry, "plot_spatial_climate_map", check_map)
    request = {**RAIN_MAP, "map_layer": source}
    if source == "canvas_sampling":
        request["climate_grid"] = [
            {"lon": 67.32, "lat": 25.55, "value": 300}, {"lon": 67.77, "lat": 24.21, "value": 300},
        ]
    result = figure_client.post("/api/figure/preview", json=request)
    assert result.status_code == 200, result.json() if result.status_code != 200 else ""
    assert seen == [True]
    assert result.json()["metadata"]["map_layer"] == source
    assert Image.open(BytesIO(b64decode(result.json()["image_base64"].split(",")[1]))).format == "PNG"
    map_surface.boundary_geometry.assert_called_once_with(COAST)
    map_surface.mainland_view.assert_called_once()
    sample.assert_not_called()
    if source == "gee_tiles":
        fetch.assert_called_once_with(COAST, (66.0, 24.0, 68.0, 26.0), "precipitation_sum", "2025-12-14", "2026-12-12", "mean")
    else:
        fetch.assert_not_called()


@pytest.mark.parametrize(("format_type", "content_type", "signature"), [
    ("png", "image/png", b"\x89PNG"), ("svg", "image/svg+xml", b"<?xml"), ("pdf", "application/pdf", b"%PDF"),
])
def test_saved_canvas_map_download_formats(figure_client, monkeypatch, format_type, content_type, signature):
    monkeypatch.setattr(boundary_tool, "get_boundary", lambda **kwargs: (COAST, None))
    monkeypatch.setattr(GeoAxes, "add_feature", lambda *args, **kwargs: None)
    response = figure_client.post("/api/figure/export", json={
        **RAIN_MAP, "map_layer": "canvas_sampling", "format": format_type,
        "climate_grid": [{"lon": 67.32, "lat": 25.55, "value": 120}, {"lon": 67.77, "lat": 24.21, "value": 400}],
        "preset": "report_a4_portrait" if format_type == "pdf" else "presentation_16_9",
    })
    assert response.status_code == 200
    assert response.headers["content-type"] == content_type
    assert response.content.startswith(signature)
    if format_type == "svg":
        assert b"Karachi Division" in response.content and b"<clipPath" in response.content


def test_saved_earth_engine_layer_reports_provider_failure(figure_client, monkeypatch):
    monkeypatch.setattr(boundary_tool, "get_boundary", lambda **kwargs: (COAST, None))
    fetch = Mock(side_effect=RuntimeError("Earth Engine service offline"))
    monkeypatch.setattr(gee_climate, "fetch_map_surface", fetch)
    sample = Mock()
    monkeypatch.setattr(climate_tool, "sample_climate_grid", sample)

    response = figure_client.post("/api/figure/preview", json={**RAIN_MAP, "map_layer": "gee_tiles"})

    assert response.status_code == 503
    assert "Earth Engine map layer" in response.json()["detail"]
    sample.assert_not_called()


def test_canvas_sample_surface_matches_web_mercator_idw():
    polygon = Polygon([(66, 24), (68, 24), (68, 26), (66, 26)])
    surface = interpolate_canvas_samples(polygon, [
        {"lon": 66.8, "lat": 24.3, "value": 0}, {"lon": 67.9, "lat": 25.7, "value": 100},
    ])
    # Golden values from the live canvas algorithm at three cells, north row first.
    assert surface.values[[25, 99, 160], [170, 100, 74]].tolist() == pytest.approx([
        98.78634806273679, 31.766471270574527, 0.6586272994460395,
    ], abs=1e-6)


def test_saved_us_map_focuses_mainland_and_draws_without_wrapping(monkeypatch):
    mainland = box(-125, 25, -67, 49)
    alaska = box(-168, 55, -130, 70)
    outlying = box(178, 51, 179.9, 52)
    geometry = MultiPolygon([mainland, alaska, outlying])
    assert mainland_view(geometry).equals(mainland)
    monkeypatch.setattr(GeoAxes, "add_feature", lambda *args, **kwargs: None)
    monkeypatch.setattr(spatial_map, "_country_records", lambda: ())

    # Keep deliberately wide source coordinates to catch a recurrence of
    # Cartopy wrapping even if the viewport is already correctly focused.
    samples = [{"lon": -122, "lat": 38, "value": 5}, {"lon": -78, "lat": 34, "value": -10}]
    surface = interpolate_canvas_samples(geometry, samples)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Handling wrapped coordinates.*")
        fig = spatial_map.plot_spatial_climate_map(
            {"type": "Feature", "geometry": mapping(geometry)}, climate_grid=samples,
            region_name="United States", map_surface=surface,
        )
        try:
            fig.canvas.draw()
            ax = next(axis for axis in fig.axes if isinstance(axis, GeoAxes))
            assert ax.get_xlim()[0] > -150 and ax.get_xlim()[1] < -45
            assert any("United States (mainland view)" in text.get_text() for text in fig.texts)
            assert ax.images[0].get_clip_box() == ax.bbox
        finally:
            spatial_map.plt.close(fig)


def test_unreachable_country_labels_are_only_requested_once(monkeypatch):
    download = Mock(side_effect=OSError("offline"))
    monkeypatch.setattr(spatial_map.shapereader, "natural_earth", download)
    spatial_map._country_records.cache_clear()
    try:
        assert spatial_map._country_records() == ()
        assert spatial_map._country_records() == ()
        download.assert_called_once()
    finally:
        spatial_map._country_records.cache_clear()


@pytest.mark.parametrize(("source", "theme", "background", "expected"), [
    ("gee_tiles", "publication_light", "dark_center", "#ffffff"),
    ("gee_tiles", "dark_modern", "light", "#142536"),
    ("gee_tiles", "publication_light", "masked_center", "#142536"),
    ("gee_tiles", "publication_light", "partial_coverage", "#142536"),
    ("canvas_sampling", "publication_light", "dark_center", "#ffffff"),
    ("legacy", "publication_light", "dark_center", "#ffffff"),
])
def test_region_label_uses_the_shading_under_the_text(monkeypatch, source, theme, background, expected):
    west, south, east, north = (-125, 25, -67, 49)
    bounds = (west, south, east, north)
    boundary = {"type": "Feature", "geometry": mapping(box(*bounds))}
    monkeypatch.setattr(GeoAxes, "add_feature", lambda *args, **kwargs: None)
    scale = spatial_map.MapColorScale(unit="°C", stops=[
        {"value": -15, "color": "#312e81"}, {"value": 35, "color": "#f9edaf"},
    ])
    values = np.ma.array(np.full((200, 200), 35.0))
    if background == "dark_center":
        values[85:115, 72:128] = -15.0
    elif background == "masked_center":
        values[:] = -15.0
        values[85:115, 72:128] = np.ma.masked
    elif background == "partial_coverage":
        values[:] = -15.0
        bounds = (west, south, west + 10, north)
    surface = None
    samples = None
    if source == "gee_tiles":
        surface = MapSurface(values, bounds, source)
    elif source == "canvas_sampling":
        surface = MapSurface(values, bounds, source, np.linspace(west, east, 200), np.linspace(north, south, 200))
    else:
        samples = [{"lon": lon, "lat": lat, "value": -15} for lon, lat in [(-118, 30), (-82, 37), (-98, 44)]]

    fig = spatial_map.plot_spatial_climate_map(
        boundary, region_name="United States", admin_level=2, theme_name=theme,
        climate_grid=samples, map_surface=surface, map_color_scale=scale,
    )
    try:
        axes = next(ax for ax in fig.axes if isinstance(ax, GeoAxes))
        label = next(text for text in axes.texts if text.get_text() == " ".join("UNITED STATES"))
        assert label.get_color() == expected
    finally:
        spatial_map.plt.close(fig)
