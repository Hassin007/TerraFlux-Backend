from io import BytesIO
from unittest.mock import Mock
from urllib.parse import unquote

import pandas as pd
import pytest
from cartopy.mpl.geoaxes import GeoAxes
from fastapi.testclient import TestClient
from matplotlib.colors import to_rgb
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure

from backend import main, visualization
from backend.auth import Account, require_account
from backend.visualization import data, registry
from tools import boundary_tool, climate_router, climate_tool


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
    render = Mock(return_value=(Figure(figsize=(1, 1)), {}))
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
    monkeypatch.setattr(main, "_prepare_figure_and_render_sync", lambda _: (Figure(), {}))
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
        colorbar = next(axis for axis in figure.axes if axis.get_ylabel() == "2-m Minimum Air Temperature (°C)")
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
