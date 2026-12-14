from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from backend.main import ClimateRequest, _generate_climate_data_sync
from backend.routes import gee
from tools import boundary_tool, climate_router, climate_tool, gee_climate, openmeteo_client


VARIABLE = "temperature_2m_mean"
REQUEST = ClimateRequest(region_name="Test", start_date="2023-01-01", end_date="2023-12-31")
SUMMARY_KEYS = {"mean", "min", "max", "std", "p10", "p90"}


@pytest.fixture(autouse=True)
def boundary(monkeypatch):
    monkeypatch.setattr(boundary_tool, "get_boundary", lambda **kwargs: ({"features": [{}]}, None))
    monkeypatch.setattr(climate_router, "get_routing_decision", lambda *args: {"engine": "supported"})


@pytest.mark.parametrize("samples", [[0, None, float("nan"), float("inf"), 10], [None, float("nan")]])
def test_open_meteo_excludes_missing_samples(monkeypatch, samples):
    upstream = {
        "point_results": [
            {"lat": index, "lon": index, "values": {VARIABLE: value}}
            for index, value in enumerate(samples)
        ],
        "aggregated": {VARIABLE: {"unit": "°C", "mean": float("inf")}},
    }
    monkeypatch.setattr(climate_router, "route_spatial_grid", lambda **kwargs: upstream)

    status, result, _ = _generate_climate_data_sync(REQUEST)
    if len(samples) == 2:
        assert status == 502
        assert result["status"] == "error"
        return

    assert status == 200
    assert [point["value"] for point in result["points"]] == [0, 10]
    assert result["points_sampled"] == 2
    assert set(result["stats"]) == SUMMARY_KEYS
    assert result["stats"] == {"mean": 5, "min": 0, "max": 10, "std": 5, "p10": 1, "p90": 9}


@pytest.mark.parametrize("samples", [
    [{"id_num": 3, "first": 10}, {"id_num": 2, "first": float("inf")}, {"id_num": 0, "first": 0}],
    [],
])
def test_earth_engine_keeps_point_ids_and_excludes_masked_samples(monkeypatch, samples):
    earth_engine = Mock()
    image = earth_engine.Image.cat.return_value
    image.reduceRegions.return_value.getInfo.return_value = {
        "features": [{"properties": prop} for prop in samples],
    }
    image.reduceRegion.return_value.getInfo.return_value = {
        f"{VARIABLE}_mean": 7,
        f"{VARIABLE}_max": float("inf"),
    }
    cache = Mock()
    cache.get.return_value = None
    monkeypatch.setattr(gee_climate, "ee", earth_engine)
    monkeypatch.setattr(gee_climate, "_cache", cache)
    monkeypatch.setattr(gee_climate, "geometry_from_geojson", Mock())
    monkeypatch.setattr(gee_climate, "_extract_polygon", Mock())
    monkeypatch.setattr(gee_climate, "_generate_smart_grid_points", lambda *args, **kwargs: [
        (0, 0), (1, 1), (2, 2), (3, 3),
    ])
    monkeypatch.setattr(gee_climate, "build_climate_image", Mock())
    monkeypatch.setattr(gee_climate, "reverse_geocode_points_batch", lambda points: [{} for _ in points])
    client = Mock()
    client.is_available.return_value = True
    client.fetch_spatial_grid_stats.side_effect = lambda **kwargs: (
        gee_climate.GEEClimateClient.fetch_spatial_grid_stats(client, **kwargs)
    )
    monkeypatch.setattr(climate_router, "get_gee_client", lambda: client)

    if not samples:
        result = client.fetch_spatial_grid_stats(boundary_geojson={"features": [{}]}, variables=[VARIABLE])
        assert result["status"] == "error"
        cache.set.assert_not_called()
        return

    status, result, _ = _generate_climate_data_sync(REQUEST)
    assert status == 200
    assert [(point["lat"], point["value"]) for point in result["points"]] == [(0, 0), (3, 10)]
    assert set(result["stats"]) == SUMMARY_KEYS
    assert result["stats"] == {"mean": 7, "min": 0, "max": 10, "std": 5, "p10": 1, "p90": 9}
    assert cache.get.call_args.args[0].startswith("gee_spatial_v3_")


def polygon_at(west):
    ring = [[west, 0], [west + 12, 0], [west + 12, 12], [west, 12], [west, 0]]
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}}],
    }


def test_open_meteo_grid_cache_distinguishes_same_named_regions(monkeypatch, tmp_path):
    east, west = polygon_at(40), polygon_at(10)
    monkeypatch.setattr(boundary_tool, "get_boundary", lambda **kwargs: (
        east if kwargs["osm_id"] == "2" else west, None,
    ))
    monkeypatch.setattr(climate_router, "get_gee_client", lambda: Mock(is_available=lambda: False))
    monkeypatch.setattr(climate_tool, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(climate_tool, "reverse_geocode_points_batch", lambda points: [{} for _ in points])

    archive = Mock()
    archive.fetch_spatial_grid.side_effect = lambda points, **kwargs: [
        {"lat": lat, "lon": lon, "values": {VARIABLE: lon}} for lat, lon in points
    ]
    monkeypatch.setattr(openmeteo_client, "get_openmeteo_client", lambda: archive)
    west_request = ClimateRequest(
        region_name="Springfield", osm_id="1", country_code="USA",
        start_date="2023-01-01", end_date="2023-01-31",
    )
    east_request = west_request.model_copy(update={"osm_id": "2", "country_code": "CAN"})

    status_west, result_west, _ = _generate_climate_data_sync(west_request)
    status_east, result_east, _ = _generate_climate_data_sync(east_request)
    status_cached, result_cached, _ = _generate_climate_data_sync(east_request)

    assert status_west == status_east == status_cached == 200
    assert all(10 <= point["lon"] <= 22 for point in result_west["points"])
    assert all(40 <= point["lon"] <= 52 for point in result_east["points"])
    assert result_cached == result_east
    assert archive.fetch_spatial_grid.call_count == 2


@pytest.mark.parametrize("first_batch", ["failed", "incomplete"])
def test_open_meteo_json_grid_preserves_coordinates_after_partial_failure(monkeypatch, tmp_path, first_batch):
    points = [(float(i), float(i)) for i in range(1, 11)]
    monkeypatch.setattr(climate_tool, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(climate_tool, "_generate_grid_points", lambda *args, **kwargs: points)
    monkeypatch.setattr(climate_tool, "reverse_geocode_points_batch", lambda coords: [{} for _ in coords])
    monkeypatch.setattr(openmeteo_client, "get_openmeteo_client", lambda: Mock(fetch_spatial_grid=lambda **kwargs: []))

    def fetch_json(url, params, timeout):
        longitudes = [float(lon) for lon in params["longitude"].split(",")]
        records = [{"daily": {VARIABLE: [lon]}} for lon in longitudes]
        if longitudes[0] == 1:
            if first_batch == "failed":
                return Mock(status_code=400, text="Unavailable")
            records = records[1:]
        return Mock(status_code=200, json=lambda: records)

    monkeypatch.setattr(climate_tool.requests, "get", fetch_json)
    result = climate_tool.sample_climate_grid(
        polygon_at(0), [VARIABLE], "2020-01-01", "2023-01-01", isolate_variables=True,
    )

    assert [(point["lat"], point["lon"], point["values"][VARIABLE]) for point in result["point_results"]] == [
        (lat, lon, lon) for lat, lon in points[5:]
    ]


def test_open_meteo_flatbuffers_grid_skips_incomplete_batch(monkeypatch):
    response = Mock()
    response.Daily.return_value.Variables.return_value.ValuesAsNumpy.return_value = np.array([14.0])
    client = SimpleNamespace(
        client=Mock(), archive_url="https://archive.example.test",
    )
    client.client.weather_api.side_effect = [[response], [response, response]]
    monkeypatch.setattr(openmeteo_client.time, "sleep", lambda _: None)

    result = openmeteo_client.OpenMeteoFlatBuffersClient.fetch_spatial_grid(
        client, [(1, 1), (2, 2), (3, 3), (4, 4)], [VARIABLE],
        "2023-01-01", "2023-01-02", chunk_size=2,
    )

    assert [(point["lat"], point["values"][VARIABLE]) for point in result] == [(3, 14), (4, 14)]


@pytest.mark.parametrize(
    ("start", "end", "end_exclusive", "variable", "monthly"),
    [
        ("2024-02-29", "2024-02-29", "2024-03-01", VARIABLE, False),
        ("2023-12-30", "2023-12-31", "2024-01-01", VARIABLE, False),
        ("2023-01-16", "2023-07-19", "2023-07-20", "precipitation_sum", False),
        ("2023-01-01", "2023-06-30", "2023-07-01", "precipitation_sum", True),
        ("2023-01-01", "2023-12-31", "2024-01-01", VARIABLE, False),
    ],
)
def test_earth_engine_composites_cover_exact_dates(monkeypatch, start, end, end_exclusive, variable, monthly):
    engine = Mock()
    monkeypatch.setattr(gee_climate, "ee", engine)

    gee_climate.build_climate_image(None, variable, start, end)

    dataset = gee_climate.ERA5_MONTHLY_COLLECTION if monthly else gee_climate.ERA5_DAILY_COLLECTION
    engine.ImageCollection.assert_called_once_with(dataset)
    engine.ImageCollection.return_value.filterDate.assert_called_once_with(start, end_exclusive)


def test_earth_engine_tiles_use_new_composite_cache(monkeypatch):
    request = gee.GEETileRequest(region_name="Springfield", start_date="2023-01-01", end_date="2023-01-01")
    monkeypatch.setattr(gee, "get_gee_client", lambda: Mock(is_available=lambda: True))
    monkeypatch.setattr(gee, "get_boundary", lambda **kwargs: (polygon_at(0), None))
    image = Mock()
    monkeypatch.setattr(gee, "build_boundary_climate_image", image)
    tile_url = Mock(return_value="new-tile")
    monkeypatch.setattr(gee, "get_tile_url", tile_url)
    cache = Mock()
    cache.get.side_effect = lambda key: {"tile_url": "old-tile"} if key.startswith("gee_tiles_v7:") else None
    monkeypatch.setattr(gee, "_cache", cache)

    result = gee._fetch_gee_tiles_sync(request)
    assert result["tile_url"] == "new-tile"
    image.assert_called_once_with(polygon_at(0), request.variable, request.start_date, request.end_date, "mean")
    visualization = tile_url.call_args.args[1]
    assert result["color_stops"][0] == {"value": visualization["min"], "color": "#" + visualization["palette"][0]}
    assert result["color_stops"][-1] == {"value": visualization["max"], "color": "#" + visualization["palette"][-1]}
    assert [stop["color"] for stop in result["color_stops"]] == ["#" + color for color in visualization["palette"]]
    assert cache.set.call_args.args[0].startswith("gee_tiles_v8:")


def test_earth_engine_tile_denial_returns_grid_fallback_and_cools_down(monkeypatch):
    request = gee.GEETileRequest(region_name="United States", start_date="2025-12-14", end_date="2026-12-12")
    monkeypatch.setattr(gee, "get_gee_client", lambda: Mock(is_available=lambda: True))
    monkeypatch.setattr(gee, "get_boundary", lambda **kwargs: (polygon_at(0), None))
    monkeypatch.setattr(gee, "build_boundary_climate_image", Mock())
    provider = Mock(side_effect=RuntimeError("Permission 'earthengine.maps.create' denied"))
    monkeypatch.setattr(gee, "get_tile_url", provider)
    cache, memo = Mock(), {}
    cache.get.side_effect = memo.get
    cache.set.side_effect = lambda key, values, expire: memo.update({key: values})
    monkeypatch.setattr(gee, "_cache", cache)

    first = gee._fetch_gee_tiles_sync(request)
    second = gee._fetch_gee_tiles_sync(request.model_copy(update={"region_name": "Pakistan"}))

    assert first["status"] == second["status"] == "error"
    assert first["tile_url"] == second["tile_url"] == ""
    assert second["region_name"] == "Pakistan"
    provider.assert_called_once()
    assert cache.set.call_args.kwargs["expire"] == 300


def test_saved_earth_engine_surface_reuses_composite_and_preserves_valid_zero(monkeypatch):
    composite = Mock()
    build = Mock(return_value=composite)
    monkeypatch.setattr(gee_climate, "build_boundary_climate_image", build)
    monkeypatch.setattr(gee_climate, "get_gee_client", lambda: Mock(is_available=lambda: True))
    cache, memo = Mock(), {}
    cache.get.side_effect = memo.get
    cache.set.side_effect = lambda key, values, expire: memo.update({key: values})
    monkeypatch.setattr(gee_climate, "_cache", cache)
    pixels = np.zeros((320, 640), dtype=[("value", "f4"), ("valid", "u1")])
    pixels["valid"][0, :2] = 1
    pixels["value"][0, 1] = -8
    compute = Mock(return_value=pixels)
    monkeypatch.setattr(gee_climate.ee.data, "computePixels", compute)
    bounds = (66, 24, 68, 25)
    args = (polygon_at(66), bounds, "temperature_2m_min", "2025-12-14", "2026-12-12", "min")

    surface = gee_climate.fetch_map_surface(*args)
    cached_surface = gee_climate.fetch_map_surface(*args)

    build.assert_called_once_with(args[0], *args[2:])
    compute.assert_called_once()
    pixel_request = compute.call_args.args[0]
    assert pixel_request["bandIds"] == ["value", "valid"]
    assert pixel_request["grid"] == {
        "dimensions": {"width": 640, "height": 320}, "crsCode": "EPSG:4326",
        "affineTransform": {"scaleX": 0.003125, "scaleY": -0.003125, "translateX": 66, "translateY": 25,
                            "shearX": 0, "shearY": 0},
    }
    assert surface.bounds == bounds and cached_surface.values is surface.values
    assert surface.values.compressed().tolist() == [0, -8]
    assert surface.values.mask[0, 2]
