"""
boundary_tool.py  v4
====================
Fetches precise GeoJSON boundary polygons at any admin level.

Key design decisions:
  - Pass OSM ID directly from search → bypass name ambiguity entirely
  - Nominatim polygon_geojson=1 as primary source (fast, no Overpass needed)
  - Widened admin_level scoring ranges to catch all city types
  - Natural Earth as reliable fallback for ADM0/ADM1
  - No bounding box estimates ever
"""

import requests, json, time as _time, re, unicodedata, os
from pathlib import Path
from functools import lru_cache
try:
    from config import settings
except ModuleNotFoundError:
    from backend.config import settings

NOMINATIM = "https://nominatim.openstreetmap.org"
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
GEOBOUNDS  = "https://www.geoboundaries.org/api/current/gbOpen"
GADM_BASE  = "https://geodata.ucdavis.edu/gadm/gadm4.1/json"
NE_ADM1    = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_1_states_provinces.geojson"
NE_ADM0    = "https://raw.githubusercontent.com/datasets/geo-countries/master/data/countries.geojson"

HEADERS = {
    "User-Agent":     "ClimateMapAgent/1.0 (academic research)",
    "Accept":         "application/json",
    "Accept-Language":"en",
}
CACHE_DIR = Path(settings.CACHE_DIR)
CACHE_TTL = settings.BOUNDARY_CACHE_TTL   # 30 days


# ── Public API ─────────────────────────────────────────────────────────────────

# ── Local Dataset Helpers (Strategy G) ─────────────────────────────────────────

@lru_cache(maxsize=3)
def _load_index(admin_level: int) -> dict:
    """
    Loads only the small name->filename index for a given admin level.
    """
    base_dir = settings.LOCAL_DATASET_DIRS.get(admin_level)
    if not base_dir:
        return {}
    index_path = os.path.join(base_dir, "_index.json")
    if not os.path.exists(index_path):
        print(f"[boundary] Local dataset index not found: {index_path}")
        return {}
    try:
        with open(index_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"[boundary] Error loading index {index_path}: {e}")
        return {}

def _strategy_g_local_dataset(region_name: str, admin_level: int, country_code_3: str = None) -> dict | None:
    """
    Strategy G: Local ADM0/ADM1/ADM2 dataset lookup. LAST RESORT — only
    reached after Strategies A-F have all failed.
    """
    if admin_level not in settings.LOCAL_DATASET_DIRS:
        return None
    index = _load_index(admin_level)
    if not index:
        return None

    base_dir = settings.LOCAL_DATASET_DIRS[admin_level]
    name_lower = region_name.lower()

    # Try disambiguated key first if country code given
    filename = None
    if country_code_3:
        filename = index.get(f"{name_lower}|{country_code_3.upper()}")

    # Fall back to plain name key
    if not filename:
        filename = index.get(name_lower)

    # Fall back to partial match over index keys
    if not filename:
        matches = [v for k, v in index.items() if name_lower in k]
        filename = matches[0] if matches else None

    if not filename:
        print(f"[boundary] No local dataset match for '{region_name}' at ADM{admin_level}")
        return None

    filepath = os.path.join(base_dir, filename)
    if not os.path.exists(filepath):
        return None

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            feature = json.load(f)
        print(f"[boundary] Local dataset match found for '{region_name}' at ADM{admin_level}")
        return {"type": "FeatureCollection", "features": [feature]}
    except Exception as e:
        print(f"[boundary] Strategy G error reading {filepath}: {e}")
        return None

def _try_all_strategies(region_name: str, country_code: str, admin_level: int, osm_id: str = None, osm_type: str = None) -> tuple[dict | None, str | None]:
    """
    Runs boundary resolution with local datasets prioritized first for instant <5ms lookups,
    followed by direct OSM ID and online fallbacks with fast timeouts.
    """
    cc2      = _alpha3_to_alpha2(country_code)
    variants = _name_variants(region_name)

    # ── Strategy 1 (Instant Offline): Local dataset lookup ──
    if settings.USE_LOCAL_DATASET_AS_FALLBACK and admin_level in (0, 1, 2):
        geojson = _strategy_g_local_dataset(region_name, admin_level, country_code)
        if geojson and geojson.get("features"):
            print(f"[boundary] Got boundary from local dataset (ADM{admin_level}) for '{region_name}'")
            return geojson, "local_index"

    # ── Strategy 2 (Direct Online): Direct OSM ID lookup (when provided) ──
    if osm_id:
        geojson = _nominatim_lookup_by_id(osm_id, region_name)
        if geojson and geojson.get("features"):
            print(f"[boundary] Got polygon via direct OSM ID lookup ({osm_id})")
            return geojson, "osm_id"
        # If the direct node/way has no polygon, find its parent relation
        rel_id = _find_relation_for_id(osm_id, osm_type, region_name, cc2)
        if rel_id and rel_id != osm_id:
            geojson = _nominatim_lookup_by_id(f"R{rel_id}", region_name)
            if geojson and geojson.get("features"):
                print(f"[boundary] Got polygon via parent relation R{rel_id}")
                return geojson, "osm_id"

    # ── Strategy 3: Nominatim search with polygon_geojson=1 ──
    for name in variants:
        geojson = _nominatim_polygon_search(name, cc2, admin_level)
        if geojson and geojson.get("features"):
            print(f"[boundary] Got polygon from Nominatim search for '{name}'")
            return geojson, "nominatim"

    # ── Strategy 4: Natural Earth (ADM0–ADM1, fast fallback) ──
    if admin_level <= 1:
        for name in variants:
            geojson = _fetch_natural_earth(country_code, admin_level, name)
            if geojson and geojson.get("features"):
                print(f"[boundary] Got boundary from Natural Earth")
                return geojson, "natural_earth"

    # ── Strategy 5: GeoBoundaries (ADM0–ADM2) ──
    if admin_level <= 2:
        for name in variants:
            geojson = _fetch_geoboundaries(country_code, admin_level, name)
            if geojson and geojson.get("features"):
                print(f"[boundary] Got boundary from GeoBoundaries")
                return geojson, "geoboundaries"

    # ── Strategy 6: GADM (ADM0–ADM2) ──
    if admin_level <= 2:
        for name in variants:
            geojson = _fetch_gadm(country_code, admin_level, name)
            if geojson and geojson.get("features"):
                print(f"[boundary] Got boundary from GADM")
                return geojson, "gadm"

    # ── Strategy 7: Overpass direct relation fetch ──
    for name in variants:
        geojson = _fetch_via_overpass(name, cc2, admin_level)
        if geojson and geojson.get("features"):
            print(f"[boundary] Got boundary from Overpass")
            return geojson, "overpass"

    return None, None


# ── Public API ─────────────────────────────────────────────────────────────────

def get_boundary(
    region_name:  str,
    country_code: str,
    admin_level:  int  = 1,
    osm_id:       str  = None,   # e.g. "R357981" or "W123456"
    osm_type:     str  = None,   # "relation", "way", "node"
    parent_chain: list = None,
    return_strategy: bool = False,
) -> tuple:
    """
    Returns (geojson_dict, notice_str) by default, or (geojson_dict, notice_str, strategy_str) if return_strategy=True.
    
    Tries the full strategy chain A-G. If everything fails, climbs the parent hierarchy.
    """
    admin_level  = max(0, min(admin_level, 6))
    region_name  = (region_name or "").strip()

    # Build cache key
    cache_key = f"v4_{_safe(country_code)}_{admin_level}_{_safe(osm_id or region_name)}"
    cached    = _load_cache(cache_key)
    if cached:
        print(f"[boundary] Cache hit: {cache_key}")
        # Retrieve fallback warning if it was a fallback
        notice = cached.get("_fallback_notice")
        strategy = cached.get("_strategy_used") or ("parent_climb" if notice else "local_index")
        if return_strategy:
            return cached, notice, strategy
        return cached, notice

    print(f"[boundary] Fetching '{region_name}' | cc={country_code} | "
          f"level={admin_level} | osm_id={osm_id}")

    # Try requested level first
    geojson, strategy = _try_all_strategies(region_name, country_code, admin_level, osm_id, osm_type)
    if geojson and geojson.get("features"):
        print(f"[boundary] Resolved '{region_name}' at ADM{admin_level}")
        geojson["_strategy_used"] = strategy
        _save_cache(cache_key, geojson)
        if return_strategy:
            return geojson, None, strategy
        return geojson, None

    # ── Admin-level relaxation: try nearby levels before climbing hierarchy ──
    # Cities (ADM3+) often exist as districts (ADM2) in boundary datasets.
    # Try the same name at adjacent lower levels using only the instant local
    # dataset — no network calls, so this adds <5ms worst case.
    if admin_level > 2 and settings.USE_LOCAL_DATASET_AS_FALLBACK:
        for try_level in (2, 1):
            relaxed = _strategy_g_local_dataset(region_name, try_level, country_code)
            if relaxed and relaxed.get("features"):
                print(f"[boundary] Level relaxation: resolved '{region_name}' "
                      f"at ADM{try_level} (requested ADM{admin_level})")
                relaxed["_strategy_used"] = "local_index"
                _save_cache(cache_key, relaxed)
                if return_strategy:
                    return relaxed, None, "local_index"
                return relaxed, None

    # Hierarchy Climb fallback
    if parent_chain and settings.USE_LOCAL_DATASET_AS_FALLBACK:
        climb_limit = min(len(parent_chain), settings.MAX_HIERARCHY_CLIMB)
        for i in range(climb_limit):
            parent_name = parent_chain[i]
            parent_level = max(0, admin_level - 1 - i)
            
            # Check if cache has the parent result directly
            parent_cache_key = f"v4_{_safe(country_code)}_{parent_level}_{_safe(parent_name)}"
            parent_cached = _load_cache(parent_cache_key)
            if parent_cached:
                print(f"[boundary] Parent cache hit: {parent_cache_key}")
                fallback_geojson = json.loads(json.dumps(parent_cached))
                notice = f"No precise boundary found for '{region_name}'. Showing '{parent_name}' (ADM{parent_level}) instead."
                fallback_geojson["_fallback_notice"] = notice
                fallback_geojson["_strategy_used"] = "parent_climb"
                _save_cache(cache_key, fallback_geojson)
                if return_strategy:
                    return fallback_geojson, notice, "parent_climb"
                return fallback_geojson, notice

            # Try resolving the parent
            print(f"[boundary] Climb {i+1}/{climb_limit}: trying '{parent_name}' at level {parent_level}")
            parent_geojson, parent_strat = _try_all_strategies(parent_name, country_code, parent_level, None, None)
            if parent_geojson and parent_geojson.get("features"):
                notice = f"No precise boundary found for '{region_name}'. Showing '{parent_name}' (ADM{parent_level}) instead."
                parent_geojson["_strategy_used"] = parent_strat
                _save_cache(parent_cache_key, parent_geojson)
                
                fallback_geojson = json.loads(json.dumps(parent_geojson))
                fallback_geojson["_fallback_notice"] = notice
                fallback_geojson["_strategy_used"] = "parent_climb"
                _save_cache(cache_key, fallback_geojson)
                if return_strategy:
                    return fallback_geojson, notice, "parent_climb"
                return fallback_geojson, notice

    # Return failure notice if nothing resolved
    fail_notice = (
        f"No precise boundary polygon found for '{region_name}'. "
        f"This place may not have a boundary mapped in OpenStreetMap yet. "
        f"Try a different boundary level or search more specifically."
    )
    if return_strategy:
        return {}, fail_notice, None
    return {}, fail_notice


def get_centroid(geojson: dict) -> tuple:
    coords = []
    for f in geojson.get("features", []):
        _extract_coords(f.get("geometry", {}), coords)
    if not coords:
        return (30.0, 70.0)

    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    if (max(lons) - min(lons)) > 180.0:
        pos_coords = [c for c in coords if c[0] >= 0]
        neg_coords = [c for c in coords if c[0] < 0]
        chosen = pos_coords if len(pos_coords) >= len(neg_coords) else neg_coords
        if chosen:
            return (
                sum(c[1] for c in chosen) / len(chosen),
                sum(c[0] for c in chosen) / len(chosen),
            )

    return (
        sum(c[1] for c in coords) / len(coords),
        sum(c[0] for c in coords) / len(coords),
    )



# ── Strategy A: Direct OSM ID lookup ──────────────────────────────────────────

def _nominatim_lookup_by_id(osm_ref: str, name: str) -> dict:
    """
    Use Nominatim /lookup endpoint to get a polygon for a specific OSM object.
    osm_ref format: "R{relation_id}", "W{way_id}", "N{node_id}"
    """
    # Ensure correct format
    if osm_ref and osm_ref[0].isdigit():
        osm_ref = f"R{osm_ref}"

    try:
        resp = requests.get(
            f"{NOMINATIM}/lookup",
            params={
                "osm_ids":        osm_ref,
                "format":         "json",
                "polygon_geojson": 1,
                "addressdetails":  1,
                "extratags":       1,
            },
            headers=HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        results = resp.json()

        for r in results:
            geom = r.get("geojson", {})
            if geom.get("type") in ("Polygon", "MultiPolygon"):
                props = {
                    "shapeName":    r.get("name", name),
                    "display_name": r.get("display_name", ""),
                    "osm_id":       r.get("osm_id", ""),
                    "osm_type":     r.get("osm_type", ""),
                    "admin_level":  (r.get("extratags") or {}).get("admin_level", ""),
                }
                return {"type": "FeatureCollection",
                        "features": [{"type": "Feature", "properties": props,
                                      "geometry": geom}]}
    except Exception as e:
        print(f"[boundary] Lookup error for {osm_ref}: {e}")
    return {}


def _find_relation_for_id(osm_id: str, osm_type: str, name: str, cc2: str) -> str:
    """
    When we have a node/way OSM ID but need the boundary relation,
    search Nominatim for the relation that represents this place's boundary.
    """
    if osm_type == "relation":
        return osm_id  # already a relation
    try:
        resp = requests.get(
            f"{NOMINATIM}/search",
            params={"q": name, "format": "json", "limit": 10,
                    "countrycodes": cc2.lower() if cc2 else "",
                    "polygon_geojson": 0},
            headers=HEADERS, timeout=12,
        )
        resp.raise_for_status()
        for r in resp.json():
            if r.get("osm_type") == "relation":
                return r["osm_id"]
    except Exception as e:
        print(f"[boundary] Relation search error: {e}")
    return None


# ── Strategy B: Nominatim polygon search ──────────────────────────────────────

def _nominatim_polygon_search(name: str, cc2: str, admin_level: int) -> dict:
    """
    Search Nominatim with polygon_geojson=1 and pick the best polygon result.
    
    OSM admin_level mapping (varies by country but these ranges cover most cases):
      ADM0 (country):        OSM AL 2–3
      ADM1 (province/state): OSM AL 4–6
      ADM2 (district):       OSM AL 5–8
      ADM3 (city/town):      OSM AL 5–10   ← widened to catch Lahore(6), Mumbai(5)
      ADM4 (suburb):         OSM AL 8–12
      ADM5 (neighbourhood):  OSM AL 9–15
    """
    level_ranges = {
        0: set(range(1, 5)),
        1: set(range(3, 8)),
        2: set(range(4, 9)),
        3: set(range(4, 11)),   # widened — cities vary wildly (5–10)
        4: set(range(7, 13)),
        5: set(range(8, 16)),
    }
    expected = level_ranges.get(admin_level, set(range(1, 16)))

    params = {
        "q":               name,
        "format":          "json",
        "limit":           10,
        "polygon_geojson": 1,
        "addressdetails":  1,
        "extratags":       1,
    }
    if cc2:
        params["countrycodes"] = cc2.lower()

    results = []
    try:
        resp = requests.get(f"{NOMINATIM}/search", params=params,
                            headers=HEADERS, timeout=15)
        resp.raise_for_status()
        results = resp.json()
    except Exception as e:
        print(f"[boundary] Nominatim search error for '{name}': {e}")
        # Retry without country bias
        if cc2:
            try:
                params.pop("countrycodes")
                resp = requests.get(f"{NOMINATIM}/search", params=params,
                                    headers=HEADERS, timeout=15)
                resp.raise_for_status()
                results = resp.json()
            except Exception:
                return {}
        else:
            return {}

    best, best_score = None, -1

    for r in results:
        geom = r.get("geojson", {})
        if geom.get("type") not in ("Polygon", "MultiPolygon"):
            continue  # skip points and lines — we need actual polygons

        score    = float(r.get("importance", 0)) * 100
        extra    = r.get("extratags") or {}
        osm_al   = extra.get("admin_level", "")
        osm_type = r.get("osm_type", "")

        # Relation = proper boundary object
        if osm_type == "relation":
            score += 50

        # Admin level match
        if osm_al:
            try:
                al = int(osm_al)
                if al in expected:
                    score += 40
                elif abs(al - (admin_level * 2 + 2)) <= 2:
                    score += 15   # close match
            except ValueError:
                pass

        # Name match quality
        rname = r.get("name", "").strip().lower()
        qname = name.strip().lower()
        if rname == qname:
            score += 30
        elif qname in rname or rname in qname:
            score += 12

        if score > best_score:
            best_score = score
            best       = r

    if not best:
        return {}

    geom  = best.get("geojson", {})
    props = {
        "shapeName":    best.get("name", name),
        "display_name": best.get("display_name", ""),
        "osm_id":       str(best.get("osm_id", "")),
        "osm_type":     best.get("osm_type", ""),
        "admin_level":  (best.get("extratags") or {}).get("admin_level", ""),
    }
    return {"type": "FeatureCollection",
            "features": [{"type": "Feature", "properties": props,
                          "geometry": geom}]}


# ── Strategy C: GeoBoundaries ──────────────────────────────────────────────────

def _fetch_geoboundaries(country_code: str, admin_level: int, region_name) -> dict:
    url = f"{GEOBOUNDS}/{country_code.upper()}/ADM{admin_level}/"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        gjurl = resp.json().get("gjDownloadURL")
        if not gjurl:
            return {}
        gj = requests.get(gjurl, headers=HEADERS, timeout=30)
        gj.raise_for_status()
        geojson = gj.json()
        if region_name and admin_level > 0:
            return _filter_strict(geojson, region_name)
        return geojson
    except Exception as e:
        print(f"[boundary] GeoBoundaries error: {e}")
        return {}


# ── Strategy D: GADM ───────────────────────────────────────────────────────────

def _fetch_gadm(country_code: str, admin_level: int, region_name) -> dict:
    url = f"{GADM_BASE}/gadm41_{country_code.upper()}_{admin_level}.json"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        geojson = resp.json()
        if region_name and admin_level > 0:
            f = _filter_strict(geojson, region_name)
            return f if f.get("features") else {}
        return geojson
    except Exception as e:
        print(f"[boundary] GADM error: {e}")
        return {}


# ── Strategy E: Natural Earth ──────────────────────────────────────────────────

def _fetch_natural_earth(country_code: str, admin_level: int, region_name) -> dict:
    url = NE_ADM1 if admin_level >= 1 else NE_ADM0
    try:
        resp = requests.get(url, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        features = resp.json().get("features", [])
        cc2      = _alpha3_to_alpha2(country_code).upper()
        cc3      = country_code.upper()

        if admin_level == 0:
            matched = [f for f in features
                       if f.get("properties",{}).get("ISO_A2","").upper() == cc2
                       or f.get("properties",{}).get("ISO_A3","").upper() == cc3]
        else:
            in_cc   = [f for f in features
                       if f.get("properties",{}).get("iso_a2","").upper() == cc2
                       or f.get("properties",{}).get("adm0_a3","").upper() == cc3]
            matched = [f for f in in_cc if _ne_match(f, region_name)] if region_name else in_cc

        if not matched:
            return {}
        return {"type": "FeatureCollection", "features": matched}
    except Exception as e:
        print(f"[boundary] Natural Earth error: {e}")
        return {}

def _ne_match(feature: dict, query: str) -> bool:
    q     = query.strip().lower()
    props = feature.get("properties", {})
    for k in ["name","name_en","gn_name","gns_name","alt_name"]:
        v = str(props.get(k,"")).strip().lower()
        if v and (v == q or q in v or v in q):
            return True
    return False


# ── Strategy F: Overpass ───────────────────────────────────────────────────────

def _fetch_via_overpass(name: str, cc2: str, admin_level: int) -> dict:
    """Last resort: search for relation ID then fetch via Overpass."""
    # Map our admin_level to OSM admin_level range for the query
    osm_al_range = {
        0:[2,3], 1:[4,5,6], 2:[5,6,7,8],
        3:[5,6,7,8,9,10], 4:[8,9,10,11], 5:[10,11,12]
    }.get(admin_level, list(range(2,13)))

    # Find relation ID via Nominatim (without polygon to be fast)
    rel_id = None
    try:
        params = {"q": name, "format": "json", "limit": 10,
                  "polygon_geojson": 0, "extratags": 1}
        if cc2:
            params["countrycodes"] = cc2.lower()
        resp = requests.get(f"{NOMINATIM}/search", params=params,
                            headers=HEADERS, timeout=12)
        resp.raise_for_status()
        for r in resp.json():
            if r.get("osm_type") == "relation":
                extra = r.get("extratags") or {}
                al_str = extra.get("admin_level","")
                try:
                    if int(al_str) in osm_al_range:
                        rel_id = r["osm_id"]
                        break
                except (ValueError, TypeError):
                    pass
        if not rel_id:
            # Take first relation regardless of admin_level
            for r in resp.json():
                if r.get("osm_type") == "relation":
                    rel_id = r["osm_id"]
                    break
    except Exception as e:
        print(f"[boundary] Overpass Nominatim step error: {e}")
        return {}

    if not rel_id:
        return {}

    query = f"[out:json][timeout:60];\nrel({rel_id});\nout body;\n>;\nout skel qt;\n"
    for ep in OVERPASS_ENDPOINTS:
        try:
            resp = requests.post(ep, data={"data": query},
                headers={"Content-Type": "application/x-www-form-urlencoded",
                         "Accept": "application/json",
                         "User-Agent": "ClimateMapAgent/1.0"},
                timeout=65)
            resp.raise_for_status()
            elements = resp.json().get("elements", [])
            if elements:
                return _build_geojson_from_overpass(elements, name)
        except Exception as e:
            print(f"[boundary] Overpass {ep[:40]} error: {e}")
    return {}


def _build_geojson_from_overpass(elements: list, name: str) -> dict:
    nodes = {el["id"]: (el["lon"], el["lat"])
             for el in elements if el["type"] == "node"}
    ways  = {el["id"]: [nodes[n] for n in el.get("nodes",[]) if n in nodes]
             for el in elements if el["type"] == "way"}
    rel   = next((el for el in elements if el["type"] == "relation"), None)
    if not rel:
        return {}
    tags  = rel.get("tags", {})
    props = {"shapeName": tags.get("name", name),
             "osm_id": rel["id"], "admin_level": tags.get("admin_level","")}
    outer = [ways[m["ref"]] for m in rel.get("members",[])
             if m.get("type")=="way" and m.get("role","outer")!="inner" and m["ref"] in ways]
    inner = [ways[m["ref"]] for m in rel.get("members",[])
             if m.get("type")=="way" and m.get("role")=="inner" and m["ref"] in ways]
    outer_rings = _stitch_rings(outer)
    inner_rings = _stitch_rings(inner)
    if not outer_rings:
        return {}
    geom = ({"type":"Polygon","coordinates": outer_rings + inner_rings}
            if len(outer_rings)==1
            else {"type":"MultiPolygon","coordinates":[[r] for r in outer_rings]})
    return {"type":"FeatureCollection",
            "features":[{"type":"Feature","properties":props,"geometry":geom}]}


def _stitch_rings(ways: list) -> list:
    if not ways: return []
    remaining = [list(w) for w in ways]
    rings = []
    while remaining:
        ring    = list(remaining.pop(0))
        changed = True
        while changed:
            changed = False
            for i, seg in enumerate(remaining):
                if   _near(ring[-1], seg[0]):     ring.extend(seg[1:]);               remaining.pop(i); changed=True; break
                elif _near(ring[-1], seg[-1]):     ring.extend(reversed(seg[:-1]));    remaining.pop(i); changed=True; break
                elif _near(ring[0],  seg[-1]):     ring = seg + ring[1:];              remaining.pop(i); changed=True; break
                elif _near(ring[0],  seg[0]):      ring = list(reversed(seg))+ring[1:];remaining.pop(i); changed=True; break
        if ring and ring[0] != ring[-1]: ring.append(ring[0])
        if len(ring) >= 4: rings.append(ring)
    return rings

def _near(a, b, t=1e-6):
    return abs(a[0]-b[0]) < t and abs(a[1]-b[1]) < t


# ── Name filtering ─────────────────────────────────────────────────────────────

NAME_KEYS = ["shapeName","NAME_1","NAME_2","name","NAME",
             "ADM1_EN","ADM2_EN","VARNAME_1","VARNAME_2"]

def _filter_strict(geojson: dict, region_name: str) -> dict:
    variants = _name_variants(region_name)
    features  = geojson.get("features", [])
    for mode in ("exact", "starts", "contains"):
        for q in variants:
            matched = [f for f in features if _name_match(f, q.lower(), mode)]
            if matched:
                return {**geojson, "features": matched}
    return {**geojson, "features": []}

def _name_match(feature: dict, q: str, mode: str) -> bool:
    props = feature.get("properties", {})
    for key in NAME_KEYS:
        v = str(props.get(key,"")).strip().lower()
        if not v: continue
        if mode=="exact"    and v==q:             return True
        if mode=="starts"   and v.startswith(q):  return True
        if mode=="contains" and len(q)>3 and q in v: return True
    return False


# ── Name variants (handles Urdu, Arabic, diacritics) ─────────────────────────

URDU_EN = {
    "سندھ":"Sindh","پنجاب":"Punjab","بلوچستان":"Balochistan",
    "خیبر پختونخوا":"Khyber Pakhtunkhwa","کراچی":"Karachi",
    "لاہور":"Lahore","اسلام آباد":"Islamabad","پاکستان":"Pakistan",
    "کوئٹہ":"Quetta","پشاور":"Peshawar","فیصل آباد":"Faisalabad",
    "راولپنڈی":"Rawalpindi","ملتان":"Multan","حیدرآباد":"Hyderabad",
    "اسلام اباد":"Islamabad",
}

def _name_variants(name: str) -> list:
    if not name:
        return []
    variants = [name.strip()]
    # Urdu/Arabic map
    if name.strip() in URDU_EN:
        variants.insert(1, URDU_EN[name.strip()])
    # ASCII normalisation
    try:
        n = unicodedata.normalize("NFKD", name)
        n = "".join(c for c in n if not unicodedata.combining(c)).strip()
        if n and n.lower() != name.lower():
            variants.append(n)
    except Exception:
        pass
    # Deduplicate
    seen, out = set(), []
    for v in variants:
        k = v.lower()
        if k not in seen and v:
            seen.add(k); out.append(v)
    return out


# ── Coordinate helpers ─────────────────────────────────────────────────────────

def _extract_coords(geometry: dict, result: list):
    if not geometry: return
    t = geometry.get("type","")
    c = geometry.get("coordinates",[])
    if   t=="Point":                        result.append(c)
    elif t in ("LineString","MultiPoint"):  result.extend(c)
    elif t in ("Polygon","MultiLineString"):[result.extend(r) for r in c]
    elif t=="MultiPolygon":                 [result.extend(r) for p in c for r in p]
    elif t=="GeometryCollection":           [_extract_coords(g,result) for g in geometry.get("geometries",[])]


# ── Country code helpers ───────────────────────────────────────────────────────

_A3_A2 = {
    "AFG":"AF","ALB":"AL","DZA":"DZ","ARG":"AR","AUS":"AU","AUT":"AT",
    "AZE":"AZ","BGD":"BD","BEL":"BE","BRA":"BR","BGR":"BG","KHM":"KH",
    "CAN":"CA","CHN":"CN","COL":"CO","HRV":"HR","CZE":"CZ","DNK":"DK",
    "EGY":"EG","ETH":"ET","FIN":"FI","FRA":"FR","DEU":"DE","GHA":"GH",
    "GRC":"GR","HUN":"HU","IND":"IN","IDN":"ID","IRN":"IR","IRQ":"IQ",
    "IRL":"IE","ISR":"IL","ITA":"IT","JPN":"JP","JOR":"JO","KAZ":"KZ",
    "KEN":"KE","PRK":"KP","KOR":"KR","KWT":"KW","LBN":"LB","LBY":"LY",
    "MYS":"MY","MEX":"MX","MAR":"MA","MMR":"MM","NPL":"NP","NLD":"NL",
    "NZL":"NZ","NGA":"NG","NOR":"NO","PAK":"PK","PER":"PE","PHL":"PH",
    "POL":"PL","PRT":"PT","QAT":"QA","ROU":"RO","RUS":"RU","SAU":"SA",
    "SEN":"SN","ZAF":"ZA","ESP":"ES","LKA":"LK","SDN":"SD","SWE":"SE",
    "CHE":"CH","SYR":"SY","TWN":"TW","TZA":"TZ","THA":"TH","TUN":"TN",
    "TUR":"TR","UGA":"UG","UKR":"UA","ARE":"AE","GBR":"GB","USA":"US",
    "UZB":"UZ","VNM":"VN","YEM":"YE","ZMB":"ZM","ZWE":"ZW",
}
def _alpha3_to_alpha2(cc3): return _A3_A2.get(cc3.upper(),"")


# ── Cache ──────────────────────────────────────────────────────────────────────

def _safe(s):
    return re.sub(r"[^\w]","_",str(s or ""))[:60]

def _cache_path(key):
    return CACHE_DIR / f"{_safe(key)}.geojson"

def _load_cache(key):
    p = _cache_path(key)
    if not p.exists(): return {}
    if _time.time()-p.stat().st_mtime > CACHE_TTL: return {}
    try:
        with open(p,"r",encoding="utf-8") as f: return json.load(f)
    except Exception: return {}

def _save_cache(key, data):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(_cache_path(key),"w",encoding="utf-8") as f:
        json.dump(data,f)