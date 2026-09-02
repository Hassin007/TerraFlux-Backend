# TerraFlux — Boundary Explorer

Explore precise administrative boundary polygons.

## Boundary Resolution Strategies

The backend attempts a sequence of strategies to resolve the boundary for a requested region.

| Strategy | Source | Description |
| :--- | :--- | :--- |
| **Strategy A** | **Direct OSM ID lookup** | Looks up the precise OpenStreetMap relation or way ID from Nominatim `/lookup`. Bypasses name ambiguity. |
| **Strategy B** | **Nominatim Search** | Searches by name query with `polygon_geojson=1` using scoring heuristics. |
| **Strategy C** | **GeoBoundaries API** | Queries the GeoBoundaries open dataset as a fallback. |
| **Strategy D** | **GADM API** | Queries global administrative databases (GADM) as a secondary fallback. |
| **Strategy E** | **Natural Earth GeoJSON** | Fallback for national (ADM0) and state/province (ADM1) borders. |
| **Strategy F** | **Overpass API Engine** | Queries OSM databases via Overpass endpoints. |
| **Strategy G** | **Local Dataset (ADM0–2)** | Last resort. Reads a single preprocessed feature file from `data/adm{N}/`, located via a small name index — never loads the full 360–550MB source file. |
| **Hierarchy Climb** | **Parent retry** | If even Strategy G fails, retries the full A–G chain against the parent region (e.g. Lahore → Punjab → Pakistan) and returns it with a warning instead of a hard error. |
