import os

os.environ["OGR_ORGANIZE_POLYGONS"] = "SKIP"

import geopandas as gpd
import pandas as pd

from shapely.geometry import MultiPolygon, box

import zipfile
import tempfile
import fiona
from pathlib import Path

import geopandas as gpd
from shapely.ops import unary_union

from data_processing.natural_earth_data import get_natural_earth_shapefile, load_world


def create_water_availability_polygon(BASE_DIR, use_minimal_example=False):

    BASE_DIR = Path(BASE_DIR)

    aqueduct_zip = BASE_DIR / "water.zip"
    coastline_shp = Path(get_natural_earth_shapefile(str(BASE_DIR), '10m', 'physical', 'coastline'))

    risk_column = "bws_score"
    threshold = 3.0
    coast_distance_km = 50
    metric_crs = "EPSG:3857"
    minimal_bounds = (-25, 35, 45, 71)
    # Include nearby source geometries so that the 50 km coastal buffer remains
    # correct at the edge of the minimal-example area.
    minimal_read_bounds = (-26, 34, 46, 72)

    def unzip_file(zip_path, extract_to):
        if not zip_path.exists():
            raise FileNotFoundError(f"File not found:\n{zip_path}")

        extract_to.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_to)

    def repair_geometries(gdf):
        gdf = gdf.copy()
        gdf["geometry"] = gdf.geometry.make_valid()
        gdf = gdf[gdf.geometry.notnull()].copy()
        gdf = gdf[~gdf.geometry.is_empty].copy()
        return gdf

    if not coastline_shp.exists():
        raise FileNotFoundError(
            'Missing Natural Earth coastline shapefile:\n'
            + str(coastline_shp)
            + '\nRun _run_workflow.py with RUN_SETUP_PROJECT_FOLDER = True to download the versioned Zenodo dataset.'
        )

    read_options = {
        "layer": "annual",
        "GEOMETRY_NAME": "geometry",
        "promote_to_multi": True,
    }
    if use_minimal_example:
        read_options["bbox"] = minimal_read_bounds
    # A previous extraction can be incomplete or belong to an older water.zip.
    # Read a fresh extraction whenever the tracked geography stage is rebuilt.
    with tempfile.TemporaryDirectory(prefix='hermes-water-') as temporary:
        aqueduct_extract_dir = Path(temporary)
        unzip_file(aqueduct_zip, aqueduct_extract_dir)
        gdb_paths = list(aqueduct_extract_dir.rglob('*.gdb'))
        if not gdb_paths:
            raise FileNotFoundError('No .gdb file found in water.zip.')
        gdf = gpd.read_file(gdb_paths[0], **read_options)

    gdf = gdf[[risk_column, "geometry"]].copy()
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[gdf[risk_column].notna()].copy()
    gdf = repair_geometries(gdf)

    if use_minimal_example:
        coastline = gpd.read_file(coastline_shp, bbox=minimal_read_bounds)
    else:
        coastline = gpd.read_file(coastline_shp)

    if coastline.crs is None:
        coastline = coastline.set_crs("EPSG:4326")

    coastline = repair_geometries(coastline)

    gdf_metric = gdf.to_crs(metric_crs)
    gdf_metric = repair_geometries(gdf_metric)

    coastline_metric = coastline.to_crs(metric_crs)
    coastline_metric = repair_geometries(coastline_metric)

    coastline_union = unary_union(coastline_metric.geometry)

    coastal_buffer = coastline_union.buffer(
        coast_distance_km * 1000
    )

    high_water_stress = gdf_metric[risk_column] >= threshold

    near_coast = gdf_metric.geometry.intersects(
        coastal_buffer
    )

    water_available = (
        ~high_water_stress | near_coast
    )

    gdf_available = gdf_metric.loc[
        water_available,
        [risk_column, "geometry"]
    ].copy()

    gdf_available["near_coast_50km"] = near_coast.loc[
        water_available
    ].values

    gdf_available["ptx_status"] = "available"
    gdf_available["threshold"] = threshold
    gdf_available["coast_distance_km"] = coast_distance_km

    gdf_available = repair_geometries(gdf_available)

    gdf_available = gdf_available.to_crs("EPSG:4326")

    if use_minimal_example:
        minimal_frame = box(*minimal_bounds)
        gdf_available = gdf_available[
            gdf_available.geometry.intersects(minimal_frame)
        ].copy()
        gdf_available["geometry"] = gdf_available.geometry.intersection(minimal_frame)
        gdf_available = repair_geometries(gdf_available)

    # Older GeoPandas/Fiona versions cannot infer a file schema from pandas'
    # nullable StringDtype (used by newer pandas versions). Store such columns
    # as regular Python strings/objects before writing the GeoPackage.
    for column in gdf_available.columns:
        if (column != gdf_available.geometry.name
                and isinstance(gdf_available[column].dtype, pd.StringDtype)):
            gdf_available[column] = gdf_available[column].astype(object)

    return gdf_available


def get_landmass_polygons_and_coastlines(path_raw_data, use_minimal_example=False):

    """
    Create large polygons based on connected country polygons

    @param bool use_minimal_example: boolean if only Europe should be considered

    @return: geopandas.GeoDataFrame multipolygons for landmass and linestrings of coastlines
    """

    world_high_res = load_world(path_raw_data)

    # Extract the polygons for the specified country
    polygons = []
    for _, country in world_high_res.iterrows():

        if use_minimal_example:
            if country['CONTINENT'] != 'Europe':
                continue

        country_polygon = country.geometry

        if isinstance(country_polygon, MultiPolygon):
            for p in country_polygon.geoms:
                polygons.append(p)
        else:
            polygons.append(country_polygon)

    # Combine polygons that touch each other into MultiPolygons
    merged_polygons = []
    coastlines = []
    while len(polygons) > 0:
        merged_polygon = polygons.pop(0)

        broken = True
        while broken:
            broken = False
            for polygon in polygons:

                if merged_polygon.touches(polygon):
                    merged_polygon = merged_polygon.union(polygon)
                    polygons.remove(polygon)
                    broken = True
                    break

        merged_polygons.append(merged_polygon)
        coastlines.append(merged_polygon.boundary)

    polygons = gpd.GeoDataFrame(geometry=merged_polygons)
    coastlines = gpd.GeoDataFrame(geometry=coastlines)

    water_availability = create_water_availability_polygon(
        path_raw_data,
        use_minimal_example=use_minimal_example,
    )

    return polygons, coastlines, water_availability
