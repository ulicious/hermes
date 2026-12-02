"""Read pipeline workbooks and routes from GEM release archives."""

import io
import json
import os
import shutil
import zipfile

import pandas as pd
from shapely.geometry import shape


def _single_member(archive, suffix, pipeline_name):
    matches = [name for name in archive.namelist()
               if name.lower().endswith(suffix)
               and not name.startswith('__MACOSX/')
               and pipeline_name in os.path.basename(name).lower()
               and 'pipeline' in os.path.basename(name).lower()]
    if len(matches) != 1:
        raise ValueError('Expected exactly one ' + pipeline_name + ' pipeline ' + suffix
                         + ' file in ' + str(archive.filename)
                         + '; found ' + str(len(matches)))
    return matches[0]


def read_pipeline_data(name, raw_path, processed_data_path):
    """Extract the source workbook and attach routes by ProjectID for processing.

    The route geometries remain in memory: some WKT values exceed Excel's
    32,767-character cell limit and cannot be saved in the extracted workbook.
    """
    if name not in {'gas', 'oil'}:
        raise ValueError('Unknown pipeline type: ' + str(name))
    raw_path = os.fspath(raw_path)
    if not raw_path.lower().endswith('.zip'):
        raise ValueError('Pipeline source must be a ZIP archive: ' + raw_path)

    os.makedirs(processed_data_path, exist_ok=True)
    workbook_path = os.path.join(processed_data_path, 'network_pipelines_' + name + '_source.xlsx')
    temporary_path = workbook_path + '.part'
    try:
        with zipfile.ZipFile(raw_path) as outer:
            workbook_member = _single_member(outer, '.xlsx', name)
            geodata_member = _single_member(outer, '.zip', name)
            with outer.open(workbook_member) as source, open(temporary_path, 'wb') as target:
                shutil.copyfileobj(source, target)
            os.replace(temporary_path, workbook_path)

            data = pd.read_excel(workbook_path, sheet_name='Data')
            with zipfile.ZipFile(io.BytesIO(outer.read(geodata_member))) as geodata:
                geojson_member = _single_member(geodata, '.geojson', name)
                with geodata.open(geojson_member) as source:
                    features = json.load(source)['features']
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

    if 'ProjectID' not in data.columns or data['ProjectID'].isna().any() or not data['ProjectID'].is_unique:
        raise ValueError(name + ' pipeline workbook needs unique, nonempty ProjectID values')

    routes = {}
    for feature in features:
        project_id = feature['properties']['ProjectID']
        if project_id in routes:
            raise ValueError('Duplicate ProjectID in ' + name + ' pipeline GeoJSON: ' + str(project_id))
        geometry = feature['geometry']
        routes[project_id] = shape(geometry).wkt if geometry else None

    if set(routes) != set(data['ProjectID']):
        raise ValueError(name + ' pipeline workbook and GeoJSON have different ProjectID values')
    data['WKTFormat'] = data['ProjectID'].map(routes)
    return data


def filter_pipeline_fuel(data, name):
    """Use only crude oil routes from the combined oil/NGL tracker."""
    if name != 'oil':
        return data
    if 'Fuel' not in data.columns:
        raise ValueError('Oil pipeline data needs a Fuel column to exclude NGL routes')
    oil_rows = data['Fuel'].astype('string').str.strip().str.casefold().eq('oil').fillna(False)
    return data.loc[oil_rows].copy()
