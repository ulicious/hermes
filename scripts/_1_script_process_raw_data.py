import multiprocessing
import os
import logging
import shapely
import time
import shutil

import pandas as pd
import geopandas as gpd

from data_processing.get_landmass_polygons_and_coastlines import get_landmass_polygons_and_coastlines
from data_processing.group_linestrings import group_LineStrings
from data_processing.process_network_data_to_network_objects import \
    process_network_data_to_network_objects_with_additional_connection_points
from data_processing.process_ports import process_ports
from data_processing.calculate_inner_distances import get_distances_within_networks, get_distances_of_closest_infrastructure, calculate_searoute_distances
from data_processing.pipeline_border_routes import export_pipeline_border_routes
from data_processing.helpers_attach_costs import attach_conversion_costs_and_efficiency_to_infrastructure, calculate_conversion_costs_and_efficiencies_for_all_combinations
from data_processing.process_mip_data import prepare_global_mip_data, prepare_minimal_mip_case
from data_processing.helpers_geometry import get_destination, get_boundaries_from_config
from data_processing.helpers_continent_connections import (
    add_country_and_continent_to_pipeline_nodes,
    build_continent_connectivity,
    save_continent_connectivity,
)
from data_processing.natural_earth_data import load_states, load_world, validate_natural_earth_data
from data_processing.configuration import (
    get_raw_data_path,
    load_algorithm_configuration,
    load_technology_data,
)
from data_processing.country_names import validate_canonical_country_column
from data_processing.processing_plan import (
    create_processing_tracker, INFRASTRUCTURE_STAGES, pipeline_node_spacing, pipeline_route_distance,
    validate_pipeline_tables,
)

import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)

PIPELINE_GRAPH_COLUMNS = ['graph', 'node_start', 'node_end', 'distance', 'line']
PIPELINE_NODE_COLUMNS = ['longitude', 'latitude', 'graph', 'country', 'continent']
PORT_COLUMNS = ['latitude', 'longitude', 'name', 'country', 'continent',
                'longitude_on_coastline', 'latitude_on_coastline']


def ensure_columns(data, columns):
    """Return a copy with all required columns available, even if the data is empty."""
    if data is None:
        data = pd.DataFrame()
    data = data.copy()
    for column in columns:
        if column not in data.columns:
            data[column] = pd.Series(dtype='object')
    return data[columns + [column for column in data.columns if column not in columns]]


def read_csv_or_empty(path_file, columns):
    if os.path.exists(path_file):
        return ensure_columns(pd.read_csv(path_file, index_col=0), columns)
    return pd.DataFrame(columns=columns)


def write_csv_with_schema(data, path_file, columns):
    data = ensure_columns(data, columns)
    data.to_csv(path_file, encoding='utf-8', index=True)
    return data


def print_infrastructure_configuration(config_file):
    print('Selected infrastructure settings:')
    print('Configuration file: ' + str(config_file.get('_configuration_path')))
    print('Project folder: ' + str(config_file['project_folder_path']))
    print('Gas pipeline data: ' + str(config_file['network_pipelines_gas']))
    print('Oil pipeline data: ' + str(config_file['network_pipelines_oil']))
    print('Seaport data: ' + str(config_file['seaports']))
    print('Processing updates: determined automatically by the tracker')
    print('MIP data enabled: ' + str(config_file['create_mip_data']))
    print(
        'Heat at ports low/mid/high: '
        + str(config_file['low_temp_heat_available_at_ports'])
        + '/'
        + str(config_file['mid_temp_heat_available_at_ports'])
        + '/'
        + str(config_file['high_temp_heat_available_at_ports'])
    )
    print(
        'Heat at pipelines low/mid/high: '
        + str(config_file['low_temp_heat_available_at_pipelines'])
        + '/'
        + str(config_file['mid_temp_heat_available_at_pipelines'])
        + '/'
        + str(config_file['high_temp_heat_available_at_pipelines'])
    )
    print('Minimal example: ' + str(config_file['use_minimal_example']))
    print('Low storage mode: ' + str(config_file['use_low_storage']))
    print('Low memory mode: ' + str(config_file['use_low_memory']))
    print('Configured cores: ' + str(config_file['number_cores']))
    if config_file['use_minimal_example']:
        effective_bounds = get_boundaries_from_config(
            config_file, prefix='infrastructure_', use_minimal_example=True)
        print(
            'Minimal-example central bounds: lat '
            + str(effective_bounds[0])
            + ' to '
            + str(effective_bounds[1])
            + ', lon '
            + str(effective_bounds[2])
            + ' to '
            + str(effective_bounds[3])
        )
        print('Minimal-example pipeline clipping bounds: same as central bounds')
        print('Minimal-example ports and landmasses filter: continent Europe')
    else:
        print(
            'Infrastructure bounds: lat '
            + str(config_file['infrastructure_minimal_latitude'])
            + ' to '
            + str(config_file['infrastructure_maximal_latitude'])
            + ', lon '
            + str(config_file['infrastructure_minimal_longitude'])
            + ' to '
            + str(config_file['infrastructure_maximal_longitude'])
        )
    print('Pipeline connection point distance setting: '
          + str(config_file['minimal_distance_between_pipeline_connection_points']))
    print('Pipeline gap distance setting: ' + str(config_file['gap_distance']))
    print('Maximum existing pipeline route distance: ' + str(pipeline_route_distance(config_file)))


def main(config_file=None, extra_stages=()):
    config_file = config_file or load_algorithm_configuration()
    print_infrastructure_configuration(config_file)
    started = time.time()
    minimal = config_file['use_minimal_example']
    create_mip = config_file['create_mip_data']
    precompute_distances = not config_file['use_low_storage'] or create_mip
    available_cores = max(1, multiprocessing.cpu_count() - 1)
    requested_cores = config_file['number_cores']
    cores = available_cores if requested_cores == 'max' else max(1, min(requested_cores, available_cores))
    project = config_file['project_folder_path']
    raw = os.path.join(project, 'raw_data') + os.sep
    processed = os.path.join(project, 'processed_data') + os.sep
    bounds = list(get_boundaries_from_config(config_file, prefix='infrastructure_',
                                             use_minimal_example=minimal))

    with create_processing_tracker(config_file) as tracker:
        conversion_data, transport_data = load_technology_data(config_file)
        validate_natural_earth_data(raw)
        world = load_world(raw)
        destination = get_destination(config_file, world=world, states=load_states(raw))
        required_infrastructure = tracker.required_stage_names(extra_stages) & set(INFRASTRUCTURE_STAGES)
        with tracker.stage('geography') as stage:
            if not stage.reused:
                landmasses, coastlines, water = get_landmass_polygons_and_coastlines(
                    raw, use_minimal_example=minimal)
                landmasses.to_csv(processed + 'landmasses.csv')
                coastlines.to_csv(processed + 'coastlines.csv')
                water.to_file(processed + 'water_availability.gpkg', layer='ptx_water_available', driver='GPKG')
            else:
                landmasses = pd.read_csv(processed + 'landmasses.csv', index_col=0)
                landmasses = gpd.GeoDataFrame(geometry=landmasses['geometry'].apply(shapely.wkt.loads))
                coastlines = pd.read_csv(processed + 'coastlines.csv', index_col=0)
                coastlines = gpd.GeoDataFrame(geometry=coastlines['geometry'].apply(shapely.wkt.loads))

        for kind in ('gas', 'oil'):
            with tracker.stage(kind + '_network_data') as stage:
                if not stage.reused:
                    source = get_raw_data_path(config_file, 'network_pipelines_' + kind)
                    if not os.path.isfile(source):
                        raise FileNotFoundError('Configured pipeline input is missing: ' + source)
                    group_LineStrings(kind, cores, source, processed, config_file['gap_distance'],
                                      bounds, destination, use_minimal_example=minimal,
                                      max_pipeline_route_distance=pipeline_route_distance(config_file))

        networks = {}
        for kind in ('gas', 'oil'):
            with tracker.stage(kind + '_pipeline') as stage:
                if not stage.reused:
                    graphs, nodes = process_network_data_to_network_objects_with_additional_connection_points(
                        kind + '_pipeline', processed + kind + '_network_data/',
                        minimal_distance_between_node=pipeline_node_spacing(config_file), number_workers=cores)
                    graphs = write_csv_with_schema(graphs, processed + kind + '_pipeline_graphs.csv',
                                                   PIPELINE_GRAPH_COLUMNS)
                    nodes = add_country_and_continent_to_pipeline_nodes(nodes, path_raw_data=raw, world=world)
                    nodes = write_csv_with_schema(nodes, processed + kind + '_pipeline_node_locations.csv',
                                                  PIPELINE_NODE_COLUMNS)
                else:
                    graphs = read_csv_or_empty(processed + kind + '_pipeline_graphs.csv', PIPELINE_GRAPH_COLUMNS)
                    nodes = read_csv_or_empty(processed + kind + '_pipeline_node_locations.csv', PIPELINE_NODE_COLUMNS)
                validate_pipeline_tables(graphs, nodes)
            networks[kind] = (graphs, nodes)

        with tracker.stage('ports') as stage:
            if not stage.reused:
                ports = process_ports(get_raw_data_path(config_file, 'seaports'), coastlines, landmasses,
                                      bounds, destination, use_minimal_example=minimal, world=world)
                ports = write_csv_with_schema(ports, processed + 'ports.csv', PORT_COLUMNS)
            else:
                ports = read_csv_or_empty(processed + 'ports.csv', PORT_COLUMNS)
            validate_canonical_country_column(ports, 'country', world, 'processed_data/ports.csv')

        options = pd.concat([networks['gas'][1], networks['oil'][1], ports])
        if precompute_distances:
            os.makedirs(processed + 'inner_infrastructure_distances', exist_ok=True)
            for kind in ('gas', 'oil'):
                graphs, nodes = networks[kind]
                with tracker.stage(kind + '_distances') as stage:
                    if not stage.reused:
                        get_distances_within_networks(graphs, nodes, processed, cores,
                                                     use_low_memory=config_file['use_low_memory'],
                                                     create_mip_data=create_mip)
                        stage.expect_files(['inner_infrastructure_distances/' + str(node) + '.h5'
                                            for node in nodes.index])
                        if create_mip:
                            stage.expect_files(['mip_data/' + str(graph) + '.csv'
                                                for graph in graphs['graph'].unique()])
            with tracker.stage('shipping_distances') as stage:
                if not stage.reused:
                    calculate_searoute_distances(ports, cores, processed, create_mip_data=False)

        with tracker.stage('closest_infrastructure') as stage:
            if not stage.reused:
                get_distances_of_closest_infrastructure(config_file, options, processed, cores)
        with tracker.stage('continent_connections') as stage:
            if not stage.reused:
                connectivity = build_continent_connectivity(landmasses, networks['gas'][1], networks['oil'][1],
                                                            world=world)
                save_continent_connectivity(processed + 'continent_connections.json', connectivity)

        gas_graph, gas_nodes = networks['gas']
        oil_graph, oil_nodes = networks['oil']
        if 'pipeline_border_routes' in required_infrastructure:
            with tracker.stage('pipeline_border_routes') as stage:
                if not stage.reused:
                    export_pipeline_border_routes(gas_graph, gas_nodes, oil_graph, oil_nodes,
                                                  processed.rstrip(os.sep), int(config_file['number_k_best_routes']),
                                                  number_workers=cores, show_progress=True)

        with tracker.stage('infrastructure_conversion') as stage:
            if not stage.reused:
                costs = attach_conversion_costs_and_efficiency_to_infrastructure(options, config_file, conversion_data)
                costs = calculate_conversion_costs_and_efficiencies_for_all_combinations(config_file, costs, conversion_data)
                costs.to_csv(processed + 'conversion_costs_and_efficiency.csv', encoding='utf-8', index=True)
            else:
                costs = pd.read_csv(processed + 'conversion_costs_and_efficiency.csv', index_col=0)

        if create_mip:
            with tracker.stage('mip_graph') as stage:
                if not stage.reused:
                    os.makedirs(processed + 'mip_data', exist_ok=True)
                    shutil.copyfile(processed + 'inner_infrastructure_distances/port_distances.csv',
                                    processed + 'mip_data/port_distances.csv')
                    prepare_global_mip_data(options, ports, config_file, conversion_data, transport_data, costs, processed)
                    stage.expect_files(['mip_data/' + commodity + '_efficiencies.csv'
                                        for commodity in config_file['available_commodity']
                                        if 'Shipping' in transport_data[commodity]['potential_transportation']])
        if create_mip or 'mip_example' in required_infrastructure:
            with tracker.stage('mip_example') as stage:
                if not stage.reused:
                    prepare_minimal_mip_case(config_file, conversion_data, transport_data, processed)
        tracker.require_current(required_infrastructure)

    logging.info('Infrastructure processing completed in %.1f s. Tracker: %s', time.time() - started, tracker.path)


if __name__ == '__main__':
    main()
