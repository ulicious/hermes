import math
import shapely
import json
import os

import pandas as pd
import numpy as np
import geopandas as gpd
import networkx as nx

from algorithm.tracking import is_enabled
from shapely.wkt import loads
from shapely.geometry import MultiLineString, Point
from data_processing.helpers_attach_costs import attach_conversion_costs_and_efficiency_to_infrastructure
from data_processing.helpers_geometry import get_destination_information
from data_processing.natural_earth_data import load_world
from data_processing.configuration import load_technology_data
from data_processing.country_names import validate_canonical_country_column
from data_processing.processing_plan import ensure_usable_processed_data


def _read_csv_or_empty(path, columns=None, index_col=0, dtype=None):
    """Read optional infrastructure CSVs and keep downstream code on empty frames if absent."""
    if os.path.exists(path):
        return pd.read_csv(path, index_col=index_col, dtype=dtype)
    return pd.DataFrame(columns=columns or [])


def process_network_data(data, name, node_locations, graph_data):

    """
    Method creates dictionary with network data

    @param dict data: Existing dictionary
    @param str name: name of network
    @param pandas.DataFrame node_locations: geo data of network (locations of nodes)
    @param pandas.DataFrame graph_data: information on lines of network

    @return: dict dictionary with network data
    """

    data[name] = {}

    if node_locations.empty or graph_data.empty:
        return data
    if 'graph' not in node_locations.columns or 'line' not in graph_data.columns:
        return data

    graph_data = graph_data[graph_data['line'].notna()].copy()
    if graph_data.empty:
        return data

    graph_data = gpd.GeoDataFrame(graph_data)
    graph_data['line'] = graph_data['line'].apply(shapely.wkt.loads)

    print('Load ' + name + ' data')
    for g in node_locations['graph'].unique():
        graph = nx.Graph()
        edges_graph = graph_data[graph_data['graph'] == g].index
        lines = []
        for edge in edges_graph:
            node_start = graph_data.loc[edge, 'node_start']
            node_end = graph_data.loc[edge, 'node_end']
            distance = graph_data.loc[edge, 'distance']

            # graph.add_edge(node_start, node_end, distance)
            graph.add_edge(node_start, node_end, weight=distance)
            lines.append(graph_data.loc[edge, 'line'])

        nodes_graph_original = node_locations[node_locations['graph'] == g].index
        graph_object = MultiLineString(lines)

        data[name][g] = {'Graph': graph,
                         'GraphData': graph_data,
                         'GraphObject': graph_object,
                         'NodeLocations': node_locations.loc[nodes_graph_original]}

    return data


def prepare_data_and_configuration_dictionary(config_file):

    """
    Loads all data based on paths in configuration file and stores it in the data dictionary.
    Furthermore, takes some adjustments to the destination (e.g., add conversion costs)

    @param dict config_file: dictionary with configurations

    @return:
        - data dictionary
        - configuration dictionary
        - dataframe with location information
    """

    # Refresh incompatible inputs before reading locations, networks or distances.
    ensure_usable_processed_data(config_file)

    # paths
    path_project_folder = config_file['project_folder_path']
    path_raw_data = path_project_folder + 'raw_data/'
    path_processed_data = path_project_folder + 'processed_data/'

    # load input data
    location_data = pd.read_csv(path_project_folder + 'start_destination_combinations.csv', index_col=0)

    node_columns = ['latitude', 'longitude', 'graph', 'country', 'continent']
    graph_columns = ['graph', 'node_start', 'node_end', 'distance', 'line']
    port_columns = ['latitude', 'longitude', 'name', 'country', 'continent',
                    'longitude_on_coastline', 'latitude_on_coastline']
    pipeline_gas_node_locations = _read_csv_or_empty(
        path_processed_data + 'gas_pipeline_node_locations.csv', columns=node_columns,
        dtype={'latitude': np.float32, 'longitude': np.float32})
    pipeline_gas_graphs = _read_csv_or_empty(path_processed_data + 'gas_pipeline_graphs.csv', columns=graph_columns)
    pipeline_liquid_node_locations = _read_csv_or_empty(
        path_processed_data + 'oil_pipeline_node_locations.csv', columns=node_columns,
        dtype={'latitude': np.float32, 'longitude': np.float32})
    pipeline_liquid_graphs = _read_csv_or_empty(path_processed_data + 'oil_pipeline_graphs.csv', columns=graph_columns)
    ports = _read_csv_or_empty(path_processed_data + 'ports.csv', columns=port_columns)
    coastlines = pd.read_csv(path_processed_data + 'landmasses.csv', index_col=0)
    minimal_distances = pd.read_csv(path_processed_data + 'minimal_distances.csv', index_col=0)

    with open(path_processed_data + 'within_tolerance.json', 'r', encoding='utf-8') as f:
        in_tolerance_dict = json.load(f)

    with open(path_processed_data + 'continent_connections.json', 'r', encoding='utf-8') as f:
        continent_connections = json.load(f)

    conversion_costs_and_efficiencies = pd.read_csv(path_processed_data + 'conversion_costs_and_efficiency.csv', index_col=0)

    techno_economic_data_conversion, techno_economic_data_transport = load_technology_data(config_file)

    coastlines = gpd.GeoDataFrame(coastlines, geometry=coastlines['geometry'].apply(loads))
    coastlines = coastlines.sort_index()
    coastlines.set_geometry('geometry', inplace=True)

    world = load_world(path_raw_data)
    validate_canonical_country_column(
        location_data, 'country_start', world, 'start_destination_combinations.csv')
    validate_canonical_country_column(ports, 'country', world, 'processed_data/ports.csv')
    validate_canonical_country_column(
        pipeline_gas_node_locations, 'country', world,
        'processed_data/gas_pipeline_node_locations.csv')
    validate_canonical_country_column(
        pipeline_liquid_node_locations, 'country', world,
        'processed_data/oil_pipeline_node_locations.csv')

    final_commodities = config_file['target_commodity']
    strike_prices_commodity = {}
    # Benchmark code also compares conversion targets. Ensure that every final
    # commodity has an entry even if it is not repeated in available_commodity.
    # With commodity prices disabled, all of these entries deliberately equal 0.
    commodities_requiring_strike_price = list(dict.fromkeys(
        config_file['available_commodity'] + final_commodities))
    for c in commodities_requiring_strike_price:
        if c in final_commodities:
            if is_enabled(config_file['consider_commodity_prices']):
                strike_prices_commodity[c] = techno_economic_data_conversion['strike_prices'][c]
            else:
                strike_prices_commodity[c] = 0
        else:
            strike_prices_commodity[c] = 0

    # create shapely object of destination
    destination_information = get_destination_information(config_file, world=world)
    destination_location = destination_information['location']
    destination_countries = destination_information['countries']
    destination_continents = destination_information['continents']

    if config_file['destination_type'] == 'location':
        # attach conversion costs and efficiencies to destination
        destination = pd.DataFrame(config_file['destination_location'], index=['longitude', 'latitude'],
                                   columns=['Destination']).transpose()
        destination = attach_conversion_costs_and_efficiency_to_infrastructure(destination, config_file,
                                                                               techno_economic_data_conversion)

        conversion_costs_and_efficiencies = pd.concat([conversion_costs_and_efficiencies, destination])

        infrastructure_in_destination = None  # todo: we have to add some infrastructure here, otherweise there's not gonna be anything around
    else:
        infrastructure_in_destination = []
        for i in conversion_costs_and_efficiencies.index:
            if 'PG' in i:
                data_set_to_look_up = pipeline_gas_node_locations
            elif 'PL' in i:
                data_set_to_look_up = pipeline_liquid_node_locations
            elif 'H' in i:
                data_set_to_look_up = ports
            else:
                continue

            if i not in data_set_to_look_up.index:
                continue

            i_location = Point([data_set_to_look_up.loc[i, 'longitude'], data_set_to_look_up.loc[i, 'latitude']])
            if i_location.within(destination_location):
                infrastructure_in_destination.append(i)

        # one destination does not exist. However, destination efficiencies and costs are used later on in the code
        # when looking for the cheapest option --> take minimal values for costs and efficiencies
        # will not be applied to calculate actual costs
        costs_efficiencies_destinations = conversion_costs_and_efficiencies.loc[infrastructure_in_destination, :]
        if costs_efficiencies_destinations.empty:
            destination_point = destination_location.representative_point()
            destination = pd.DataFrame({'longitude': destination_point.x, 'latitude': destination_point.y},
                                       index=['Destination'])
            destination = attach_conversion_costs_and_efficiency_to_infrastructure(
                destination, config_file, techno_economic_data_conversion)
            min_costs_efficiencies_destinations = destination
            infrastructure_in_destination = ['Destination']
        else:
            min_costs_efficiencies_destinations = pd.DataFrame(
                costs_efficiencies_destinations.min(axis='index')).transpose()
            min_costs_efficiencies_destinations.index = ['Destination']

        conversion_costs_and_efficiencies = pd.concat([conversion_costs_and_efficiencies,
                                                       min_costs_efficiencies_destinations])

    transport_means = config_file['available_transport_means']

    # The data dictionary holds common information/data/parameter which apply for all following branches.
    data = {'Shipping': {'ports': ports},
            'minimal_distances': minimal_distances,
            'in_tolerance_locations': in_tolerance_dict,
            'continent_connections': continent_connections,
            'transport_means': transport_means,
            'commodities': {'final_commodities': final_commodities,
                            'commodity_objects': {},
                            'strike_prices': strike_prices_commodity},
            'destination': {'location': destination_location,
                            'countries': destination_countries,
                            'continent': destination_continents,
                            'infrastructure': infrastructure_in_destination},
            'coastlines': coastlines,
            'conversion_costs_and_efficiencies': conversion_costs_and_efficiencies,
            'world': world}

    data = process_network_data(data, 'Pipeline_Gas', pipeline_gas_node_locations, pipeline_gas_graphs)

    data = process_network_data(data, 'Pipeline_Liquid', pipeline_liquid_node_locations, pipeline_liquid_graphs)

    # get assumptions
    configuration = {'zero_distance_to_infrastructure_in_start_polygon': config_file.get(
                         'zero_distance_to_infrastructure_in_start_polygon', False),
                     'destination_type': config_file['destination_type'],
                     'tolerance_distance': config_file['tolerance_distance'],
                     'to_final_destination_tolerance': config_file['to_final_destination_tolerance'],
                     'no_road_multiplier': config_file['no_road_multiplier'],
                     'max_length_new_segment': config_file['max_length_new_segment'],
                     'max_length_road': config_file['max_length_road'],
                     'build_new_infrastructure': config_file['build_new_infrastructure'],
                     'H2_ready_infrastructure': config_file['H2_ready_infrastructure'],
                     'path_processed_data': path_processed_data,
                     'path_results': config_file['project_folder_path'] + 'results/',
                     'use_low_storage': config_file['use_low_storage'],
                     'use_low_memory': config_file['use_low_memory'],
                     'print_runtime_information': config_file['print_runtime_information'],
                     'print_benchmark_info': config_file['print_benchmark_info']}

    if isinstance(configuration['tolerance_distance'], str):
        configuration['tolerance_distance'] = math.inf

    if isinstance(configuration['to_final_destination_tolerance'], str):
        configuration['to_final_destination_tolerance'] = math.inf

    if isinstance(configuration['no_road_multiplier'], str):
        configuration['no_road_multiplier'] = math.inf

    if isinstance(configuration['max_length_new_segment'], str):
        configuration['max_length_new_segment'] = math.inf

    if isinstance(configuration['max_length_road'], str):
        configuration['max_length_road'] = math.inf

    # if no new pipeline infrastructure can be built, then we set distance to 0
    if not is_enabled(configuration['build_new_infrastructure']):
        configuration['max_length_new_segment'] = 0

    return data, configuration, location_data
