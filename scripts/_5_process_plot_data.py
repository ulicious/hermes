import pandas as pd
import multiprocessing
import itertools

import os
import math
import time
import shapely
import numpy as np

import geopandas as gpd

from tqdm import tqdm
from shapely.geometry import Point

from data_processing.helpers_geometry import get_destination
from data_processing.result_serialization import parse_result_literal, prepare_result_for_csv
from plotting.helpers_plotting import load_infrastructure_data, get_complete_infrastructure, create_weighted_routing_data_script
from data_processing.configuration import (
    load_algorithm_configuration,
    load_plotting_configuration,
    validate_plotting_result_cases,
)

time_start = time.time()


def _get_num_cores(config_file):
    if config_file['use_low_memory']:
        return 1

    requested = config_file['number_cores']
    available = max(1, multiprocessing.cpu_count() - 1)
    return available if requested == 'max' else max(1, min(requested, available))


# script to process results
# load configuration file
config_file = load_algorithm_configuration()
config_file_plotting = load_plotting_configuration(config_file)
validate_plotting_result_cases(config_file, config_file_plotting)

path_production_costs = config_file['project_folder_path'] + 'start_destination_combinations.csv'
if os.path.exists(path_production_costs):
    production_costs = pd.read_csv(path_production_costs, index_col=0)
else:
    production_costs = pd.DataFrame()


def _get_start_solution_value(solution, location_number, column, default=np.nan):
    solution_key = 'start_' + column
    if solution_key in solution.index and pd.notna(solution.at[solution_key]):
        return solution.at[solution_key]

    if not production_costs.empty and column in production_costs.columns:
        if location_number in production_costs.index:
            return production_costs.at[location_number, column]

        location_number_text = str(location_number)
        production_costs_text_index = production_costs.copy()
        production_costs_text_index.index = production_costs_text_index.index.map(str)
        if location_number_text in production_costs_text_index.index:
            return production_costs_text_index.at[location_number_text, column]

    return default

# # convert polygon strings to shapely objects
if config_file['use_voronoi_cells'] and not production_costs.empty and 'geometry' in production_costs.columns:
    production_costs['geometry'] \
        = production_costs['geometry'].apply(shapely.wkt.loads)

path_processed_data = config_file['project_folder_path'] + 'processed_data/'

infrastructure_data = load_infrastructure_data(path_processed_data)
destination = get_destination(config_file)
complete_infrastructure = get_complete_infrastructure(infrastructure_data, destination)

path_processed_results = config_file['project_folder_path'] + 'results/processed_results/'

if 'processed_results' not in os.listdir(config_file['project_folder_path'] + 'results/'):
    os.makedirs(path_processed_results)

min_costs = {'total_costs': np.inf, 'transportation_costs': np.inf, 'conversion_costs': np.inf}
max_costs = {'total_costs': 0, 'transportation_costs': 0, 'conversion_costs': 0}

results_to_process = config_file_plotting['process_results']
geometry_results_to_process = config_file_plotting['process_results']

water_availability = gpd.read_file(
            path_processed_data + "water_availability.gpkg",
            layer="ptx_water_available"
        )

for folder in results_to_process:

    destination_object = None

    path = config_file['project_folder_path'] + 'results/unprocessed_results/' + folder + '/'

    data = {}

    filenames = tqdm(os.listdir(path))

    commodities = config_file['available_commodity']
    transport_means = config_file['available_transport_means']

    routes = []
    starting_locations = []

    for f in filenames:

        if 'final' not in f:
            continue

        solution = pd.read_csv(path + f, index_col=0)
        solution = solution[solution.columns[0]]
        number = int(f.split('_')[0])

        if destination_object is None:
            destination_object = solution.loc['destination']

        status = solution.loc['status']
        starting_locations.append((solution.at['starting_longitude'], solution.at['starting_latitude']))

        start_point = Point([solution.at['starting_longitude'], solution.at['starting_latitude']])
        if folder in config_file_plotting['scenarios_with_water_availability_consideration']:
            site = gpd.GeoDataFrame(
                geometry=[start_point],
                crs="EPSG:4326"
            )

            match = gpd.sjoin(
                site,
                water_availability,
                predicate="within",
                how="left"
            )

            is_available = match.index_right.notna().iloc[0]

            if not is_available:
                data[number] = {'costs': math.inf,
                                'start_commodity': None,
                                'second_commodity': None,
                                'latitude': solution.at['starting_latitude'],
                                'longitude': solution.at['starting_longitude'],
                                'sec_distance_mean_combination': None,
                                'transportation_costs': math.inf,
                                'conversion_costs': math.inf,
                                'efficiency': 0,
                                'quantity': _get_start_solution_value(solution, number, 'Hydrogen_Gas_Quantity'),
                                'input_quantity_MWh': _get_start_solution_value(solution, number, 'Hydrogen_Gas_Quantity'),
                                'production_costs': _get_start_solution_value(solution, number, 'Hydrogen_Gas'),
                                'country_start': _get_start_solution_value(solution, number, 'country_start'),
                                'continent_start': _get_start_solution_value(solution, number, 'continent_start'),
                                'geometry': _get_start_solution_value(solution, number, 'geometry')}

                routes.append([])

                continue

        if status == 'no benchmark':
            data[number] = {'costs': math.inf,
                            'start_commodity': None,
                            'second_commodity': None,
                            'latitude': solution.at['starting_latitude'],
                            'longitude': solution.at['starting_longitude'],
                            'sec_distance_mean_combination': None,
                            'transportation_costs': math.inf,
                            'conversion_costs': math.inf,
                            'efficiency': 0,
                            'quantity': _get_start_solution_value(solution, number, 'Hydrogen_Gas_Quantity'),
                            'input_quantity_MWh': _get_start_solution_value(solution, number, 'Hydrogen_Gas_Quantity'),
                            'production_costs': _get_start_solution_value(solution, number, 'Hydrogen_Gas'),
                            'country_start': _get_start_solution_value(solution, number, 'country_start'),
                            'continent_start': _get_start_solution_value(solution, number, 'continent_start'),
                            'geometry': _get_start_solution_value(solution, number, 'geometry')}

            routes.append([])
        else:
            # read strings as lists
            solution.loc['all_previous_transportation_costs']\
                = parse_result_literal(solution.loc['all_previous_transportation_costs'])
            solution.loc['all_previous_conversion_costs']\
                = parse_result_literal(solution.loc['all_previous_conversion_costs'])
            solution.loc['all_previous_distances'] \
                = parse_result_literal(solution.loc['all_previous_distances'])
            solution.loc['all_previous_commodities'] \
                = parse_result_literal(solution.loc['all_previous_commodities'])
            solution.loc['all_previous_total_costs'] \
                = parse_result_literal(solution.loc['all_previous_total_costs'])
            solution.loc['all_previous_transport_means'] \
                = parse_result_literal(solution.loc['all_previous_transport_means'])

            data[number] = {'costs': None,
                            'start_commodity': None,
                            'second_commodity': None,
                            'latitude': None,
                            'longitude': None,
                            'sec_distance_mean_combination': None}

            data[number]['latitude'] = float(solution.at['starting_latitude'])
            data[number]['longitude'] = float(solution.at['starting_longitude'])
            data[number]['start_commodity'] = solution.at['all_previous_commodities'][0]
            data[number]['costs'] = float(solution.at['current_total_costs'])
            # data[number]['efficiency'] = float(solution.at['total_efficiency'])

            if float(solution.at['current_total_costs']) < float(min_costs['total_costs']):
                min_costs['total_costs'] = float(solution.at['current_total_costs'])

            if float(solution.at['current_total_costs']) > float(max_costs['total_costs']):
                max_costs['total_costs'] = float(solution.at['current_total_costs'])

            if float(sum(solution.at['all_previous_transportation_costs'])) < float(min_costs['transportation_costs']):
                min_costs['transportation_costs'] = sum(solution.at['all_previous_transportation_costs'])

            if float(sum(solution.at['all_previous_transportation_costs'])) > float(max_costs['transportation_costs']):
                max_costs['transportation_costs'] = sum(solution.at['all_previous_transportation_costs'])

            if float(sum(solution.at['all_previous_conversion_costs'])) < float(min_costs['conversion_costs']):
                min_costs['conversion_costs'] = sum(solution.at['all_previous_conversion_costs'])

            if float(sum(solution.at['all_previous_conversion_costs'])) > float(max_costs['conversion_costs']):
                max_costs['conversion_costs'] = sum(solution.at['all_previous_conversion_costs'])

            starting_commodity_f = solution.at['all_previous_commodities'][0]

            # production_costs_f = solution.at['all_previous_total_costs'][0]
            conversion_costs_f = sum(solution.at['all_previous_conversion_costs'])
            transportation_costs_f = sum(solution.at['all_previous_transportation_costs'])
            # commodities_list = solution.at['all_previous_commodities']
            transportation_means_list = solution.at['all_previous_transport_means']

            production_costs_f = _get_start_solution_value(solution, number, 'Hydrogen_Gas')

            if (float(production_costs_f) + float(conversion_costs_f) + float(transportation_costs_f)) != float(solution.at['current_total_costs']):
                # conversion costs at start are not considered
                conversion_costs_f = float(solution.at['current_total_costs']) - float(production_costs_f) - float(transportation_costs_f)

            data[number]['transportation_costs'] = transportation_costs_f
            data[number]['conversion_costs'] = conversion_costs_f
            data[number]['production_costs'] = production_costs_f

            route = parse_result_literal(solution.loc['taken_routes'])

            efficiency = 1
            commodities_list = []
            cost_route = [('production', float(production_costs_f))]
            distance = 0
            commodity = None
            pos = 0
            for r_segment in route:
                if len(r_segment) == 2:
                    efficiency *= r_segment[1]
                    commodity = r_segment[0]

                    if commodity != 'Hydrogen_Gas':
                        commodities_list.append(('Hydrogen_Gas', 0))
                        cost_route.append(('conversion', solution.loc['all_previous_total_costs'][pos] - float(production_costs_f)))

                    pos += 1

                if len(r_segment) == 3:  # conversion
                    efficiency *= r_segment[-1]

                    if r_segment[0] != r_segment[1]:
                        commodities_list.append((commodity, distance))
                        distance = 0
                        commodity = r_segment[1]

                        cost_route.append(('conversion', solution.loc['all_previous_total_costs'][pos] - solution.loc['all_previous_total_costs'][pos-1]))

                    pos += 1

                if len(r_segment) == 5:
                    efficiency *= r_segment[-1]
                    distance += r_segment[2]

                    cost_route.append(('transport', solution.loc['all_previous_total_costs'][pos] -
                                       solution.loc['all_previous_total_costs'][pos - 1]))
                    pos += 1

                    if r_segment == route[-1]:
                        commodities_list.append((commodity, distance))

            routes.append(route)

            data[number]['quantity'] = _get_start_solution_value(solution, number, 'Hydrogen_Gas_Quantity')
            data[number]['input_quantity_MWh'] = data[number]['quantity']
            data[number]['efficiency'] = float(solution.at['total_efficiency']) * 100
            data[number]['commodities'] = commodities_list
            data[number]['cost_route'] = cost_route
            data[number]['country_start'] = _get_start_solution_value(solution, number, 'country_start')
            data[number]['continent_start'] = _get_start_solution_value(solution, number, 'continent_start')
            data[number]['geometry'] = _get_start_solution_value(solution, number, 'geometry')

            try:
                data[number]['solving_time'] = solution.at['solving_time']  # todo: remove except since not necessary anymore in new results
            except:
                data[number]['solving_time'] = 0

    data = pd.DataFrame.from_dict(data,
                                  columns=['costs', 'start_commodity', 'second_commodity', 'latitude',
                                           'longitude', 'efficiency', 'transportation_costs', 'conversion_costs',
                                           'production_costs', 'quantity', 'input_quantity_MWh',
                                           'commodities', 'cost_route', 'solving_time',
                                           'country_start', 'continent_start', 'geometry'],
                                  orient='index')

    data['routes'] = routes

    data.sort_index(inplace=True)

    prepare_result_for_csv(data).to_csv(path_processed_results + folder + '_processed_results.csv')
    destination_object = pd.Series(destination_object)
    destination_object.to_csv(path_processed_results + folder + '_destination.csv')

    # data =data.iloc[0:100]

    if folder in config_file_plotting['categorical_routes']:
        i = 0
        for i in range(50, 251, 50):
            category = str(i) + ' to ' + str(i + 50) + ' € MWh$^{-1}$'
            affected_index = data[(data['costs'] > i) & (data['costs'] <= i + 50)].index
            data.loc[affected_index, 'commodity'] = category

        affected_index = data[data['costs'] > i + 50].index
        data.loc[affected_index, 'commodity'] = '> ' + str(i + 50) + ' € MWh$^{-1}$'

        create_weighted_routing_data_script(data, complete_infrastructure, infrastructure_data, path_processed_results,
                                            folder, _get_num_cores(config_file), column_to_sort='commodity')


if time.time() - time_start < 60:
    print('total processing time [s]: ' + str(time.time() - time_start))
elif time.time() - time_start < 3600:
    print('total processing time [m]: ' + str((time.time() - time_start) / 60))
else:
    print('total processing time [h]: ' + str((time.time() - time_start) / 60 / 60))
