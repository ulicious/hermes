import itertools
import math
import os
import json
import csv

import pandas as pd
import searoute as sr
import networkx as nx

from joblib import Parallel, delayed
from tqdm import tqdm

from algorithm.methods_geographic import calc_distance_single_to_single, calc_distance_list_to_single, calc_distance_list_to_list

import warnings
warnings.filterwarnings('ignore')


def calculate_searoute_distances(ports, num_cores, path_processed_data, create_mip_data=False):

    """
    Calculates sea route distances between pairs of ports and saves the distances in a CSV file.

    @param panda.DataFrame ports: A pandas DataFrame containing information about ports.
    @param int num_cores: Number of CPU cores to use for parallel processing.
    @param str path_processed_data: Path to the directory where the processed data will be saved.

    """

    def calculate_searoute(combination):

        """
        Calculates the sea route distance between two ports.

        @param tuple combination: A tuple containing the combination of two ports.

        @return: A tuple containing the combination and the calculated distance.
        """

        # todo: this could be done more efficiently by exporting the network and use dijkstra only once

        start_local = combination[0]
        end_local = combination[1]

        start_location = [ports.loc[start_local, 'longitude'], ports.loc[start_local, 'latitude']]
        end_location = [ports.loc[end_local, 'longitude'], ports.loc[end_local, 'latitude']]

        # apply searoute
        route = sr.searoute(start_location, end_location, append_orig_dest=True)
        distance_local = (round(float(format(route.properties['length'])), 2)) * 1000  # m
        # duration_local = (round(float(format(route.properties['length'])), 2)) / shipping_speed

        # searoute is not always exact as locations are mapped to nodes. Therefore, it might be possible that distances
        # between ports is 0 --> use as-the-crow-flies distance to calculate distance if distance is 0
        if distance_local == 0:
            distance_local = calc_distance_single_to_single(ports.loc[start_local, 'latitude'],
                                                            ports.loc[start_local, 'longitude'],
                                                            ports.loc[end_local, 'latitude'],
                                                            ports.loc[end_local, 'longitude'])

            # duration_local = distance_local / 1000 / shipping_speed

        return combination, distance_local# , duration_local

    # get all combinations of ports
    combinations = list(itertools.combinations(ports.index, 2))
    if not combinations:
        ports_distances = pd.DataFrame(0, index=ports.index, columns=ports.index.tolist())
        os.makedirs(path_processed_data + 'inner_infrastructure_distances/', exist_ok=True)
        ports_distances.to_csv(path_processed_data + 'inner_infrastructure_distances/' + 'port_distances.csv')
        if create_mip_data:
            os.makedirs(path_processed_data + 'mip_data/', exist_ok=True)
            ports_distances.to_csv(path_processed_data + 'mip_data/' + 'port_distances.csv')
        return ports_distances

    # apply multiprocessing to calculate distances
    inputs = tqdm(combinations)
    results = Parallel(n_jobs=num_cores)(delayed(calculate_searoute)(inp) for inp in inputs)

    # process results
    ports_distances = pd.DataFrame(0, index=ports.index, columns=ports.index.tolist())
    # ports_durations = pd.DataFrame(0, index=ports.index, columns=ports.index.tolist())
    for r in results:
        start = r[0][0]
        end = r[0][1]
        distance = r[1]
        # duration = r[2]

        ports_distances.loc[start, end] = distance
        ports_distances.loc[end, start] = distance

        # ports_durations.loc[start, end] = duration
        # ports_durations.loc[end, start] = duration

    ports_distances.to_csv(path_processed_data + 'inner_infrastructure_distances/' + 'port_distances.csv')
    # ports_durations.to_csv(path_processed_data + 'inner_infrastructure_distances/' + 'ports_durations.csv')

    if create_mip_data:
        ports_distances.to_csv(path_processed_data + 'mip_data/' + 'port_distances.csv')
        # ports_durations.to_csv(path_processed_data + 'mip_data/' + 'ports_durations.csv')


def get_distances_within_networks(network_graph_data, nodes, path_processed_data, num_workers, use_low_memory=False,
                                  create_mip_data=False):

    """
    Calculates distances between nodes within each network graph using Dijkstra and saves the distances as HDF5 files.

    @param pandas.DataFrame network_graph_data: A pandas DataFrame containing information about network graph edges.
    @param str path_processed_data: Path to the directory where the processed data will be saved.
    @param int num_workers: numbers of threads to process distances
    @param bool use_low_memory: indicating of large matrices can be used or not to calculate distances

    """
    os.makedirs(path_processed_data + '/inner_infrastructure_distances/', exist_ok=True)
    if create_mip_data:
        os.makedirs(path_processed_data + '/mip_data/', exist_ok=True)
    if (network_graph_data is None or network_graph_data.empty or nodes is None or nodes.empty
            or not {'graph', 'node_start', 'node_end', 'distance'}.issubset(network_graph_data.columns)):
        return

    def save_distances_columnwise(inp):
        inp.fillna(math.inf, inplace=True)

        if False:  # todo: remove (was used to check if distances are reasonable)

            distances = calc_distance_list_to_single(nodes.loc[inp.columns, 'latitude'], nodes.loc[inp.columns, 'longitude'],
                                                     nodes.loc[inp.index[0], 'latitude'], nodes.loc[inp.index[0], 'longitude'])
            distances = pd.DataFrame(distances, index=inp.columns, columns=inp.index).transpose()

            difference = inp.div(distances)
            difference.fillna(1, inplace=True)

            if difference.min(axis=1).values[0] < 0.99:
                print(difference.min(axis=1))

        inp.to_hdf(path_processed_data + '/inner_infrastructure_distances/' + inp.columns[0] + '.h5', key=inp.columns[0],
                   mode='w', format='table')

    def save_distances_per_node(n):
        distances = nx.single_source_dijkstra_path_length(graph, n)
        distances = pd.DataFrame(distances.values(), index=[*distances.keys()], columns=[n])
        distances.fillna(math.inf, inplace=True)

        distances.to_hdf(path_processed_data + '/inner_infrastructure_distances/' + n + '.h5', key=n,
                         mode='w', format='table')

    def create_graphs(graph_id):
        # create networkx graph
        graph_local = nx.Graph()
        edges_graph_local = network_graph_data[network_graph_data['graph'] == graph_id].index
        processed_nodes = []

        for edge in edges_graph_local:
            node_start = network_graph_data.loc[edge, 'node_start']
            node_end = network_graph_data.loc[edge, 'node_end']
            distance = network_graph_data.loc[edge, 'distance']

            if node_start not in processed_nodes:
                graph_local.add_node(node_start, pos=(nodes.loc[node_start, 'longitude'], nodes.loc[node_start, 'latitude']))
                processed_nodes.append(node_start)

            if node_end not in processed_nodes:
                graph_local.add_node(node_end, pos=(nodes.loc[node_end, 'longitude'], nodes.loc[node_end, 'latitude']))
                processed_nodes.append(node_end)

            graph_local.add_edge(node_start, node_end, weight=distance)

        if not use_low_memory:
            all_distances_network = dict(nx.all_pairs_dijkstra_path_length(graph_local))
            all_distances_network = pd.DataFrame(all_distances_network)

            # save distances as hdf files
            all_distances_network = all_distances_network.transpose()

        else:
            all_distances_network = None

        return graph_id, graph_local, all_distances_network

    graphs = set(sorted(network_graph_data['graph'].tolist()))

    inputs = tqdm(graphs)
    results = Parallel(n_jobs=num_workers)(delayed(create_graphs)(i) for i in inputs)

    network_graph_data.sort_index(inplace=True)

    graph_objects = {}
    for r in results:

        # nodes_lon = nodes.loc[r[2].index, 'longitude']
        # nodes_lat = nodes.loc[r[2].index, 'latitude']
        #
        # all_distances = calc_distance_list_to_list(nodes_lat, nodes_lon, nodes_lat, nodes_lon)
        # all_distances = pd.DataFrame(all_distances, index=r[2].index, columns=r[2].index)
        #
        # affected_graph = False
        # for node_1 in all_distances.index:
        #     for node_2 in all_distances.index:
        #         if all_distances.loc[node_1, node_2] * 0.99 > r[2].loc[node_1, node_2]:
        #
        #             print(r[2].loc[node_1, node_2] / all_distances.loc[node_1, node_2])
        #
        #             # affected_graph = True
        #
        # if affected_graph:
        #     pos = nx.get_node_attributes(r[1], 'pos')
        #     nx.draw(r[1], pos)
        #     label = nx.get_edge_attributes(r[1], 'weight')
        #     nx.draw_networkx_edge_labels(r[1], pos, edge_labels=label)
        #
        #     import matplotlib.pyplot as plt
        #     plt.show()

        if not use_low_memory:
            graph_objects[r[0]] = {'graph': r[1],
                                   'distances': r[2]}

        else:
            graph_objects[r[0]] = {'graph': r[1],
                                   'distances': None}

    for g in graph_objects.keys():

        graph = graph_objects[g]['graph']
        if not nx.is_connected(graph):
            # only for debugging if nodes of a graph are not connected to graph

            print(g)

            sub_graphs = nx.connected_components(graph)
            subgraph_nodes = []
            i = 0
            for i, nodes in enumerate(sub_graphs):
                print(len(nodes))
                subgraph_nodes.append(nodes)

            print('number of subgraphs: ' + str(i + 1))

        # calculate distance and save in dataframe
        if not use_low_memory:

            all_distances_network_df = graph_objects[g]['distances']

            # all_distances_columns = all_distances_network_df.columns
            # all_distances_index = all_distances_network_df.index
            #
            # all_distances_network_np = all_distances_network_df.to_numpy()

            if create_mip_data:
                all_distances_network_df.to_csv(path_processed_data + '/mip_data/' + g + '.csv')

            inputs = []
            for i in all_distances_network_df.index:
                inputs.append(all_distances_network_df.loc[[i], :].transpose())

            inputs = tqdm(inputs)

            # inputs = tqdm(all_distances_network_df.columns)
            Parallel(n_jobs=num_workers)(delayed(save_distances_columnwise)(i) for i in inputs)

        else:
            edges_graph = network_graph_data[network_graph_data['graph'] == g].index
            nodes = network_graph_data.loc[edges_graph, 'node_start'].tolist() + network_graph_data.loc[edges_graph, 'node_end'].tolist()
            nodes = list(set(nodes))

            inputs = tqdm(nodes)
            Parallel(n_jobs=num_workers)(delayed(save_distances_per_node)(i) for i in inputs)

            if create_mip_data:
                # The MIP needs a matrix even in low-memory mode. Stream rows
                # instead of silently omitting this output or holding N² values.
                with open(path_processed_data + '/mip_data/' + g + '.csv', 'w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([''] + nodes)
                    for node in nodes:
                        distances = nx.single_source_dijkstra_path_length(graph, node)
                        writer.writerow([node] + [distances.get(other, math.inf) for other in nodes])


def get_distances_of_closest_infrastructure(config, options, path_processed_data, number_workers):

    """
    Finds the distances to the closest infrastructure nodes for each option.

    @param pandas.DataFrame options: A DataFrame containing the options data, including latitude, longitude, and graph information.
    @param str path_processed_data: The path to save the processed data.
    @param int number_workers: Number of threads to process distances

    @return: A DataFrame containing the minimal distances and the corresponding closest nodes for each option.
    @rtype: pandas.DataFrame
    """
    if options is None:
        options = pd.DataFrame()
    if options.empty or not {'latitude', 'longitude', 'graph'}.issubset(options.columns):
        distances = pd.DataFrame(columns=['minimal_distance', 'closest_node'])
        distances.to_csv(path_processed_data + 'minimal_distances.csv')
        with open(path_processed_data + 'within_tolerance.json', 'w', encoding='utf-8') as f:
            json.dump({}, f, indent=2)
        return distances

    def calculate_distance(i):

        latitude = options.at[i, 'latitude']
        longitude = options.at[i, 'longitude']

        graph_1 = options.at[i, 'graph']

        # if we keep i in options, distance will always be 0
        options_without_i = options.copy().drop(i)

        # if i belongs to an infrastructure, remove options of this infrastructure
        if graph_1 is not None:
            other_options = options_without_i[options_without_i['graph'] != graph_1]
        else:
            other_options = options_without_i.copy()

        if other_options.empty:
            return math.inf, None, []

        direct_distances = calc_distance_list_to_single(other_options['latitude'], other_options['longitude'],
                                                        latitude, longitude)

        distances_df = pd.Series(direct_distances, index=other_options.index)

        in_tolerance_distances_df = distances_df[distances_df <= config['tolerance_distance']].index.tolist()

        return distances_df.min(), distances_df.idxmin(), in_tolerance_distances_df

    inputs = tqdm(options.index)
    results = Parallel(n_jobs=number_workers)(delayed(calculate_distance)(i) for i in inputs)

    min_distances = []
    min_nodes = []
    in_tolerance_nodes = []

    for r in results:
        min_distances.append(r[0])
        min_nodes.append(r[1])
        in_tolerance_nodes.append(r[2])

    distances = pd.DataFrame({'minimal_distance': min_distances,
                              'closest_node': min_nodes},
                             index=options.index)
    distances.to_csv(path_processed_data + 'minimal_distances.csv')

    # JSON dict: {location_name: [location_1, location_2, ...]}
    within_tolerance_dict = {
        str(idx): [str(node) for node in nodes]
        for idx, nodes in zip(options.index, in_tolerance_nodes)
    }

    with open(path_processed_data + 'within_tolerance.json', 'w', encoding='utf-8') as f:
        json.dump(within_tolerance_dict, f, indent=2)
