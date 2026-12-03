import itertools
import os
import math
import logging
import time

import networkx as nx
import pandas as pd
import numpy as np
import random
import shapely
import geopandas as gpd
from pyproj import CRS, Transformer
from shapely import geometry, ops
from shapely.geometry import Point, Polygon, MultiLineString, LineString

from joblib import Parallel, delayed
from tqdm import tqdm

from algorithm.methods_geographic import calc_distance_single_to_single, calc_distance_list_to_list
from data_processing.helpers_misc import create_random_colors
from data_processing.pipeline_source_data import filter_pipeline_fuel, read_pipeline_data

import warnings
warnings.filterwarnings('ignore')


def extend_line_in_both_directions(coord1, coord2, extension_percentage):
    """
    extends a linestring in both direction without changing the direction

    @param coord1: start coordinate
    @param coord2: end coordinate
    @param extension_percentage: percentage by how much line should be extended
    @return: LineString of extended line
    """

    # Create a LineString from the two coordinates
    line = LineString([coord1, coord2])

    # Calculate the direction vector of the LineString
    direction_vector = np.array([coord1.x, coord1.y]) - np.array([coord2.x, coord2.y])

    # Normalize the direction vector
    norm = np.linalg.norm(direction_vector)
    if norm != 0:
        direction_vector /= norm

    # Calculate the extension length based on the keyword (percentage)
    line_length = line.length
    extension_length = line_length * extension_percentage

    # Calculate the new end points in both directions
    new_end_point1 = Point([coord1.x + direction_vector[0] * extension_length,
                            coord1.y + direction_vector[1] * extension_length])
    new_end_point2 = Point([coord2.x - direction_vector[0] * extension_length,
                            coord2.y - direction_vector[1] * extension_length])

    # Create the extended LineString
    extended_linestring = LineString([new_end_point1, new_end_point2])

    return extended_linestring


def get_points_from_intersection(intersection):
    """
    Convert a shapely intersection result into points which can be used to build connecting LineStrings.
    """

    if intersection.is_empty:
        return []

    if isinstance(intersection, Point):
        return [intersection]

    if isinstance(intersection, LineString):
        coords = list(intersection.coords)
        if not coords:
            return []

        points = [Point(coords[0])]
        if coords[-1] != coords[0]:
            points.append(Point(coords[-1]))

        return points

    if hasattr(intersection, 'geoms'):
        points = []
        for geom in intersection.geoms:
            points += get_points_from_intersection(geom)

        return points

    return []


def add_unique_points(points, new_points):
    existing_coordinates = {(round(point.x, 12), round(point.y, 12)) for point in points}
    for point in new_points:
        coordinates = (round(point.x, 12), round(point.y, 12))
        if coordinates not in existing_coordinates:
            points.append(point)
            existing_coordinates.add(coordinates)

    return points


def close_gaps(line_combinations, existing_lines, gap_distance, apply_duplicate_removing=False,
               min_distance=0, extend_lines=False, return_connections=False):

    """
    Check line pairs within gap_distance and add lines to close their gaps.

    @param list line_combinations: combination of two lines / networks to compare
    @param list existing_lines: list of existing lines for comparison with newly created lines
    @param float gap_distance: If two lines / networks are closer to each other than gap distance, connect both
    @param bool apply_duplicate_removing: if two lines are parallel and close to each other, remove one
    @param float min_distance: only connect lines / networks where distance is higher than min distance
    @param bool extend_lines: sometimes line are not connected due to floating point errors. Increasing them slightly solves problem
    @param bool return_connections: also return source pairs and nearest points for shared-node insertion

    @return: list of old lines including gap closing lines
    """

    new_lines = {}
    lines_to_remove = []
    connections = []
    for lines in tqdm(line_combinations):
        l1 = lines[0]
        l2 = lines[1]

        if not _bounds_could_bridge(l1.bounds, l2.bounds, gap_distance):
            continue
        closest_points = ops.nearest_points(l1, l2)
        distance = calc_distance_single_to_single(closest_points[0].y, closest_points[0].x,
                                                  closest_points[1].y, closest_points[1].x)
        if min_distance <= distance <= gap_distance:
            new_line_points = closest_points
            if extend_lines:

                if distance < 1:
                    # sometimes distances are very short. Here it is possible to get issues with floating
                    # point errors. Therefore, very short distances are addressed by building a rectangle
                    # around the connection point and add all 4 edges to the graph
                    center = Point(closest_points[0])

                    p1 = Point([center.x - 0.01, center.y + 0.01])
                    p2 = Point([center.x + 0.01, center.y + 0.01])
                    p3 = Point([center.x + 0.01, center.y - 0.01])
                    p4 = Point([center.x - 0.01, center.y - 0.01])

                    polygon_around_center = Polygon([p1, p2, p3, p4])
                    exterior = polygon_around_center.boundary.coords
                    exterior = [LineString(exterior[k:k + 2]) for k in range(len(exterior) - 1)]

                    # get intersection points with polygon exterior
                    points = []
                    point_owners = {}
                    l1_intersects = False
                    l2_intersects = False
                    for e in exterior:
                        if e.intersects(l1):
                            new_points = get_points_from_intersection(e.intersection(l1))
                            if new_points:
                                l1_intersects = True
                                points = add_unique_points(points, new_points)
                                for point in new_points:
                                    point_owners[(round(point.x, 12), round(point.y, 12))] = l1

                        if e.intersects(l2):
                            new_points = get_points_from_intersection(e.intersection(l2))
                            if new_points:
                                l2_intersects = True
                                points = add_unique_points(points, new_points)
                                for point in new_points:
                                    point_owners.setdefault((round(point.x, 12), round(point.y, 12)), l2)

                    if not l1_intersects or not l2_intersects:
                        # Short routes can lie wholly inside the rectangle. Its
                        # perimeter then misses them; never discard those routes.
                        direct_line = LineString(closest_points)
                        if direct_line.length and direct_line not in existing_lines:
                            new_lines[direct_line] = distance
                            connections.append((l1, l2, closest_points[0], closest_points[1],
                                                direct_line, distance))
                        continue

                    added_lines = []
                    for combination in itertools.combinations(points, 2):
                        int_1 = combination[0]
                        int_2 = combination[1]

                        new_line = LineString([int_1, int_2])
                        new_lines[new_line] = 0
                        owner_1 = point_owners[(round(int_1.x, 12), round(int_1.y, 12))]
                        owner_2 = point_owners[(round(int_2.x, 12), round(int_2.y, 12))]
                        connections.append((owner_1, owner_2, int_1, int_2, new_line, distance))

                        added_lines.append(new_line)

                    # if added_lines:
                    #
                    #     fig, ax = plt.subplots()
                    #
                    #     old = gpd.GeoDataFrame(geometry=[l1, l2])
                    #     new = gpd.GeoDataFrame(geometry=added_lines)
                    #
                    #     old.plot(ax=ax, color=['blue', 'green'])
                    #     new.plot(ax=ax, color=create_random_colors(len(added_lines)), linestyle='dashed')
                    #
                    #     plt.show()

                    continue
                else:
                    l3 = extend_line_in_both_directions(new_line_points[0], new_line_points[1], 0.1)

            else:
                l3 = geometry.LineString(new_line_points)

            if l3 not in existing_lines and l3 not in new_lines:
                new_lines[l3] = distance
                connections.append((l1, l2, closest_points[0], closest_points[1], l3, distance))

                # if return_combinations:
                #
                #     if l1 not in [*line_combinations_dict.keys()]:
                #         if isinstance(l1, shapely.MultiLineString):
                #             l1_segments = [s for s in l1.geoms]
                #         else:
                #             l1_segments = [l1]
                #
                #         if isinstance(l3, shapely.MultiLineString):
                #             l3_segments = [s for s in l3.geoms]
                #         else:
                #             l3_segments = [l3]
                #
                #         line_combinations_dict[l1] = l1_segments + l3_segments
                #     else:
                #
                #         if isinstance(l3, shapely.MultiLineString):
                #             l3_segments = [s for s in l1.geoms]
                #         else:
                #             l3_segments = [l3]
                #
                #         line_combinations_dict[l1] += l3_segments

    if apply_duplicate_removing:

        # sort new lines by their length. If new lines were created close to each other, remove the shorter ones
        # This approach helps to reduce the number of lines added
        sorted_lines = dict(sorted(new_lines.items(), key=lambda item: item[1]))
        sorted_lines = set(sorted_lines)

        lines_to_remove = set()
        combinations = list(itertools.combinations(sorted_lines, 2))
        for c in tqdm(combinations):
            l1 = c[0]
            l2 = c[1]

            if (l1 in lines_to_remove) | (l2 in lines_to_remove):
                continue

            if l1 == l2:
                lines_to_remove.update([l2])

            closest_points = ops.nearest_points(l1, l2)
            distance = calc_distance_single_to_single(closest_points[0].y, closest_points[0].x,
                                                      closest_points[1].y, closest_points[1].x)

            if distance <= gap_distance:
                lines_to_remove.update([l2])

        new_lines = sorted_lines - lines_to_remove

        print(len(new_lines))
        if return_connections:
            return new_lines, lines_to_remove, connections
        return new_lines, lines_to_remove

    else:
        new_lines = [*new_lines.keys()]
        if return_connections:
            return new_lines, lines_to_remove, connections
        return new_lines, lines_to_remove

    # if not return_combinations:
    #     return new_lines
    # else:
    #     return line_combinations_dict


def find_group_in_data(data):

    """
    Finds connected groups of lines within the given list of geometric line data.

    @param list data: A list containing geometric line data. The first two elements of the list represent
                      the initial groups of lines (group_one and group_two, respectively). Subsequent elements
                      are ignored.
    @return: A tuple containing two lists:
             - group_one: A list representing the first group of connected lines found in the data.
             - group_two: A list representing the residual lines.

    @rtype (list, list)
    """

    # input list with lines
    group_one = data[0]
    group_two = data[1]

    old_group = None
    while group_one != old_group:  # while loop stops as soon as group one has not changed since last loop

        old_group = group_one.copy()

        # each time an element has been added to a group, we restart the for loop as new element might be connected
        # to not connected elements
        broken = False

        # there might be a third line which connects l1 and l2
        l1 = None
        l2 = None
        for l1 in group_one:
            for l2 in group_two:

                if l1 == l2:
                    # if same line --> ignore
                    continue

                if (l1.intersects(l2)) | (l1.equals(l2)):
                    # The different elements do not exist in both groups but at least two intersect
                    broken = True
                    break

            if broken:
                break

        if broken:
            # remove lines from groups as merged line replaces them
            if l1 in group_one:
                group_one.remove(l1)

            if l2 in group_one:
                group_one.remove(l2)

            if l1 in group_two:
                group_two.remove(l1)

            if l2 in group_two:
                group_two.remove(l2)

            if not l1.equals(l2):

                if isinstance(l1, MultiLineString):
                    l1 = [i for i in l1.geoms]
                else:
                    l1 = [l1]

                if isinstance(l2, MultiLineString):
                    l2 = [i for i in l2.geoms]
                else:
                    l2 = [l2]

                data_new = gpd.GeoDataFrame(geometry=l1 + l2)
                data_new = data_new.explode(ignore_index=True)
                lines = data_new['geometry'].tolist()

            else:
                if isinstance(l1, MultiLineString):
                    l1 = [i for i in l1.geoms]
                else:
                    l1 = [l1]

                data_new = gpd.GeoDataFrame(geometry=l1)
                data_new = data_new.explode(ignore_index=True)
                lines = data_new['geometry'].tolist()

            multi_line = geometry.MultiLineString(lines)
            merged_line = ops.linemerge(multi_line)

            # try:
            #     multi_line = geometry.MultiLineString([l1, l2])
            #     merged_line = ops.linemerge(multi_line)
            #
            # except:
            #     # l1 or l2 are several LineStrings and need to be split first
            #     def segments(curve):
            #         return list(map(geometry.LineString, zip(curve.coords[:-1],
            #                                                  curve.coords[1:])))
            #
            #     try:
            #         line_segments_1 = segments(l1)
            #         line_segments_2 = segments(l2)
            #
            #     except:
            #         # checks for undetected MultiLineStrings
            #         data_new = gpd.GeoDataFrame([l1], columns=['geometry'])
            #         data_new.set_geometry('geometry')
            #         data_new_exploded = data_new.explode(ignore_index=True)
            #
            #         line_segments_1 = []
            #         for line in data_new_exploded['geometry'].tolist():
            #             new_line = segments(line)
            #             for nl in new_line:
            #                 line_segments_1.append(nl)
            #
            #         data_new = gpd.GeoDataFrame([l2], columns=['geometry'])
            #         data_new.set_geometry('geometry')
            #         data_new_exploded = data_new.explode(ignore_index=True)
            #
            #         line_segments_2 = []
            #         for line in data_new_exploded['geometry'].tolist():
            #             new_line = segments(line)
            #             for nl in new_line:
            #                 line_segments_2.append(nl)
            #
            #     lines_list = line_segments_1 + line_segments_2
            #
            #     multi_line = geometry.MultiLineString(lines_list)
            #     merged_line = ops.linemerge(multi_line)

            # add merged line to group one
            group_one.append(merged_line)

    return group_one, group_two


def divide_data(lines_local, chunk_size=100):

    """
    shuffles all lines and puts them into equal size lists

    @param list lines_local: list with all lines
    @param int chunk_size: number of lists which will be returned

    @return: nested list with all lists containing the lines
    @rtype: list
    """

    # Adjust chunk size s.t. multiprocessing is optimally used
    if len(lines_local) / chunk_size < 120:
        chunk_size = max(math.ceil(len(lines_local) / 120), 50)

    divided_data = []
    random.shuffle(lines_local)
    for i in range(0, len(lines_local), chunk_size):
        divided_data.append(lines_local[i:i + chunk_size])

    return divided_data


def process_line_strings(lines_local, num_cores, gap_distance, with_adding_lines=False, extend_lines=False):

    if with_adding_lines:

        combinations = list(itertools.combinations(lines_local, 2))
        new_lines, lines_to_remove, connections = close_gaps(
            combinations, lines_local, gap_distance, extend_lines=extend_lines,
            return_connections=True)

        # remove lines to remove
        considered_lines = []
        for line in lines_local:
            if line not in lines_to_remove:
                considered_lines.append(line)
            else:
                print('line was removed')

        if connections:
            considered_lines, shared_bridges = _insert_shared_connection_nodes(considered_lines, connections)
            replaced_bridges = {id(connection[4]) for connection in connections}
            new_lines = [line for line in new_lines if id(line) not in replaced_bridges]
            new_lines.extend(shared_bridges)

        lines_local = considered_lines + new_lines

    # process for fast accumulation of common networks
    runs = 0
    while runs < 10:
        # the while loop is started as long as no changes have occurred within 10 runs
        old_sl = lines_local.copy()

        # if a large amount of geometries exist, we shuffle them so we don't have to combine all with each other
        lines_local = divide_data(lines_local)

        # process data
        inputs = []
        for s_local in lines_local:
            inputs.append([s_local.copy(), s_local.copy()])

        inputs = tqdm(inputs)

        results = Parallel(n_jobs=num_cores)(delayed(find_group_in_data)(i) for i in inputs)

        lines_local = []
        for result in results:
            lines_local = lines_local + result[0]

        if len(lines_local) == len(old_sl):
            # if no changes have occurred, increase run
            runs += 1
        else:
            # if lines have been connected, run is reset
            runs = 0

    return list(lines_local)


def _network_components(lines):
    """Node all intersections, then group line segments by shared endpoints."""
    noded = shapely.unary_union(lines)
    if isinstance(noded, LineString):
        segments = [noded]
    elif isinstance(noded, MultiLineString):
        segments = list(noded.geoms)
    else:
        raise ValueError('Pipeline network contains non-linear geometry: ' + noded.geom_type)

    graph = nx.Graph()
    for segment in segments:
        start = (round(segment.coords[0][0], 10), round(segment.coords[0][1], 10))
        end = (round(segment.coords[-1][0], 10), round(segment.coords[-1][1], 10))
        graph.add_edge(start, end)

    components = []
    node_to_component = {}
    for index, nodes in enumerate(nx.connected_components(graph)):
        components.append([])
        for node in nodes:
            node_to_component[node] = index

    for segment in segments:
        start = (round(segment.coords[0][0], 10), round(segment.coords[0][1], 10))
        components[node_to_component[start]].append(segment)

    return segments, components, node_to_component


def _split_line_at_point(line, point):
    """Insert one shared coordinate into a line without changing its old vertices."""
    coords = list(line.coords)
    position = line.project(point)
    if position <= 0:
        return [line], coords[0]
    if position >= line.length:
        return [line], coords[-1]

    traversed = 0.0
    for index, (start, end) in enumerate(zip(coords, coords[1:])):
        segment_length = math.hypot(end[0] - start[0], end[1] - start[1])
        if segment_length == 0:
            continue
        if traversed + segment_length < position:
            traversed += segment_length
            continue

        fraction = min(1.0, max(0.0, (position - traversed) / segment_length))
        if fraction == 0:
            anchor = start
        elif fraction == 1:
            anchor = end
        else:
            anchor = (start[0] + fraction * (end[0] - start[0]),
                      start[1] + fraction * (end[1] - start[1]))

        before = coords[:index + 1] + ([] if anchor == start else [anchor])
        after = ([] if anchor == end else [anchor]) + coords[index + 1:]
        pieces = [LineString(part) for part in (before, after) if len(set(part)) > 1]
        return pieces, anchor

    return [line], coords[-1]


def _insert_shared_connection_nodes(lines, connections):
    """Split source geometries at bridge endpoints and reuse those exact coordinates."""
    sources = {}
    bridges = set()

    def anchor_on_source(source, point):
        source_id = id(source)
        if source_id not in sources:
            original_parts = list(source.geoms) if isinstance(source, MultiLineString) else [source]
            sources[source_id] = (shapely.STRtree(original_parts),
                                  [[part] for part in original_parts])
        tree, split_parts = sources[source_id]
        original_index = int(tree.nearest(point))
        parts = split_parts[original_index]
        closest_index = min(range(len(parts)), key=lambda index: parts[index].distance(point))
        pieces, anchor = _split_line_at_point(parts[closest_index], point)
        parts[closest_index:closest_index + 1] = pieces
        return anchor

    for first, second, first_point, second_point, _, _ in connections:
        first_anchor = anchor_on_source(first, first_point)
        second_anchor = anchor_on_source(second, second_point)
        if first_anchor != second_anchor:
            bridges.add(LineString([first_anchor, second_anchor]))

    prepared = []
    for line in lines:
        if id(line) in sources:
            parts = [part for group in sources[id(line)][1] for part in group]
            prepared.append(parts[0] if len(parts) == 1 else MultiLineString(parts))
        else:
            prepared.append(line)
    return prepared, list(bridges)


def _bounds_could_bridge(first, second, gap_distance):
    """Skip component pairs whose geographic boxes exceed the gap limit."""
    first_min_x, first_min_y, first_max_x, first_max_y = first
    second_min_x, second_min_y, second_max_x, second_max_y = second
    latitude_limit = gap_distance / 100000
    if max(0, first_min_y - second_max_y, second_min_y - first_max_y) > latitude_limit:
        return False
    greatest_latitude = min(90, max(abs(first_min_y), abs(first_max_y),
                                    abs(second_min_y), abs(second_max_y)) + latitude_limit)
    longitude_limit = (360 if greatest_latitude == 90 else
                       min(360, gap_distance / (100000 * math.cos(math.radians(greatest_latitude)))))
    longitude_gap = min(
        max(0, first_min_x - (second_max_x + shift), second_min_x + shift - first_max_x)
        for shift in (-360, 0, 360))
    return longitude_gap <= longitude_limit


def _repair_components_with_close_gaps(lines, gap_distance):
    """Use the existing gap finder on disconnected components, then check again."""
    _, component_lines, _ = _network_components(lines)
    while len(component_lines) > 1:
        parts = [group[0] if len(group) == 1 else MultiLineString(group)
                 for group in component_lines]
        logging.info('Checking gaps between %d pipeline components', len(parts))
        _, _, connections = close_gaps(
            list(itertools.combinations(parts, 2)), parts, gap_distance,
            extend_lines=True, return_connections=True)
        if not connections:
            break

        # The gap finder supplies all nearby pairs at once. Keep only the
        # shortest links needed to join their components.
        parent = {id(part): id(part) for part in parts}

        def find(source_id):
            while parent[source_id] != source_id:
                parent[source_id] = parent[parent[source_id]]
                source_id = parent[source_id]
            return source_id

        selected = []
        for connection in sorted(connections, key=lambda item: item[5]):
            first_id = find(id(connection[0]))
            second_id = find(id(connection[1]))
            if first_id != second_id:
                parent[second_id] = first_id
                selected.append(connection)

        if not selected:
            break
        logging.info('Adding %d shared-node links between pipeline components', len(selected))
        prepared, bridges = _insert_shared_connection_nodes(parts, selected)
        _, repaired_components, _ = _network_components(prepared + bridges)
        if len(repaired_components) >= len(component_lines):
            logging.warning('Pipeline gap connectors did not reduce the component count')
            break
        component_lines = repaired_components

    return [group[0] if len(group) == 1 else MultiLineString(group)
            for group in component_lines]


def _linear_parts(geom):
    """Keep only nonempty line geometry after clipping or subtracting an area."""
    if geom.is_empty:
        return []
    if isinstance(geom, (LineString, MultiLineString)):
        return [geom]
    if hasattr(geom, 'geoms'):
        return [part for item in geom.geoms for part in _linear_parts(item)]
    return []


def _lines_near_point_outside_frame(lines, destination, frame_polygon, gap_distance):
    """Retain route sections outside the frame that are near a point, in metres."""
    local_crs = CRS.from_proj4(
        f'+proj=aeqd +lat_0={destination.y} +lon_0={destination.x} '
        '+datum=WGS84 +units=m +no_defs')
    project = Transformer.from_crs('EPSG:4326', local_crs, always_xy=True).transform
    origin = Point(0, 0)
    additional_lines = []
    for line in lines:
        if ops.transform(project, line).distance(origin) < gap_distance:
            additional_lines.extend(_linear_parts(line.difference(frame_polygon)))
    return additional_lines


def group_LineStrings(name, num_cores, path_to_file, path_processed_data, gap_distance, boundaries, destination,
                      use_minimal_example=False):

    """
    Reads global energy monitor data, filters pipeline data based on status, removes rows with no geodata information,
    constructs a GeoDataFrame, sorts lines into groups if they intersect, and saves processed data in a folder.

    @param str path_to_file: Path to the file containing network.
    @param str path_processed_data: Path to the directory containing the raw data files.
    @param str name: Name of the file containing the energy monitor data (without file extension).
    @param int num_cores: Number of CPU cores to use for parallel processing (default is 4).
    @param bool use_minimal_example: Indicates if only subset of data should be used
    @param float gap_distance: connects two linestrings automatically if their distance is below gap_distance
    """
    name_folder = path_processed_data + name + '_network_data/'
    os.makedirs(name_folder, exist_ok=True)
    for existing_file in os.listdir(name_folder):
        if existing_file.startswith('sorted_' + name + '_networks_') and existing_file.endswith('.csv'):
            os.remove(os.path.join(name_folder, existing_file))
    if not os.path.exists(path_to_file):
        logging.info('No raw %s pipeline file found at %s; keep empty network folder',
                     name, path_to_file)
        return

    # read global energy monitor data
    data = read_pipeline_data(name, path_to_file, path_processed_data)
    data = filter_pipeline_fuel(data, name)
    if data.empty or 'WKTFormat' not in data.columns:
        logging.info('No usable %s pipeline rows found; keep empty network folder', name)
        return

    # filter pipeline data based on status
    data = data.loc[data['Status'].astype(str).str.casefold().isin(['operating', 'construction'])]

    # remove rows which have no geodata information
    data = data[data['WKTFormat'].notna()]
    empty_rows = data[data['WKTFormat'] == '--'].index.tolist()
    data.drop(empty_rows, inplace=True)

    # drop duplicates
    data.drop_duplicates(subset=['WKTFormat'], inplace=True)

    # construct geodataframe
    data_new = gpd.GeoDataFrame(pd.Series(data['WKTFormat'].tolist()).apply(shapely.wkt.loads), columns=['geometry'])
    data_new.set_geometry('geometry')

    # fig, ax = plt.subplots()
    # data_old = data_new.copy()

    single_lines = data_new['geometry'].tolist()
    single_lines_copy = single_lines.copy()

    min_latitude, max_latitude, min_longitude, max_longitude = boundaries
    frame_polygon = Polygon([
        Point(min_longitude, max_latitude),
        Point(max_longitude, max_latitude),
        Point(max_longitude, min_latitude),
        Point(min_longitude, min_latitude),
    ])

    new_single_lines = []
    for line in single_lines:
        if line.intersects(frame_polygon):
            new_single_lines.extend(_linear_parts(line.intersection(frame_polygon)))

    single_lines = new_single_lines

    # fig, ax = plt.subplots()
    # network = gpd.GeoDataFrame(geometry=single_lines)
    # network.plot(ax=ax, colors='red')
    # plt.show()

    # always consider infrastructure close to destination since destination might not be in the chosen boundaries
    if isinstance(destination, Point):
        additional_lines = _lines_near_point_outside_frame(
            single_lines_copy, destination, frame_polygon, gap_distance)
    else:
        additional_lines = []
        for line in single_lines_copy:
            if line.intersects(destination):
                additional_lines.extend(_linear_parts(line.intersection(destination)))

    single_lines = single_lines + additional_lines
    if not single_lines:
        logging.info('No %s pipelines intersect selected infrastructure area or destination; keep empty network folder',
                     name)
        return

    logging.info('Group single lines to networks')
    single_lines = process_line_strings(single_lines, num_cores, gap_distance, with_adding_lines=True)
    single_lines = process_line_strings(single_lines, num_cores, gap_distance, with_adding_lines=True, extend_lines=True)

    logging.info('Check created networks')
    checked_single_lines = set()
    for network_index, network in enumerate(single_lines, start=1):
        if isinstance(network, MultiLineString):
            logging.info('Checking %s pipeline network %d/%d (%d line parts)',
                         name, network_index, len(single_lines), len(network.geoms))
            check_started = time.monotonic()
            connected_parts = _repair_components_with_close_gaps(list(network.geoms), gap_distance)
            logging.info('Checked %s pipeline network %d/%d in %.1f s: %d components',
                         name, network_index, len(single_lines), time.monotonic() - check_started,
                         len(connected_parts))
            if len(connected_parts) > 1:
                remaining_gaps = []
                for first, second in itertools.combinations(connected_parts, 2):
                    if not _bounds_could_bridge(first.bounds, second.bounds, gap_distance):
                        continue
                    point_first, point_second = ops.nearest_points(first, second)
                    remaining_gaps.append(calc_distance_single_to_single(
                        point_first.y, point_first.x, point_second.y, point_second.x))
                nearest_gap = min(remaining_gaps, default=math.inf)
                if nearest_gap <= gap_distance:
                    logging.warning(
                        '%s pipeline network still disconnected: %d separate components; '
                        'nearest gap %.1f km (limit %.1f km), bounds %s',
                        name, len(connected_parts), nearest_gap / 1000, gap_distance / 1000,
                        tuple(round(value, 4) for value in network.bounds))
            checked_single_lines.update(connected_parts)
        else:
            checked_single_lines.add(network)

    networks_to_save = [network for network in checked_single_lines if not network.is_empty]
    logging.info('Saving %d %s pipeline networks', len(networks_to_save), name)
    save_started = time.monotonic()
    for network_number, network in enumerate(networks_to_save):
        parts = list(network.geoms) if isinstance(network, MultiLineString) else [network]
        if len(parts) >= 1000 or network_number % max(1, len(networks_to_save) // 10) == 0:
            logging.info('Writing %s pipeline network %d/%d (%d line parts)',
                         name, network_number + 1, len(networks_to_save), len(parts))
        pd.DataFrame({'geometry': [part.wkt for part in parts]}).to_csv(
            name_folder + 'sorted_' + name + '_networks_' + str(network_number) + '.csv', sep=';')
    logging.info('Saved %d %s pipeline networks in %.1f s',
                 len(networks_to_save), name, time.monotonic() - save_started)

