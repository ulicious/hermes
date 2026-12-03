"""Join pipeline networks, then repair long routes across original local gaps."""

from bisect import bisect_left
from collections import OrderedDict
from heapq import heappop, heappush
import logging
import math

import networkx as nx
import numpy as np
from pyproj import Geod
import shapely
from shapely.geometry import LineString, MultiLineString, Point, box


logger = logging.getLogger(__name__)
_EARTH = Geod(a=6371000, b=6371000)
_POINT_TOLERANCE = 1e-10
_CANDIDATE_TYPE = np.dtype([
    ('distance', 'f8'), ('first', 'i8'), ('second', 'i8'),
    ('first_x', 'f8'), ('first_y', 'f8'), ('second_x', 'f8'), ('second_y', 'f8'),
])


def _linear_parts(geometry):
    if geometry.is_empty:
        return []
    if isinstance(geometry, LineString):
        return [geometry] if geometry.length else []
    if hasattr(geometry, 'geoms'):
        return [part for item in geometry.geoms for part in _linear_parts(item)]
    return []


def _coordinate(point):
    return tuple(float(value) for value in point[:2])


def _node(coordinate):
    return tuple(round(value, 12) for value in coordinate)


def _distance(first, second):
    return float(_EARTH.inv(first[0], first[1], second[0], second[1])[2])


def _search_boxes(geometry, distance):
    """Use conservative geographic boxes; the exact filter uses metres."""
    min_x, min_y, max_x, max_y = geometry.bounds
    latitude_margin = distance / 100000
    extreme_latitude = min(90, max(abs(min_y), abs(max_y)) + latitude_margin)
    longitude_margin = (360 if extreme_latitude == 90 else
                        min(360, distance / (100000 * math.cos(math.radians(extreme_latitude)))))
    for shift in (-360, 0, 360):
        yield box(min_x - longitude_margin + shift, min_y - latitude_margin,
                  max_x + longitude_margin + shift, max_y + latitude_margin)


class _GapIndex:
    """Keep the indexed geometries unchanged, including after networks merge."""

    def __init__(self, geometries):
        self.geometries = np.asarray(geometries, dtype=object)
        self.tree = shapely.STRtree(self.geometries)

    def candidates(self, gap_distance, label):
        chunks = []
        batch_size = 512
        for start in range(0, len(self.geometries), batch_size):
            batch = self.geometries[start:start + batch_size]
            boxes = [bounds for geometry in batch for bounds in _search_boxes(geometry, gap_distance)]
            pairs = self.tree.query(boxes)
            first = start + pairs[0] // 3
            second = pairs[1]
            keep = first < second
            pairs = np.unique(np.column_stack((first[keep], second[keep])), axis=0)
            if not len(pairs):
                continue
            first, second = pairs.T
            links = shapely.shortest_line(self.geometries[first], self.geometries[second])
            points_first = shapely.get_coordinates(shapely.get_point(links, 0))
            points_second = shapely.get_coordinates(shapely.get_point(links, -1))
            distances = np.asarray(_EARTH.inv(points_first[:, 0], points_first[:, 1],
                                             points_second[:, 0], points_second[:, 1])[2])
            keep = distances <= gap_distance
            records = np.empty(int(keep.sum()), dtype=_CANDIDATE_TYPE)
            records['distance'] = distances[keep]
            records['first'], records['second'] = first[keep], second[keep]
            records['first_x'], records['first_y'] = points_first[keep].T
            records['second_x'], records['second_y'] = points_second[keep].T
            chunks.append(records)
            if start and start % (batch_size * 20) == 0:
                logger.info('%s: indexed %d/%d geometries', label, start, len(self.geometries))
        candidates = np.concatenate(chunks) if chunks else np.empty(0, dtype=_CANDIDATE_TYPE)
        candidates.sort(order=('distance', 'first', 'second'))
        logger.info('%s: %d globally sorted gap candidates', label, len(candidates))
        return candidates


class _RouteLine:
    """A fixed source line with ordered shared points inserted into its graph."""

    def __init__(self, geometry, identifier, graph):
        self.geometry = geometry
        self.identifier = identifier
        self.graph = graph
        self.coordinates = [_coordinate(point) for point in geometry.coords]
        lengths = [math.dist(first, second) for first, second in
                   zip(self.coordinates, self.coordinates[1:])]
        self.positions = list(np.concatenate(([0.0], np.cumsum(lengths))))
        self.nodes = {_node(coordinate) for coordinate in self.coordinates}
        for first, second in zip(self.coordinates, self.coordinates[1:]):
            self._add_edge(first, second)

    def _add_edge(self, first, second):
        if first != second:
            for coordinate in (first, second):
                if _node(coordinate) not in self.graph:
                    self.graph.add_node(_node(coordinate), coordinate=coordinate)
            self.graph.add_edge(_node(first), _node(second), key=self.identifier,
                                weight=_distance(first, second))

    def insert(self, coordinate):
        coordinate = _coordinate(coordinate)
        if _node(coordinate) in self.nodes:
            return _node(coordinate)
        position = self.geometry.project(Point(coordinate))
        index = bisect_left(self.positions, position)
        if index == 0 or index == len(self.positions):
            raise ValueError('Pipeline connection point lies outside its source line.')
        first, second = self.coordinates[index - 1:index + 1]
        self.graph.remove_edge(_node(first), _node(second), key=self.identifier)
        self.coordinates.insert(index, coordinate)
        self.positions.insert(index, position)
        self.nodes.add(_node(coordinate))
        self._add_edge(first, coordinate)
        self._add_edge(coordinate, second)
        return _node(coordinate)

    def export(self):
        return LineString(self.coordinates)


class _RouteSearch:
    """Resume a bounded Dijkstra search only as far as the next target needs."""

    def __init__(self, graph, source, cutoff):
        self.graph = graph
        self.cutoff = cutoff
        self.settled = {}
        self.seen = {source: 0.0}
        self.queue = [(0.0, source)]

    def contains(self, target):
        if target in self.settled:
            return True
        while self.queue:
            distance, node = heappop(self.queue)
            if node in self.settled:
                continue
            self.settled[node] = distance
            for neighbor, edges in self.graph[node].items():
                total = distance + min(edge['weight'] for edge in edges.values())
                if total <= self.cutoff and total < self.seen.get(neighbor, math.inf):
                    self.seen[neighbor] = total
                    heappush(self.queue, (total, neighbor))
            # Expand this node before returning so later targets can resume
            # from the complete frontier, including paths through this target.
            if node == target:
                return True
        return False


class _RoutingGraph:
    """Route between concrete points, without replacing the original gap index."""

    def __init__(self, geometries):
        self.graph = nx.MultiGraph()
        self.lines = [_RouteLine(line, index, self.graph) for index, line in enumerate(geometries)]
        self.original_count = len(self.lines)
        self.original_tree = shapely.STRtree(geometries)
        self.bridge_tree = None
        self.indexed_bridge_count = 0
        self.route_cache = OrderedDict()

    def _near_lines(self, coordinate):
        x, y = coordinate
        return self._intersecting_lines(box(x - _POINT_TOLERANCE, y - _POINT_TOLERANCE,
                                            x + _POINT_TOLERANCE, y + _POINT_TOLERANCE))

    def anchor(self, coordinate):
        coordinate = _coordinate(coordinate)
        if _node(coordinate) in self.graph:
            return _node(coordinate)
        point = Point(coordinate)
        inserted = False
        for index in self._near_lines(coordinate):
            line = self.lines[int(index)]
            if line.geometry.distance(point) <= _POINT_TOLERANCE:
                line.insert(coordinate)
                inserted = True
        if not inserted:
            raise ValueError('Pipeline connection point could not be located on its original line.')
        self.route_cache.clear()
        return _node(coordinate)

    def _intersecting_lines(self, bridge):
        original = [int(index) for index in self.original_tree.query(bridge, predicate='intersects')]
        bridge_count = len(self.lines) - self.original_count
        if bridge_count - self.indexed_bridge_count >= max(64, self.indexed_bridge_count // 2):
            self.bridge_tree = shapely.STRtree([line.geometry for line in self.lines[self.original_count:]])
            self.indexed_bridge_count = bridge_count
        if self.bridge_tree is not None:
            original.extend(self.original_count + int(index)
                            for index in self.bridge_tree.query(bridge, predicate='intersects'))
        original.extend(index for index in range(self.original_count + self.indexed_bridge_count, len(self.lines))
                        if self.lines[index].geometry.intersects(bridge))
        return original

    def add_bridge(self, first, second):
        first, second = self.anchor(first), self.anchor(second)
        if first == second:
            return None
        bridge = LineString([self.graph.nodes[first]['coordinate'], self.graph.nodes[second]['coordinate']])
        intersections = []
        for index in self._intersecting_lines(bridge):
            intersection = bridge.intersection(self.lines[index].geometry)
            for coordinate in shapely.get_coordinates(intersection):
                coordinate = _coordinate(coordinate)
                self.lines[index].insert(coordinate)
                intersections.append(coordinate)
        route = _RouteLine(bridge, len(self.lines), self.graph)
        self.lines.append(route)
        for coordinate in intersections:
            route.insert(coordinate)
        self.route_cache.clear()
        return bridge

    def within_route_distance(self, first, second, max_distance):
        first, second = _node(first), _node(second)
        cache_key = (first, max_distance)
        if cache_key not in self.route_cache:
            self.route_cache[cache_key] = _RouteSearch(self.graph, first, max_distance)
            if len(self.route_cache) > 16:
                self.route_cache.popitem(last=False)
        self.route_cache.move_to_end(cache_key)
        return self.route_cache[cache_key].contains(second)

    def networks(self):
        owners = {node: index for index, component in enumerate(nx.connected_components(self.graph))
                  for node in component}
        networks = [[] for _ in range(max(owners.values(), default=-1) + 1)]
        for line in self.lines:
            networks[owners[_node(line.coordinates[0])]].append(line.export())
        return [parts[0] if len(parts) == 1 else MultiLineString(parts) for parts in networks]


def _candidate_points(candidate):
    return (_coordinate((candidate['first_x'], candidate['first_y'])),
            _coordinate((candidate['second_x'], candidate['second_y'])))


def _join_networks(networks, routing, gap_distance):
    """Merge disjoint pairs once per round and rebuild only the current index."""
    iteration = 0
    while len(networks) > 1:
        candidates = _GapIndex(networks).candidates(gap_distance, 'Current pipeline networks')
        if not len(candidates):
            break
        # Complete zero-distance grouping before drawing positive-length links.
        if candidates[0]['distance'] == 0:
            candidates = candidates[candidates['distance'] == 0]
        used = set()
        merged = []
        for candidate in candidates:
            first, second = int(candidate['first']), int(candidate['second'])
            if first in used or second in used:
                continue
            used.update((first, second))
            parts = _linear_parts(networks[first]) + _linear_parts(networks[second])
            if candidate['distance'] > 0:
                bridge = routing.add_bridge(*_candidate_points(candidate))
                if bridge is not None:
                    parts.append(bridge)
            merged.append(MultiLineString(parts))
        if not used:
            break
        merged.extend(network for index, network in enumerate(networks) if index not in used)
        networks = merged
        iteration += 1
        logger.info('Pipeline merge round %d: %d pairs merged, %d networks remain',
                    iteration, len(used) // 2, len(networks))


def build_pipeline_networks(geometries, gap_distance, max_pipeline_route_distance):
    """Join current networks, then limit routes across the original local gaps.

    Inputs use longitude/latitude. Both distance limits and graph weights use
    metres. The final limit applies to the complete existing route, not its
    excess over the direct gap. Original geometries and gap candidates stay
    unchanged throughout network merging and route repair.
    """
    if not math.isfinite(gap_distance) or gap_distance < 0:
        raise ValueError('gap_distance must be a finite nonnegative distance in metres.')
    if not math.isfinite(max_pipeline_route_distance) or max_pipeline_route_distance <= 0:
        raise ValueError('max_pipeline_route_distance must be a finite positive distance in metres.')
    originals = [LineString([_coordinate(point) for point in part.coords])
                 for geometry in geometries for part in _linear_parts(geometry)]
    if not originals:
        return []
    global_index = _GapIndex(originals)
    original_candidates = global_index.candidates(gap_distance, 'Original pipeline sections')
    original_candidates = original_candidates[original_candidates['distance'] > 0]

    logger.info('Node existing pipeline intersections and group zero-distance networks')
    noded = _linear_parts(shapely.unary_union(originals))
    routing = _RoutingGraph(noded)
    networks = routing.networks()
    logger.info('Found %d naturally connected pipeline networks', len(networks))
    _join_networks(networks, routing, gap_distance)

    logger.info('Insert original candidate endpoints into the routing graph')
    for candidate in original_candidates:
        for point in _candidate_points(candidate):
            routing.anchor(point)

    logger.info('Check %d original gaps against the %.1f km absolute route limit',
                len(original_candidates), max_pipeline_route_distance / 1000)
    repaired = 0
    for index, candidate in enumerate(original_candidates):
        first, second = _candidate_points(candidate)
        if not routing.within_route_distance(first, second, max_pipeline_route_distance):
            # A configured limit below the direct gap cannot be achieved by this
            # connector. Do not repeatedly add a bridge that already exists.
            if not routing.graph.has_edge(_node(first), _node(second)):
                routing.add_bridge(first, second)
                repaired += 1
        if index and index % 10000 == 0:
            logger.info('Checked %d/%d original gaps; added %d route-repair connections',
                        index, len(original_candidates), repaired)
    networks = routing.networks()
    logger.info('Pipeline topology complete: %d networks, %d route-repair connections', len(networks), repaired)
    return networks
