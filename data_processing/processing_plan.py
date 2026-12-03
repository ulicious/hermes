"""The dependency graph shared by processing and algorithm startup."""

from pathlib import Path
from importlib import import_module
import logging

from data_processing.processing_tracker import ProcessingTracker, StageSpec, ProcessingDataError
from data_processing.configuration import DEFAULT_MAX_PIPELINE_ROUTE_DISTANCE


CODE_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)
INFRASTRUCTURE_STAGES = (
    'geography', 'gas_network_data', 'oil_network_data', 'gas_pipeline', 'oil_pipeline',
    'ports', 'gas_distances', 'oil_distances', 'shipping_distances',
    'closest_infrastructure', 'continent_connections', 'pipeline_border_routes',
    'infrastructure_conversion', 'mip_graph', 'mip_example',
)
START_STAGES = ('start_geometries', 'start_locations', 'start_mip_distances')


def pipeline_node_spacing(config):
    return 100000 if config.get('use_minimal_example') else config.get(
        'minimal_distance_between_pipeline_connection_points', 50000)


def pipeline_route_distance(config):
    return config.get('max_pipeline_route_distance', DEFAULT_MAX_PIPELINE_ROUTE_DISTANCE)


def processing_stages(config):
    project = Path(config['project_folder_path']).resolve()
    raw = project / 'raw_data'
    minimal = bool(config.get('use_minimal_example', False))
    mip = bool(config.get('create_mip_data', False))
    precompute_distances = not config.get('use_low_storage', False) or mip
    natural_earth = raw / 'natural_earth'

    def values(*keys):
        return {key: config.get(key) for key in keys}

    def reference(key):
        path = Path(config[key])
        return path if path.is_absolute() else project / path

    conversion_config = reference('conversion_config')
    transport_config = reference('transportation_config')
    cost_sources = (raw / config['location_data'], raw / config['country_data'], conversion_config)
    bounds = ([35, 71, -21, 45] if minimal else [config.get('infrastructure_' + key)
              for key in ('minimal_latitude', 'maximal_latitude', 'minimal_longitude', 'maximal_longitude')])
    area = {'use_minimal_example': minimal, 'bounds': bounds,
            'destination_type': config.get('destination_type'),
            'destination': config.get('destination_location') if config.get('destination_type') == 'location'
            else config.get('destination_countries'),
            'use_biggest_landmass': config.get('use_biggest_landmass')}

    def stage(name, outputs, dependencies=(), settings=None, sources=(), code=(),
              required=True, selected_sources=()):
        if name in INFRASTRUCTURE_STAGES:
            code += ('scripts/_1_script_process_raw_data.py',)
        return StageSpec(name=name, outputs=tuple(outputs), dependencies=tuple(dependencies),
                         settings=settings or {}, sources=tuple(sources),
                         code_files=tuple(CODE_ROOT / path for path in code),
                         required=required, selected_sources=tuple(selected_sources))

    stages = [stage('geography', ('landmasses.csv', 'coastlines.csv', 'water_availability.gpkg'),
                    settings={'use_minimal_example': minimal}, sources=(natural_earth, raw / 'water.zip'),
                    code=('data_processing/get_landmass_polygons_and_coastlines.py',
                          'data_processing/natural_earth_data.py'))]
    for kind, prefix in (('gas', 'PG'), ('oil', 'PL')):
        stages.append(stage(kind + '_network_data', (kind + '_network_data/',
                            'network_pipelines_' + kind + '_source.xlsx'),
                            settings=dict(area, gap_distance=config.get('gap_distance'),
                                          max_pipeline_route_distance=pipeline_route_distance(config)),
                            sources=(raw / config['network_pipelines_' + kind], natural_earth),
                            code=('data_processing/group_linestrings.py',
                                  'data_processing/pipeline_topology.py',
                                  'data_processing/configuration.py',
                                  'data_processing/pipeline_source_data.py',
                                  'data_processing/helpers_geometry.py',
                                  'data_processing/natural_earth_data.py',
                                  'data_processing/country_names.py', 'algorithm/methods_geographic.py')))
        stages.append(stage(kind + '_pipeline', (kind + '_pipeline_graphs.csv',
                                                kind + '_pipeline_node_locations.csv'),
                            dependencies=(kind + '_network_data',), sources=(natural_earth,),
                            settings={'minimal_distance_between_node': pipeline_node_spacing(config)},
                            code=('data_processing/process_network_data_to_network_objects.py',
                                  'data_processing/helpers_continent_connections.py',
                                  'data_processing/country_names.py', 'algorithm/methods_geographic.py')))
        outputs = ['inner_infrastructure_distances/' + prefix + '_*.h5']
        if mip:
            outputs.append('mip_data/' + prefix + '_*.csv')
        stages.append(stage(kind + '_distances', outputs, dependencies=(kind + '_pipeline',),
                            settings=dict(values('use_low_memory'), create_mip_data=mip),
                            code=('data_processing/calculate_inner_distances.py',),
                            required=precompute_distances))

    infrastructure = ('gas_pipeline', 'oil_pipeline', 'ports')
    stages.extend([
        stage('ports', ('ports.csv',), dependencies=('geography',), settings=area,
              sources=(raw / config['seaports'], natural_earth),
              code=('data_processing/process_ports.py', 'data_processing/country_names.py',
                    'data_processing/helpers_geometry.py')),
        stage('shipping_distances', ('inner_infrastructure_distances/port_distances.csv',),
              dependencies=('ports',), code=('data_processing/calculate_inner_distances.py',
                                             'algorithm/methods_geographic.py'),
              required=precompute_distances),
        stage('closest_infrastructure', ('minimal_distances.csv', 'within_tolerance.json'),
              dependencies=infrastructure, settings=values('tolerance_distance'),
              code=('data_processing/calculate_inner_distances.py', 'algorithm/methods_geographic.py')),
        stage('continent_connections', ('continent_connections.json',),
              dependencies=('geography', 'gas_pipeline', 'oil_pipeline'),
              code=('data_processing/helpers_continent_connections.py',)),
        stage('pipeline_border_routes', ('pipeline_border_nodes.csv', 'pipeline_border_routes.csv'),
              dependencies=('gas_pipeline', 'oil_pipeline'), settings=values('number_k_best_routes'),
              code=('data_processing/pipeline_border_routes.py',),
              required=bool(config.get('calculate_k_best_pipeline_border_routes', False))),
        stage('infrastructure_conversion', ('conversion_costs_and_efficiency.csv',),
              dependencies=infrastructure, sources=cost_sources + (natural_earth,),
              settings=values('available_commodity', 'low_temp_heat_available_at_ports',
                              'mid_temp_heat_available_at_ports', 'high_temp_heat_available_at_ports',
                              'low_temp_heat_available_at_pipelines', 'mid_temp_heat_available_at_pipelines',
                              'high_temp_heat_available_at_pipelines'),
              code=('data_processing/helpers_attach_costs.py', 'data_processing/configuration.py',
                    'data_processing/country_names.py', 'data_processing/helpers_geometry.py',
                    'algorithm/methods_conversion.py', 'algorithm/methods_geographic.py')),
        stage('mip_graph', ('mip_data/options.csv', 'mip_data/road_distances.csv',
                            'mip_data/new_pipeline_distances.csv', 'mip_data/port_distances.csv',
                            'mip_data/conversion_costs_and_efficiency.csv',
                            'mip_data/static_graph.pkl', 'mip_data/*_efficiencies.csv'),
              dependencies=infrastructure + ('geography', 'infrastructure_conversion',
                                             'gas_distances', 'oil_distances', 'shipping_distances'),
              sources=(transport_config, conversion_config), required=mip,
              settings=values('available_commodity', 'available_transport_means', 'tolerance_distance',
                              'max_length_new_segment', 'no_road_multiplier'),
              code=('data_processing/process_mip_data.py', 'mixed_integer_program/mip_data_helpers.py')),
        stage('mip_example', ('mip_data/minimal/static_graph.pkl', 'mip_data/minimal_case.pkl'),
              sources=(transport_config, conversion_config), required=False,
              settings=values('available_commodity', 'available_transport_means'),
              code=('data_processing/process_mip_data.py', 'mixed_integer_program/mip_data_helpers.py')),
        stage('start_geometries', ('start_location_geometries.csv',), sources=(natural_earth,
                  raw / config['country_data'], raw / config['location_data']),
              selected_sources=((conversion_config, ('cost_type',)),),
              settings=values('use_minimal_example', 'number_locations', 'location_creation_type',
                  'start_location_area_type', 'start_location_minimal_latitude',
                  'start_location_maximal_latitude', 'start_location_minimal_longitude',
                  'start_location_maximal_longitude', 'start_location_countries', 'origin_continents',
                  'each_country_at_least_one_location', 'create_locations_for_islands',
                  'island_area_threshold', 'use_voronoi_cells', 'use_biggest_landmass'),
              code=('scripts/_2_create_random_locations.py',
                    'data_processing/helpers_create_voronoi_cells.py',
                    'data_processing/helpers_geometry.py', 'data_processing/natural_earth_data.py',
                    'data_processing/country_names.py', 'data_processing/configuration.py',
                    'algorithm/methods_geographic.py',
                    'data_processing/helpers_attach_costs.py')),
        stage('start_locations', ('../start_destination_combinations.csv',),
              dependencies=('start_geometries',), sources=cost_sources,
              settings=values('available_commodity', 'use_voronoi_cells', 'weight_hydrogen_costs_by_quantity',
                              'low_temp_heat_available_at_start', 'mid_temp_heat_available_at_start',
                              'high_temp_heat_available_at_start'),
              code=('data_processing/helpers_attach_costs.py', 'data_processing/configuration.py',
                    'data_processing/country_names.py', 'algorithm/methods_conversion.py')),
        stage('start_mip_distances', ('mip_data/*_start_road_distances.csv',
                                      'mip_data/*_start_new_pipeline_distances.csv'),
              dependencies=('start_geometries', 'mip_graph', 'geography'), required=mip,
              settings=values('max_length_road', 'max_length_new_segment', 'no_road_multiplier',
                              'tolerance_distance'),
              code=('scripts/_2_create_random_locations.py', 'algorithm/methods_geographic.py')),
    ])
    return stages


def create_processing_tracker(config):
    return ProcessingTracker(Path(config['project_folder_path']) / 'processed_data', processing_stages(config),
                             configuration_path=config.get('_configuration_path'))


def require_usable_processed_data(config, extra_stages=()):
    return create_processing_tracker(config).check_usable(extra_stages=extra_stages)


def ensure_usable_processed_data(config, extra_stages=()):
    """Refresh stale processing groups for the exact algorithm configuration."""
    extra_stages = tuple(extra_stages)
    if set(extra_stages) & {'mip_graph', 'start_mip_distances'}:
        # A MIP invocation requires its matrices even if heuristic runs omit them.
        config = dict(config, create_mip_data=True)
    tracker = create_processing_tracker(config)
    status = tracker.assess(extra_stages=extra_stages, create=True, recover_invalid=True)
    if status['usable']:
        logger.info('Processed inputs match the current configuration; reuse verified data.')
        return status

    groups = ((INFRASTRUCTURE_STAGES, 'scripts._1_script_process_raw_data'),
              (START_STAGES, 'scripts._2_create_random_locations'))
    for stages, module_name in groups:
        outdated = set(status['required_stages']) & status['stage_issues'].keys() & set(stages)
        if outdated:
            logger.info('Automatically run %s for stages: %s', module_name, ', '.join(sorted(outdated)))
            for name in sorted(outdated):
                logger.info('Processing required: %s: %s', name, status['stage_issues'][name])
            runner = import_module(module_name)
            if module_name == 'scripts._1_script_process_raw_data':
                runner.main(config, extra_stages=extra_stages)
            else:
                runner.main(config)
            # Infrastructure regeneration can invalidate start-to-network distances.
            status = tracker.assess(extra_stages=extra_stages)

    if not (set(status['required_stages']) & status['stage_issues'].keys()) and not status['usable']:
        # Recover an interrupted run whose required stages all completed before
        # termination. Preserve its history and certify a fresh verification run.
        logger.info('All required artifacts are current; finalize recovered processing state.')
        with create_processing_tracker(config) as recovery:
            recovery.require_current(status['required_stages'])
    return tracker.check_usable(extra_stages=extra_stages)


def validate_pipeline_tables(graphs, nodes):
    """Validate the two files as a unit before certifying their generation."""
    import numpy as np
    if not {'graph', 'node_start', 'node_end', 'distance', 'line'}.issubset(graphs.columns):
        raise ProcessingDataError('Pipeline graph columns are incomplete.')
    if not {'longitude', 'latitude', 'graph', 'country', 'continent'}.issubset(nodes.columns):
        raise ProcessingDataError('Pipeline node columns are incomplete.')
    endpoints = set(graphs['node_start']).union(graphs['node_end'])
    if graphs.index.has_duplicates or nodes.index.has_duplicates or endpoints != set(nodes.index):
        raise ProcessingDataError('Pipeline edges and node identifiers do not match.')
    if ((not graphs.empty and (not np.isfinite(graphs['distance'].to_numpy(dtype=float)).all()
                              or (graphs['distance'] <= 0).any()))
            or not np.isfinite(nodes[['longitude', 'latitude']].to_numpy(dtype=float)).all()):
        raise ProcessingDataError('Pipeline coordinates or distances are invalid.')
    for column in ('node_start', 'node_end'):
        if not graphs.empty and (graphs[column].map(nodes['graph']) != graphs['graph']).any():
            raise ProcessingDataError('Pipeline endpoints belong to a different graph.')
