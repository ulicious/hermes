import os
import subprocess
import sys

from data_processing.configuration import (CONFIG_REFERENCE_KEYS, get_referenced_config_path,
                                           load_algorithm_configuration, validate_commodity_configuration)


# Defaults to the folder from which the workflow is started.
PROJECT_FOLDER = '/home/localadmin/Dokumente/Transportmodell' # os.getcwd()

# Select which workflow steps should run.
# Algorithm and export steps automatically refresh incompatible processing data.
# The two processing switches below are optional standalone entry points.
RUN_SETUP_PROJECT_FOLDER = False
RUN_PROCESS_RAW_DATA = True
RUN_CREATE_START_LOCATIONS = False
RUN_MAIN_ALGORITHM = False
RUN_EXPORT_INFRASTRUCTURE = False
RUN_MIP_OPTIMIZATION = False
RUN_PROCESS_PLOT_DATA = False
RUN_PLOT_RESULTS = False
RUN_ANALYZE_ALGORITHM_TRACKING = False

# Optional scenario mode for the main algorithm.
# Put alternative algorithm configuration YAML files in this folder.
# Each file is run for all locations and writes to results/<config filename>/.
# Batch mode replaces the default-config run; selected steps run per scenario.
RUN_ALGORITHM_CONFIG_BATCH = False
ALGORITHM_CONFIG_BATCH_FOLDER = os.path.join(PROJECT_FOLDER, 'runs_co2_paper')


WORKFLOW_STEPS = [
    (RUN_SETUP_PROJECT_FOLDER, 'scripts._0_setup_project_folder'),
    (RUN_PROCESS_RAW_DATA, 'scripts._1_script_process_raw_data'),
    (RUN_CREATE_START_LOCATIONS, 'scripts._2_create_random_locations'),
    (RUN_MAIN_ALGORITHM, 'scripts._3_main'),
    (RUN_EXPORT_INFRASTRUCTURE, 'scripts._3_export_infrastructure'),
    (RUN_MIP_OPTIMIZATION, 'scripts._4_mip_optimization'),
    (RUN_PROCESS_PLOT_DATA, 'scripts._5_process_plot_data'),
    (RUN_PLOT_RESULTS, 'scripts._6_plot_results'),
    (RUN_ANALYZE_ALGORITHM_TRACKING, 'scripts._7_analyze_algorithm_tracking'),
]


def run_step(module_name, extra_arguments=None, algorithm_config_path=None):
    path_repo = os.path.dirname(os.path.abspath(__file__))
    project_folder = os.path.abspath(PROJECT_FOLDER)
    command = [sys.executable, '-m', module_name, project_folder]
    environment = dict(os.environ, HERMES_PROJECT_FOLDER=project_folder)
    if algorithm_config_path is not None:
        config_path = os.path.abspath(os.path.join(project_folder, algorithm_config_path))
        command.extend(['--algorithm-config', config_path])
        # The shared loader gives environment variables priority over CLI paths.
        # Keep both aligned for subprocesses and helpers that reload settings.
        environment['HERMES_ALGORITHM_CONFIG'] = config_path
    if extra_arguments:
        command.extend(extra_arguments)
    print('')
    print('Start ' + module_name)
    print(' '.join(command))
    subprocess.run(command, check=True, cwd=path_repo, env=environment)


def get_algorithm_config_batch_files():
    batch_folder = os.path.abspath(os.path.join(PROJECT_FOLDER, ALGORITHM_CONFIG_BATCH_FOLDER))
    if not os.path.isdir(batch_folder):
        raise FileNotFoundError(
            'Algorithm configuration batch folder not found:\n'
            + batch_folder
        )

    config_files = []
    for filename in os.listdir(batch_folder):
        path_file = os.path.join(batch_folder, filename)
        if os.path.isfile(path_file) and filename.lower().endswith(('.yaml', '.yml')):
            config_files.append(path_file)

    config_files.sort(key=lambda path_file: os.path.basename(path_file).lower())
    if not config_files:
        raise FileNotFoundError(
            'No YAML configuration files found in:\n'
            + batch_folder
        )
    return config_files


def run_algorithm_config_batch(selected_steps=()):
    config_files = get_algorithm_config_batch_files()
    # Selecting batch mode always includes the main algorithm. Other enabled
    # steps retain their workflow order and use the same scenario configuration.
    requested = set(selected_steps) | {'scripts._3_main'}
    batch_steps = [module_name for _, module_name in WORKFLOW_STEPS
                   if module_name in requested and module_name != 'scripts._0_setup_project_folder']
    print('')
    print('Start algorithm configuration batch')
    print('Configuration folder: ' + ALGORITHM_CONFIG_BATCH_FOLDER)
    for config_path in config_files:
        print('')
        print('Run algorithm configuration: ' + os.path.basename(config_path))
        case_config = load_algorithm_configuration(PROJECT_FOLDER, config_path)
        validate_commodity_configuration(case_config)
        for config_key in CONFIG_REFERENCE_KEYS:
            print('  ' + config_key + ': ' + get_referenced_config_path(case_config, config_key))
        for module_name in batch_steps:
            run_step(module_name, algorithm_config_path=config_path)


def main():
    if not PROJECT_FOLDER:
        raise ValueError('Set PROJECT_FOLDER in _run_workflow.py before running the workflow.')

    selected_steps = [module_name for enabled, module_name in WORKFLOW_STEPS if enabled]
    if not selected_steps and not RUN_ALGORITHM_CONFIG_BATCH:
        print('No workflow steps selected. Set at least one RUN_* flag to True.')
        return

    if RUN_ALGORITHM_CONFIG_BATCH:
        # Project setup is a separate, explicitly selected bootstrap operation.
        # No default-configuration processing or algorithm run precedes a batch.
        if 'scripts._0_setup_project_folder' in selected_steps:
            run_step('scripts._0_setup_project_folder')
        run_algorithm_config_batch(selected_steps)
    else:
        # The default config is relevant only when executing a non-batch workflow.
        if 'scripts._3_main' in selected_steps:
            validate_commodity_configuration(load_algorithm_configuration(PROJECT_FOLDER))
        for module_name in selected_steps:
            run_step(module_name)

    print('')
    print('Selected HERMES workflow steps finished successfully.')


if __name__ == '__main__':
    main()
