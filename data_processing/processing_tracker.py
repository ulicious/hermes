"""Track successful artifacts and the exact input generations they depend on.

File existence is deliberately insufficient: only a completed stage with matching
input/output fingerprints can be reused. The JSON is replaced atomically before
any output is modified, so even SIGKILL leaves an unusable, running generation.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
import uuid


TRACKER_FILENAME = 'processing_tracker.json'
SCHEMA_VERSION = 2
logger = logging.getLogger(__name__)


class ProcessingDataError(RuntimeError):
    """Processed artifacts have no verified, compatible provenance."""


class InvalidProcessingTrackerError(ProcessingDataError):
    """The tracker cannot provide trustworthy generation records."""


@dataclass(frozen=True)
class StageSpec:
    name: str
    outputs: tuple
    dependencies: tuple = ()
    settings: object = None
    sources: tuple = ()
    code_files: tuple = ()
    required: bool = True
    selected_sources: tuple = ()


def _now():
    return datetime.now(timezone.utc).isoformat()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


@contextmanager
def _exclusive_lock(folder):
    """OS locks are released after a crash; the lock file itself is permanent."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.processing_tracker.lock').open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b'\0')
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ProcessingDataError('Another process is using the processing tracker.') from error
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ProcessingDataError('Data processing or validation is already running.') from error
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


class ProcessingTracker:
    def __init__(self, folder, stages, configuration_path=None):
        self.folder = Path(folder)
        self.path = self.folder / TRACKER_FILENAME
        self.specs = {stage.name: stage for stage in stages}
        self.run_id = None
        self._hash_cache = {}
        self.document = None
        self._lock = None
        self._initial_inputs = {}
        self.configuration_path = str(configuration_path) if configuration_path is not None else None
        for stage in self.specs.values():
            if not set(stage.dependencies).issubset(self.specs):
                raise ValueError('Unknown dependencies for ' + stage.name)
        self._ordered_stages()  # Reject cycles before creating or modifying a tracker.

    def _ordered_stages(self):
        ordered, visiting = [], set()

        def visit(name):
            if name in visiting:
                raise ValueError('Cyclic processing dependency: ' + name)
            if name in ordered:
                return
            visiting.add(name)
            for dependency in self.specs[name].dependencies:
                visit(dependency)
            visiting.remove(name)
            ordered.append(name)

        for name in self.specs:
            visit(name)
        return ordered

    def _load(self, create=False):
        if not self.path.exists():
            if not create:
                raise ProcessingDataError(
                    'Missing processing tracker: ' + str(self.path)
                    + '\nRun scripts._1_script_process_raw_data first. Existing files without '
                      'provenance must be regenerated once.')
            self.document = {'schema_version': SCHEMA_VERSION, 'usable': False,
                             'stages': {}, 'runs': [], 'issues': []}
            return
        try:
            self.document = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise InvalidProcessingTrackerError('Unreadable processing tracker: ' + str(self.path)) from error
        if (not isinstance(self.document, dict)
                or self.document.get('schema_version') not in (1, SCHEMA_VERSION)
                or not isinstance(self.document.get('stages'), dict)
                or not isinstance(self.document.get('runs'), list)
                or any(not isinstance(record, dict) for record in self.document['stages'].values())
                or any(not isinstance(run, dict) for run in self.document['runs'])):
            raise InvalidProcessingTrackerError('Invalid or unsupported processing tracker: ' + str(self.path))
        if self.document['schema_version'] == 1:
            # Retain verified generations while migrating the original status field.
            fields = {'stages', 'runs', 'issues', 'updated_at', 'active_run_id',
                      'checked_at', 'required_stages'}
            self.document = {key: value for key, value in self.document.items() if key in fields}
            self.document.update(schema_version=SCHEMA_VERSION, usable=False)
        for run in self.document['runs']:
            # Old run snapshots duplicate stage inputs and include routing-only
            # settings. Retain only the originating scenario path for reference.
            configuration = run.pop('configuration', None)
            if isinstance(configuration, dict):
                reference = configuration.get('configuration_file') or {}
                snapshot = configuration.get('effective_configuration') or {}
                path = (reference.get('path') if isinstance(reference, dict) else None)
                if path is None and isinstance(snapshot, dict):
                    path = snapshot.get('_configuration_path')
                if path is not None:
                    run.setdefault('configuration_path', str(path))

    def _save(self):
        self.document['updated_at'] = _now()
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.folder,
                                             prefix='.processing_tracker-', suffix='.tmp',
                                             delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(self.document, handle, indent=2, sort_keys=True, default=str)
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _file_fingerprint(self, path):
        before = path.stat()
        stamp = (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino)
        cache_key = (str(path.resolve()), stamp)
        if cache_key not in self._hash_cache:
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(block)
            after = path.stat()
            if stamp != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino):
                raise ProcessingDataError('File changed while being checked: ' + str(path))
            self._hash_cache[cache_key] = {'kind': 'file', 'size': before.st_size,
                                         'sha256': digest.hexdigest()}
        return self._hash_cache[cache_key]

    def _source_fingerprint(self, path):
        path = Path(path)
        if not path.exists():
            return {'kind': 'missing'}
        if path.is_file():
            return self._file_fingerprint(path)
        return {'kind': 'directory', 'files': {
            item.relative_to(path).as_posix(): self._file_fingerprint(item)
            for item in sorted(path.rglob('*')) if item.is_file()}}

    def _inputs(self, name):
        spec = self.specs[name]
        records = self.document['stages']
        selected = {}
        for path, fields in spec.selected_sources:
            import yaml
            path = Path(path)
            try:
                data = yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else {}
            except yaml.YAMLError as error:
                raise ProcessingDataError('Invalid input YAML: ' + str(path)) from error
            if data is not None and not isinstance(data, dict):
                raise ProcessingDataError('Expected an input YAML mapping: ' + str(path))
            values = {field: (data or {}).get(field) for field in fields}
            selected[str(path)] = {'fields': list(fields), 'values': values, 'sha256': _digest(values)}
        inputs = {
            'settings': spec.settings,
            'output_selectors': spec.outputs,
            'sources': {str(path): self._source_fingerprint(path) for path in spec.sources},
            'selected_sources': selected,
            'code': {str(path): self._source_fingerprint(path) for path in spec.code_files},
            'dependencies': {dependency: {
                'generation_id': records.get(dependency, {}).get('generation_id'),
                'run_id': records.get(dependency, {}).get('run_id'),
                'output_fingerprint': records.get(dependency, {}).get('output_fingerprint'),
            } for dependency in spec.dependencies},
        }
        # JSON round-tripping also normalizes tuples in settings and selectors.
        return json.loads(json.dumps(inputs, default=str))

    def _output_paths(self, name, require=True):
        paths = set()
        for selector in self.specs[name].outputs:
            if selector.endswith('/'):
                directory = self.folder / selector
                if require and not directory.is_dir():
                    raise ProcessingDataError('Missing output directory: ' + str(directory))
                if directory.is_dir():
                    paths.add(directory)
                    paths.update(item for item in directory.rglob('*') if item.is_file())
            elif any(character in selector for character in '*?['):
                paths.update(self.folder.glob(selector))
            else:
                path = self.folder / selector
                if require and not path.is_file():
                    raise ProcessingDataError('Missing output file: ' + str(path))
                if path.exists():
                    paths.add(path)
        return sorted(paths)

    def _outputs(self, name):
        result = {}
        for path in self._output_paths(name):
            key = path.relative_to(self.folder).as_posix()
            if path.is_dir():
                result[key + '/'] = {'kind': 'directory'}
            else:
                result[key] = self._file_fingerprint(path)
                if result[key]['size'] == 0:
                    raise ProcessingDataError('Empty output file: ' + str(path))
        return result

    def _issues(self, names=None):
        issues = {}
        ordered = self._ordered_stages()
        if names is not None:
            needed = set(names)
            for name in reversed(ordered):
                if name in needed:
                    needed.update(self.specs[name].dependencies)
            ordered = [name for name in ordered if name in needed]
        for name in ordered:
            record = self.document['stages'].get(name, {})
            if record.get('status') != 'complete':
                issues[name] = 'status=' + record.get('status', 'not_started')
            elif any(dependency in issues for dependency in self.specs[name].dependencies):
                issues[name] = 'a prerequisite is incomplete or outdated'
            else:
                try:
                    inputs = self._inputs(name)
                    if record.get('inputs') != inputs:
                        previous = record.get('inputs') or {}
                        changed = []
                        for section in ('sources', 'selected_sources', 'settings', 'code',
                                        'dependencies', 'output_selectors'):
                            before, after = previous.get(section, {}), inputs.get(section, {})
                            if isinstance(before, dict) and isinstance(after, dict):
                                changed.extend(section + ': ' + str(key) for key in set(before) | set(after)
                                               if before.get(key) != after.get(key))
                            elif before != after:
                                changed.append(section)
                        issues[name] = 'inputs changed (' + '; '.join(sorted(changed)) + ')'
                    elif record.get('outputs') != self._outputs(name):
                        issues[name] = 'output files changed, are missing or contain unexpected files'
                    elif (not record.get('generation_id')
                          or record.get('output_fingerprint') != _digest(record.get('outputs'))):
                        issues[name] = 'missing generation provenance'
                except (OSError, ProcessingDataError) as error:
                    issues[name] = str(error)
        return issues

    def required_stage_names(self, extra_stages=()):
        unknown = set(extra_stages) - self.specs.keys()
        if unknown:
            raise ValueError('Unknown processing stages: ' + ', '.join(sorted(unknown)))
        required = {name for name, spec in self.specs.items() if spec.required} | set(extra_stages)
        for name in reversed(self._ordered_stages()):
            if name in required:
                required.update(self.specs[name].dependencies)
        return required

    def _initialize_stages(self):
        for name, spec in self.specs.items():
            self.document['stages'].setdefault(name, {'status': 'not_started',
                'dependencies': list(spec.dependencies), 'expected_outputs': list(spec.outputs)})

    def _update_status(self, issues, extra_stages=()):
        for name, reason in issues.items():
            record = self.document['stages'].get(name)
            if record and record.get('status') == 'complete':
                record.update(status='stale', reason=reason)
        required = self.required_stage_names(extra_stages)
        self.document['stage_issues'] = issues
        self.document['required_stages'] = sorted(required)
        self.document['issues'] = [name + ': ' + issues[name] for name in sorted(required & issues.keys())]
        self.document['usable'] = not self.document['issues']
        self.document['checked_at'] = _now()

    def __enter__(self):
        self._lock = _exclusive_lock(self.folder)
        self._lock.__enter__()
        try:
            self._load(create=True)
            self._initialize_stages()
            for record in self.document['stages'].values():
                if record.get('status') == 'running':
                    record.update(status='interrupted', finished_at=_now())
            for run in self.document['runs']:
                if run.get('status') == 'running':
                    run.update(status='interrupted', finished_at=_now())
            issues = self._issues()
            self.run_id = uuid.uuid4().hex
            self.document['runs'].append({'run_id': self.run_id, 'started_at': _now(),
                                          'status': 'running', 'pid': os.getpid()})
            if self.configuration_path is not None:
                self.document['runs'][-1]['configuration_path'] = self.configuration_path
            self.document['active_run_id'] = self.run_id
            self._update_status(issues)
            self.document['usable'] = False
            self._save()
            # Readers may retain source data in memory across expensive stages.
            # Freeze their versions before returning control to any such reader.
            self._initial_inputs = {name: {key: value for key, value in self._inputs(name).items()
                                          if key != 'dependencies'} for name in self.specs}
            return self
        except BaseException as error:
            if self.run_id is not None:
                self.__exit__(type(error), error, error.__traceback__)
            else:
                self._lock.__exit__(None, None, None)
            raise

    def __exit__(self, error_type, error, traceback):
        try:
            run = self.document['runs'][-1]
            run.update(status='failed' if error_type else 'complete', finished_at=_now())
            if error_type:
                run['error'] = error_type.__name__ + ': ' + str(error)
            self.document.pop('active_run_id', None)
            self._update_status(self._issues())
            if error_type:
                self.document['usable'] = False
            self._save()
        finally:
            self.run_id = None
            self._lock.__exit__(error_type, error, traceback)

    def require_current(self, names):
        names = tuple(names)
        issues = self._issues(names)
        invalid = [name + ': ' + issues[name] for name in names if name in issues]
        if invalid:
            raise ProcessingDataError('Incompatible processed data:\n' + '\n'.join(invalid)
                                      + '\nReprocess the affected stages before using these data.')

    def stage(self, name):
        if self.run_id is None:
            raise RuntimeError('Open a ProcessingTracker context before running a stage.')
        return _Stage(self, name)

    def assess(self, extra_stages=(), create=False, recover_invalid=False):
        """Return current provenance issues without starting processing."""
        with _exclusive_lock(self.folder):
            try:
                self._load(create=create)
            except InvalidProcessingTrackerError:
                if not recover_invalid:
                    raise
                backup = self.path.with_name('processing_tracker.invalid-' + uuid.uuid4().hex + '.json')
                os.replace(self.path, backup)
                logger.warning('Invalid processing tracker preserved at %s; rebuild unverified data.', backup)
                self._load(create=True)
            self._initialize_stages()
            issues = self._issues()
            self._update_status(issues, extra_stages)
            if self.document.get('active_run_id'):
                self.document['issues'].append('A previous processing run did not finish.')
                self.document['usable'] = False
            if self.document['runs'] and self.document['runs'][-1].get('status') != 'complete':
                self.document['issues'].append('The last processing run did not complete successfully.')
                self.document['usable'] = False
            self._save()
            return self.document

    def check_usable(self, extra_stages=()):
        """Validate actual inputs/files; never trust the saved boolean alone."""
        document = self.assess(extra_stages=extra_stages)
        if not document['usable']:
            raise ProcessingDataError('Processed data are not usable:\n' + '\n'.join(document['issues']))
        return document


class _Stage:
    def __init__(self, tracker, name):
        self.tracker, self.name = tracker, name
        self.reused = False
        self.expected_files = []

    def __enter__(self):
        tracker = self.tracker
        spec = tracker.specs[self.name]
        inputs = tracker._inputs(self.name)
        if tracker._initial_inputs[self.name] != {key: value for key, value in inputs.items()
                                                 if key != 'dependencies'}:
            raise ProcessingDataError('Inputs changed after processing run started: ' + self.name
                                      + '. Restart processing to reload the source data.')
        tracker.require_current(spec.dependencies)
        self.reused = self.name not in tracker._issues((self.name,))
        if self.reused:
            tracker.document['stages'][self.name]['verified_in_run_id'] = tracker.run_id
            logger.info('Reuse verified processing stage: %s', self.name)
            return self

        # Invalidate every descendant before touching files, including optional ones.
        affected = {self.name}
        for name in tracker._ordered_stages():
            if set(tracker.specs[name].dependencies) & affected:
                affected.add(name)
                record = tracker.document['stages'].get(name)
                if record and record.get('status') != 'not_started':
                    record.update(status='stale', reason='prerequisite regenerated: ' + self.name)
        self.record = {'status': 'running', 'run_id': tracker.run_id,
                       'generation_id': uuid.uuid4().hex, 'started_at': _now(),
                       'inputs': tracker._inputs(self.name), 'dependencies': list(spec.dependencies),
                       'expected_outputs': list(spec.outputs)}
        # Preserve the full source-file version for audit, even when only some
        # YAML fields influence this stage (e.g. location validity vs efficiency).
        self.record['source_file_fingerprints'] = {
            str(path): tracker._source_fingerprint(path)
            for path, _ in spec.selected_sources}
        tracker.document['stages'][self.name] = self.record
        tracker.document['usable'] = False
        tracker._save()
        # Remove only this stage's registered files so stale matrices cannot survive
        # when the new network has fewer nodes or components than the old network.
        try:
            for path in tracker._output_paths(self.name, require=False):
                if path.is_file():
                    path.unlink()
            for selector in spec.outputs:
                if selector.endswith('/'):
                    (tracker.folder / selector).mkdir(parents=True, exist_ok=True)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        logger.info('Build processing stage: %s', self.name)
        return self

    def expect_files(self, paths):
        """Declare dynamic outputs, e.g. one HDF file per final pipeline node."""
        self.expected_files.extend(str(path) for path in paths)

    def __exit__(self, error_type, error, traceback):
        if self.reused:
            return False
        tracker = self.tracker
        try:
            if error_type:
                raise error
            tracker.require_current(tracker.specs[self.name].dependencies)
            if self.record['inputs'] != tracker._inputs(self.name):
                raise ProcessingDataError('Inputs changed during processing stage: ' + self.name)
            outputs = tracker._outputs(self.name)
            for expected in self.expected_files:
                if expected not in outputs:
                    raise ProcessingDataError('Processing did not produce expected output: ' + expected)
            self.record.update(status='complete', finished_at=_now(), outputs=outputs,
                               output_fingerprint=_digest(outputs), expected_files=self.expected_files,
                               verified_in_run_id=tracker.run_id)
            tracker._save()
        except BaseException as failure:
            self.record.update(status='failed', finished_at=_now(),
                               error=type(failure).__name__ + ': ' + str(failure))
            tracker.document['usable'] = False
            tracker._save()
            if error_type is None:
                raise
        return False
