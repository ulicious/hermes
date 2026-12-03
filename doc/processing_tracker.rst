############################
Processing data and provenance
############################

``processed_data/processing_tracker.json`` records the state of infrastructure
processing and start-location creation. Its ``usable`` flag is true only
after all required datasets have completed successfully and their recorded
inputs, prerequisite generations and output files still match. The heuristic,
infrastructure-export runner and MIP runner validate this information against
the active algorithm configuration before loading their input data. They run
the required processing scripts automatically and validate the results again.
They do not trust a saved true flag on its own.

Each processing stage records:

* A status: ``not_started``, ``running``, ``complete``, ``failed``,
  ``interrupted`` or ``stale``.
* Its run ID, a separate generation ID and start/finish times in UTC.
* The paths and SHA-256 fingerprints of the input files actually used,
  relevant algorithm settings and implementation files.
* Each prerequisite's generation ID, producing run ID and output fingerprint.
* An inventory of its output files, their sizes and SHA-256 fingerprints.
  Distance stages also declare every expected per-node or per-graph output.
* The exception when computation or final validation fails.

Only settings and file inputs relevant to each processing stage are stored in
its provenance record. The run history records the originating configuration
path for scenario identification, without copying or hashing the entire algorithm
configuration. Unrelated routing, solver, logging and plotting settings are not
stored as configuration snapshots. Existing run snapshots are removed on the
next tracker check while retaining their generation records and configuration
paths; this cleanup does not require recomputation.

Input filenames are part of the provenance: selecting another input file is
detected even if its contents happen to be identical. Relevant technology YAML
files retain their source fingerprints, and changes within them are detected.

Dependency groups
#################

The graph is defined centrally in ``data_processing/processing_plan.py`` and is
used by both the writers and the readers. The following table covers the
scientific inputs and derived datasets; plotting settings and worker counts
do not change the compatibility of the algorithm's numerical input data.

.. list-table::
   :header-rows: 1
   :widths: 23 38 39

   * - Stage / artifacts
     - File or prerequisite inputs
     - Relevant settings
   * - Geography: landmasses, coastlines, water availability
     - Extracted Natural Earth files and ``water.zip``
     - Minimal-example selection
   * - Gas/oil intermediate networks and extracted source workbooks
     - Configured pipeline ZIP, Natural Earth country/state geometry
     - Infrastructure bounds, destination selection, biggest-landmass selection,
       minimal example, gap distance, maximum existing pipeline route distance
   * - Gas/oil pipeline edges and node tables (one generation per pair)
     - The corresponding intermediate networks, Natural Earth country data
     - Effective connection-point spacing
   * - Gas/oil inner distances
     - The corresponding final pipeline edge/node generation
     - Memory mode and whether MIP matrices are needed
   * - Ports and coastline coordinates
     - Configured seaport file, geography generation, Natural Earth
     - Infrastructure bounds, destination and minimal example
   * - Shipping distance matrix
     - Port generation
     - The shipping-distance implementation
   * - Closest infrastructure and within-tolerance lists
     - Both final pipeline generations and ports
     - Tolerance distance
   * - Continent connections
     - Geography and both final pipeline generations
     - The continent-connection implementation
   * - Country-border nodes and k-best pipeline routes
     - Both final pipeline generations
     - Number of retained routes
   * - Infrastructure conversion costs and efficiencies
     - Pipeline/port generations, configured country and location tables,
       configured conversion YAML, Natural Earth
     - Available commodities and heat availability at pipelines and ports
   * - Start geometries / Voronoi cells
     - Natural Earth, country and location tables, the conversion YAML's
       ``cost_type`` fields used to decide whether a location is valid
     - Area/country/continent selection, spatial bounds, location count and
       placement, country/island coverage, Voronoi and minimal-example settings
   * - Start production/conversion costs
     - Start-geometry generation, country and location tables, conversion YAML
     - Commodities, Voronoi cost aggregation, hydrogen-quantity weighting,
       heat availability at start locations
   * - Global MIP graph, road/new-pipeline distances and shipping efficiencies
     - Pipelines, ports, geography, all inner-distance generations,
       infrastructure conversion generation, transportation and conversion YAMLs
     - Commodities, transport means, tolerance, maximum new-segment distance
       and distance multiplier
   * - Minimal MIP diagnostic case
     - Transportation and conversion YAMLs
     - Commodities and transport means; optional for the main workflow
   * - Start-to-infrastructure MIP distances
     - Start geometries, global MIP generation and geography
     - Road/new-segment limits, tolerance and distance multiplier

Start geometries are retained separately in
``processed_data/start_location_geometries.csv``. Cost updates use this verified
basis and write ``start_destination_combinations.csv`` in the project root.
Changing only conversion efficiencies therefore updates costs without moving
the origins. Changing the conversion ``cost_type`` fields, spatial selection
or raw location/country data also invalidates the geometric basis. For a YAML
field selection, the tracker records both the fields used for compatibility
and the full source-file fingerprint for historical provenance.

Pipeline topology and local gap checks
#####################################

Pipeline processing retains an immutable spatial index of the individual
original LineStrings and their globally distance-sorted gap candidates.
Intersecting sections first form their naturally connected networks. Subsequent
rounds compare the current networks, connect disjoint pairs within
``gap_distance``, and rebuild their spatial index until no pair can be merged.
Each network participates in at most one pair per round.

Before saving, a weighted routing graph checks the original gap candidates
again, in globally increasing gap order. If the existing route between the
original connection points exceeds ``max_pipeline_route_distance`` or does not
exist, the direct connection is added. Later checks use the updated graph, so
an earlier repair can make another candidate unnecessary. The default route
limit is 50000 metres. This limit describes the complete existing route, not
the additional distance compared with the direct gap. Direct gap candidates
remain limited by ``gap_distance``, which defaults to 20000 metres.

Both settings are tracked for gas and oil intermediate networks. Changing
either invalidates those networks and their dependent pipeline graphs,
distances and other derived data. Independent start geometry and cost stages
can still be reused when their own inputs are unchanged.

Reusing and resuming work
########################

Datasets need not all have the same run ID. A successful intermediate network
can be reused in a later run; derived datasets explicitly reference its exact
generation. This preserves a consistent lineage while avoiding expensive
recomputation. Rebuilding any stage gives it a new generation and invalidates
all of its descendants, even when output bytes happen to remain identical.

A stage is marked running and the overall flag is set false before its output
files are modified. Only a successful return, unchanged inputs and a complete
output inventory allow the stage to become complete. Exceptions, keyboard
interrupts, missing worker outputs and a process being killed cannot certify a
partial dataset. A subsequent run recognizes interrupted work and retains
successful prerequisites. Old files owned by a recomputed stage are removed,
so matrices belonging to removed nodes cannot survive a rebuild.

Source versions are frozen at the start of each processing run and checked
again before every stage. A source change while an earlier stage is running
requires restarting processing, even if the affected stage has not started yet.
This prevents early-loaded in-memory values from being certified against a
newer source file.

The tracker JSON is replaced atomically. An operating-system lock rejects
concurrent processing or validation; a crashed process releases its lock
automatically. Independent editing of raw or output files is detected at the
next check. The startup check is an input consistency check, not a continuous
filesystem monitor during an already running algorithm.

With ``use_low_storage: true``, cached inner distances are not required for the
heuristic. Enabling ``create_mip_data`` requires them and the MIP artifacts;
low-memory processing still writes every required MIP matrix by streaming rows.
A MIP invocation automatically requests its required matrices and graph even
when optional MIP preprocessing is disabled for heuristic runs.

First tracked run and subsequent configuration changes
######################################################

Existing outputs without a successful tracker record are unverified. Their
creation history cannot be reconstructed reliably from file dates or existence,
so the first algorithm start regenerates them once. After project setup, the
algorithm can be started on its own:

.. code-block:: python

   RUN_PROCESS_RAW_DATA = False
   RUN_CREATE_START_LOCATIONS = False
   RUN_MAIN_ALGORITHM = True

The startup coordinator calls infrastructure processing first when any required
infrastructure stage is missing, outdated or incomplete. It then reassesses
dependencies and calls start-location processing if needed. Both scripts receive
the exact active configuration, including scenario-specific configuration paths.
Valid stages are reused inside either script; no manual force-update or cost-only
switch is needed. Retired update switches in older project configurations are
ignored. Explicit processing runner switches remain available for standalone
preprocessing.

With ``RUN_ALGORITHM_CONFIG_BATCH``, this check uses each batch file separately.
No default-configuration processing or algorithm run precedes the batch. All
selected scenario steps receive that same configuration, and compatible
generations are shared between successive scenarios. See :doc:`advanced_usage`
for batch ordering and subprocess configuration selection.

For example, changing the conversion YAML refreshes infrastructure conversion
data and start costs without moving origins when their validity criteria are
unchanged. Changing a gas pipeline ZIP rebuilds its network and dependent
infrastructure. With MIP data enabled, this also refreshes start-to-network
connections. Changing only start-location settings calls only the start runner;
routing-only settings do not rebuild unrelated processing data.

Processing failures propagate and prevent the algorithm from loading its input
tables. The next invocation resumes valid checkpoints. If a tracker is corrupt
or unsupported, startup preserves it as ``processing_tracker.invalid-<id>.json``
and rebuilds unverified data. Original-schema trackers are migrated to the English
``usable`` field while retaining their generation records. Concurrent processing
is rejected rather than overwritten.

Checksums cover the actual file contents; checking large distance collections
can take additional I/O time.
