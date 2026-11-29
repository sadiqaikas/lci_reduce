# lci_reduce

`lci_reduce` is a ZIP-only Python application that creates a reduced openLCA JSON-LD database ZIP from an original JSON-LD database archive.

It does not use openLCA IPC, does not connect to openLCA, and does not edit databases in place.

## Workflow

Input:

- original openLCA JSON-LD database archive (`.zip` or `.zolca`)
- optional LCIA methods JSON-LD archive (`.zip` or `.zolca`) or folder
- tau
- LCIA indicator selection

Output:

- lite JSON-LD database ZIP
- `run_summary.json`
- `exchange_manifest.csv`
- `process_manifest.csv`
- `validation.json`
- `config.json`
- `warnings.csv`
- short PDF report

Additional sidecar workflow:

- `lcia_flow_priority.csv`
- `lcia_flow_priority_metadata.json`

Priority analyser workflow:

- input: existing `lcia_flow_priority.csv`
- optional input: `lcia_flow_priority_metadata.json`
- no original database ZIP required
- no failed mappings CSV required
- no lite database ZIP generated

## Reduction rule

For each process and each selected LCIA category, the tool computes characterised contributions:

`A[j, e] = exchange_amount(e) * CF[j, flow(e)]`

The tool splits signed contributions:

- `A_pos = max(A, 0)`
- `A_neg = max(-A, 0)`

It then runs the deterministic greedy tau-cover independently on `A_pos` and `A_neg`, retaining:

`selected = selected_pos OR selected_neg OR protected`

Only unselected elementary exchange objects may be removed from process exchange lists. Non-elementary exchanges, provider-linked exchanges, quantitative reference exchanges, and protected uncharacterised elementary exchanges are preserved.

## CLI

Inspect:

```bash
lci_reduce inspect \
  --database original_database.zip \
  --methods methods.zip
```

If the database archive already contains LCIA methods and categories, `inspect` reports that and you can leave `--methods` empty.
The loader accepts JSON-LD folders, JSON-LD `.zip` archives, JSON-LD `.zolca` wrappers, and native openLCA `.zolca` / Derby backup archives. Native openLCA archives are converted offline and read-only to temporary JSON-LD before reduction. SimaPro `.sip` packages are still not supported directly.

Create:

```bash
lci_reduce create \
  --database original_database.zip \
  --methods methods.zip \
  --output out_folder \
  --tau 0.95 \
  --method-selection all \
  --uncharacterised-policy keep \
  --strict-units true
```

Flow priority:

```bash
lci_reduce priority \
  --database original_database.zip \
  --methods methods.zip \
  --output out_folder \
  --method-selection all \
  --strict-units true
```

Priority analyser:

```bash
lci_reduce analyse-priority \
  --priority-csv lcia_flow_priority.csv \
  --metadata-json lcia_flow_priority_metadata.json \
  --top-n 20 \
  --select-flow-id flow-1,flow-2 \
  --select-flow-name "Sulfur dioxide" \
  --select-flow-name "Methane, fossil" \
  --output-ranked-csv ranked.csv \
  --output-summary-json priority_analysis_summary.json
```

If a flow name contains commas, prefer repeating `--select-flow-name` instead of placing several names into one comma-separated argument.

## Priority analyser mathematics

The analyser uses the compact priority CSV only.

The default compact priority CSV no longer writes `cf_status`.
`analyse-priority` still accepts older CSVs that include `cf_status`.

- `B_qf` is the sum of non-negative sign-split characterised contributions for all occurrences of source flow `f` in LCIA context `q`.
- `S_q = sum_f B_qf`.
- `A_qf = B_qf / S_q`.
- `max_local_share_f = max_q A_qf`.
- The peak witness is stored in split columns: `peak_process_*`, `peak_method_*`, `peak_category_*`, `peak_cf_context_kind`, `peak_cf_context_id`, and `peak_side`.
- `peak_cf_context_kind` is the human-facing witness classification: `exact`, `finite_cf`, or `regional_cf`.
- `peak_cf_context_id` is an opaque machine witness key for exact linkage within the run output; do not parse scientific meaning from its internal formatting.
- For a selected flow set `G`, the analyser does not claim exact grouped exposure from the compact CSV alone.
- Instead it reports the compact-screen bound:

`L_G = min(1, max_p sum_{f in G, p_f=p} u_f)`

`U_G = min(1, sum_f v_f + max(0, max_p sum_{f in G, p_f=p}(u_f-v_f)))`

where `u_f = max_local_share_f`, `p_f = (peak_process_id_f, peak_method_id_f, peak_category_id_f, peak_cf_context_id_f, peak_side_f)`, and `v_f = outside_peak_context_max_f`.

Interpret this as a conservative screen:

- high `max_local_share` marks a flow that can dominate at least one selected LCIA context
- `peak_tie_count` counts distinct contexts within the tie tolerance of the final maximum. The peak witness attains the actual computed maximum; lexicographic selection applies only to exactly equal shares.
- wide lower/upper intervals mean exact grouped exposure would require the full context-by-flow matrix

The priority workflow aggregates characterised exposure directly by LCIA context and flow.
Priority scoring applies no absolute or relative contribution cutoff: a context is active when its sign-split total `S_q > 0`, and every positive flow share is considered. `--tie-tolerance` (default `1e-12`) controls only peak-share ties; `--tolerance` remains a legacy alias. Characterised flows whose contributions are all zero retain empty peak fields and zero shares. Main tau-reduction tolerances are unchanged.

## GUI

The GUI uses the same backend as the CLI and now includes:

- a reduction tab for inspection and run execution
- a flow-priority tab for LCIA transfer-priority sidecars
- a single-process greedy-vs-exact diagnostic tab for selector validation
- a priority-analyser tab for compact priority CSV screening
- a reduction-curves tab for comparing completed runs across multiple tau values
- a CLI info tab with copy-ready commands and workflow guidance

```bash
lci_reduce-gui
```

When you select a database archive, the GUI checks whether the database already contains impact methods and shows a simple hint. If it does, you can use the `Use Database Methods` button and leave the optional methods input empty.

Shortcut (no console script needed):

```bash
python main.py
```

Package entrypoint:

```bash
python -m lci_reduce
```

## Greedy vs exact diagnostic

The greedy-vs-exact diagnostic is not a second reducer.

It reuses the normal sparse reducer semantics for one selected process:

- same JSON-LD parsing
- same LCIA category selection
- same unit conversion and CF resolution
- same sparse contribution details
- same positive and negative sparse cover models
- same final coverage verification with `retained_by_row`

The greedy branch uses the same `signed_tau_cover_sparse(...)` selector as the normal reducer.

The exact branch swaps only the per-sign selector step:

- solve the positive sparse cover model exactly
- solve the negative sparse cover model exactly
- union the exact selector masks
- apply protected-exchange retention afterward, exactly as the normal reducer does for export preservation

Protected exchanges are therefore a database-preservation policy, not part of the exact selector objective.

The diagnostic reports both selector counts and exported elementary-exchange counts. For `sign_mode=both`, exact selector dominance is only asserted per sign:

- exact positive selector count must not exceed greedy positive selector count
- exact negative selector count must not exceed greedy negative selector count

The diagnostic does not claim that the exact union selector count must always be less than or equal to the greedy union selector count under separate sign-wise optimisation.

An exact diagnostic clone is written only if the exact result is:

- solver-optimal where required
- certificate-valid for the solved sign models
- certificate-valid after protected exchanges are added for export

If exact verification fails, the tool writes no exact clone and records the failure explicitly in metadata and, when available, an exact-debug CSV.

## Mapping-repair evaluation

The **Mapping repair evaluation** GUI tab and `evaluate-repair` CLI command compare
three deterministic simulated repair orders: alphabetical, descending occurrence
count, and descending maximum local LCIA share. All use the same secondary order:
Unicode-casefolded flow name, compartment, subcompartment, reference unit, then
source flow ID. Outside-peak shares and peak-tie counts are not ranking criteria.

The evaluator reads the original JSON-LD ZIP, its priority CSV and metadata, and
the original external LCIA ZIP/folder when applicable. It restores the selected
LCIA categories, unit policy, CF-context limits and tie tolerance from metadata;
there is no independent assessment selector that could silently change the
experiment. It reuses the priority workflow's characterisation and signed sparse
coverage rows, without running tau-cover or rewriting a database.

```bash
lci_reduce evaluate-repair \
  --database original_database.zip \
  --priority-csv priority/lcia_flow_priority.csv \
  --metadata-json priority/lcia_flow_priority_metadata.json \
  --mode selected \
  --flow-ids-file unresolved.csv \
  --thresholds 0.90,0.95,0.99 \
  --output repair_evaluation \
  --verbose
```

The ID file accepts a CSV with a `flow_id` column or one ID per line in a text
file. Alternatively repeat `--flow-id UUID`. Duplicate IDs are removed and their
count is recorded. Unknown or non-elementary IDs fail explicitly. Add
`--methods methods.zip` (or a folder) only if the priority assessment used an
external LCIA source. Its hash must match.

Use `--mode full_inventory` without flow selectors for a controlled stress test.
This population includes **all elementary flows occurring in at least one source
process exchange (`occurrence_count > 0`)**, including uncharacterised and
zero-share flows. An exchange with amount zero still counts as an occurrence.
Unused elementary-flow definitions are reported separately in metadata and the
GUI, and are excluded from repair sequences and all repair-percentage denominators.
It is not an observed transfer failure. A missing priority row for an
occurring flow is an error, not an assumed zero. In selected mode, contributions
outside the supplied unresolved group remain preserved.

Current compatibility is explicit: priority schema 4, algorithm 3, generated by
`lci_reduce priority` or the Flow priority tab. Older sidecars with contribution
cutoffs, and the separate `lca_flowkit` metadata format, require regeneration.
The evaluator checks input hashes, selected methods/categories, policies,
occurrence counts and all replayed CSV fields. It does not silently treat two
characterisation engines as interchangeable. Native database backups are refused.
Duplicate source object identities are rejected explicitly rather than allowing
one object to overwrite another during indexing.

### Reference calculation and compact bounds

For every active process/method/category/CF-variant/sign context, repeated source
flow occurrences are aggregated into non-negative magnitudes `B[q,f]` and the
original total `S[q] = sum_f B[q,f]` remains fixed. A repair restores every original
contribution of one source flow. For the remaining unresolved group G:

```text
A[q,f] = B[q,f] / S[q]
E(G)   = max_q sum_{f in G} A[q,f]
C(G)   = 1 - E(G)
```

Every strictly positive context is included; no contribution cutoffs are added.
Contexts with complete loss remain present and have zero retained coverage.
Empty remaining groups have grouped-share bounds `[0,0]`. If the assessment has
no active contexts at all, reference coverage and threshold achievement are
reported as unavailable, with status `no_active_contexts`.

The compact CSV is evaluated independently using its stored maxima u, witnesses
p and outside-peak maxima v:

```text
L      = max_p sum_{f in G: p_f=p} u_f
U      = min(1, sum_{f in G} v_f + max(0, max_p sum_{f in G: p_f=p}(u_f-v_f)))
L_base = max_{f in G} u_f
U_base = min(1, sum_{f in G} u_f)
Coverage interval = [1-U, 1-L]
```

For valid exact summaries, `L_base <= L <= E <= U <= U_base`. The experiment
measures the intervals' practical width and certification delay, not whether
this theoretical dominance is novel evidence for the ranking. Maximum-share
ranking minimises the maximum-share-only upper bound by construction; ranking
comparisons therefore use independently calculated reference coverage.

### Numerical guarantees

Reference sums, fixed denominators, restoration and comparisons use Python
rational arithmetic over the existing engine's **resolved binary64 contribution
values**. Thus small positive resolved values are not dropped, and iterative
subtraction cannot accumulate cancellation error. This is not exact arithmetic
over the original decimal amounts, uncertain CFs or all physically possible
scenarios. Characterisation multiplication, conversion and context construction
retain the existing engine's semantics. Non-finite contributions fail explicitly.

Raw compact bounds use exact rational arithmetic over the supplied decimal CSV
values. Their discrepancies against the reference are retained, including tiny
ones; they are neither clipped away nor classified as exact using a tolerance.

Threshold certification uses a separate conservative enclosure derived without
consulting reference shares. Let `u_round = 2^-53`, let n be the audited total
elementary-occurrence count (an upper bound on additions in either a numerator or
denominator), and let `gamma = n*u_round/(1-n*u_round)`. For each stored share d:

```text
c   = 5e-15                         # relative error bound for .15g export
t   = 2^-1074 * (1+c)               # conservative subnormal division allowance
a   = (1-gamma)/(1+gamma) * (1-u_round) * (1-c)
b   = (1+gamma)/(1-gamma) * (1+u_round) * (1+c)
lo  = max(0, (d-t)/b)
hi  = min(1, (d+t)/a)
```

This encloses positive binary64 numerator/denominator summation, rounded
division and decimal export, under round-to-nearest arithmetic. The evaluator
requires `n*u_round < 1/16`. Lower witness enclosures and upper maximum/outside
enclosures are inserted into the grouped formulas; outside upper enclosures
can also be bounded by the maximum upper enclosure. Empty groups are handled
exactly. A threshold passes only when the conservative coverage lower bound is
at least the requested exact decimal threshold. It fails when the conservative
upper bound is below it; otherwise the result is inconclusive. No numerical
tolerance turns an almost-passing result into a certificate. A conservative
bound violation fails the run and records the offending values.

CSV numbers are formatted to 25 significant decimal digits. Threshold decisions
occur before formatting. Plots use floating-point display coordinates and are
descriptive; the machine-readable decisions are authoritative.

### Outputs and interpretation

- `mapping_repair_curve.csv`: every strategy and budget, including step zero and
  completion; reference exposure/coverage; raw compact and maximum-only bounds;
  conservative coverage bounds; interval widths; discrepancies; deterministic
  worst-context witnesses; and pass/fail/inconclusive threshold decisions.
- `mapping_repair_order.csv`: the source flow restored at each step, its identity,
  occurrences and maximum local share.
- `mapping_repair_thresholds.csv`: first repair count and percentage reaching each
  reference threshold, first counts certifying it using each bound, and extra
  repairs needed for compact certification. Already-satisfied thresholds use zero.
- `mapping_repair_metadata.json`: full initial group, assessment settings, input
  hashes, engine source hashes/version, numerical policy, validation, populations,
  runtime and status. Population fields include `repair_percentage_denominator`
  and the separate source-wide `unused_flow_ids` and `unused_flow_count`.
  `inventory_elementary_flow_count` still counts all elementary-flow definitions;
  it is not the repair-percentage denominator. Failed or cancelled runs record
  their reason here.
- `mapping_repair_coverage.png/.pdf`: reference coverage against repaired-flow
  percentage for all three orders, using step curves.
- `mapping_repair_bounds.png/.pdf`: raw compact versus maximum-only interval width
  for each strategy on shared vertical axes. Use `--no-plots` to omit figures.

Choose a new output folder for each run: existing output files are not overwritten.
The source ZIP and priority files are never modified. Output inside an external
methods folder is refused. GUI work runs in a background thread; cancellation is
cooperative at assessment/row checkpoints, and closing the app requests cancellation
before the worker is destroyed.

All strategies share one characterisation traversal. Context losses are constant
between the repair ranks of flows present in that context; range-maximum trees
combine those intervals into the reference curves. There is no dense database-wide
context-by-flow matrix or characterisation per repair step. Memory consists of
the existing process-local sparse assessment, priority aggregates and O(N) curve
state/output for N initially unresolved flows. Exact rational arithmetic costs
more than binary64 arithmetic; no large-database runtime claim is made.

The worst-context objective can plateau at zero until every still-unresolved
single-flow context is repaired. Such plateaus, ties, losing LCIA-informed orders,
wide bounds and inconclusive certificates are retained. Repair counts measure
flows restored, not time or cost. Coverage concerns characterised sign-split
magnitudes in the evaluated source contexts, not target mapping correctness,
elementary-flow completeness, net LCIA equivalence, or global sequence optimality.

## Development

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install ".[dev]"
```

If you want an editable install for development, upgrade `pip` first and then use:

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Run tests:

```bash
pytest
```

## Notes

- The tool is ZIP-only.
- The input archive is never modified.
- IDs and UUIDs are preserved.
- Unused flow objects may remain in the output.
- Unit handling is strict by default. Ambiguous or incompatible CF unit usage fails in strict mode.
- `priority` does not create a lite database ZIP.
- `analyse-priority` does not require the original database and does not rewrite any database.
