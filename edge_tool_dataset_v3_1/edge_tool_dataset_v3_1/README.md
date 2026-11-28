# Edge Tool Dataset v3.1 (patch of v3, 2026-11-21)

**v3.1 is a surgical patch of v3, not a redesign.** It fixes the two defects found
in an independent read of v3 (see `V3_1_PATCH_2026-11-21.md` for the full audit
trail and samples): petcare `log_pet_weight` rendered weight as dollars, and
artfolio used business-document keywords, film genres and music-act artists,
with `build_portfolio`/`showcase_artwork` sharing an identical schema. It also
fixes the cruiseway clause "evaluate an onboard package the dining package".

Only 280 of 28,800 test records changed (petcare 40, artfolio 200 across 5 tools,
cruiseway 40); train and validation are byte-identical to v3, counts and splits
are unchanged (90 apps / 720 tools / 28,800 records), and `validate.py` passes
clean: 0 schema-invalid, 0 value-presence failures, 0 leakage, 0 banned phrases.
V3 is untouched. The patch is reproducible from `patch_v3_1.py` (seed 42031).


A synthetic dataset for **application-level hypernetwork-based tool calling on
resource-constrained edge devices**. It tests whether a hypernetwork can
generate useful LoRA adapter weights for a previously unseen application using
only that application's manifest — without fine-tuning on that application's
examples.

V3 is a **full redesign** of v2, not a patch. V2's 90 apps followed only ~4
operation-prefix patterns (search/get/create/update/cancel/compare/list CRUD)
with entity-noun substitution, including semantically inappropriate tools
(e.g. scheduling artwork, checking availability of a grade). In v3 every app
is designed as a coherent product with genuinely application-specific
capabilities: a flight app searches itineraries, calculates fare differences,
checks baggage allowances, detects disruptions and evaluates connection-time
risks; an airport-ops app assigns gates, tracks baggage belts, dispatches
ground services and monitors turnaround milestones; a media app extracts
chapters, generates subtitles, detects scene transitions and normalizes audio;
and so on across all 10 domains and 90 apps. V1, v2 and v2.1 are untouched;
v3 reuses only their app IDs, names, domains and split assignments.

## Contents

```
edge_tool_dataset_v3/
  manifests/<app_id>.json        90 application manifests (8 tools each)
  data/train.jsonl               19,200 examples (60 train apps)
  data/validation.jsonl           3,200 examples (10 validation apps)
  data/test.jsonl                 6,400 examples (20 test apps)
  metadata/application_catalog.json   design catalog per app (persona, purpose,
                                  entities, workflows, differs, capabilities,
                                  app-specific vs shared, test novelty)
  metadata/split_assignments.json
  metadata/dataset_summary.json
  metadata/validation_report.json     structural checks + semantic review log
  metadata/per_tool_example_counts.json
  metadata/capability_diversity_report.json
  metadata/manifest_similarity_report.json
  README.md
```

## Scale (exact)

| | Count |
|---|---|
| Applications | 90 (10 domains × 9; per domain 6 train / 1 validation / 2 test) |
| Tools | 720 (8 per app) |
| Examples | 28,800 total: 19,200 train / 3,200 validation / 6,400 test |
| Examples per tool | 40 (direct 10 / paraphrase 10 / argument_coverage 8 / optional_enum_default 6 / tool_disambiguation 6) |
| Examples per app | 320 |

Domains: Travel and Mobility; Productivity and Scheduling; File and Document
Management; E-commerce and Inventory Management; Personal Finance and Expense
Management; Communication, Contacts, and Customer Support; Developer Tools
and IT Operations; Smart Home and IoT; Education and Research; Media and
Content Management.

## Record format

```json
{
  "record_id": "skyroute_search_flight_itineraries_direct_0001",
  "app_id": "skyroute",
  "app_version": "1.0.0",
  "messages": [{"role": "user", "content": "Would you find flights from Denver to Boston on 2026-10-14 for two passengers?"}],
  "target": {"kind": "tool_call", "calls": [{"name": "search_flight_itineraries",
    "arguments": {"origin_city": "Denver", "destination_city": "Boston",
                  "departure_date": "2026-10-14", "passenger_count": 2}}]},
  "metadata": {"source_dataset": "claude_synthetic_v1", "synthetic": true,
               "quality_flags": ["example_type:direct"]}
}
```

Single-turn, single-tool only. The target tool name never appears in the
request. Every required argument value is present naturally in the request;
no invented arguments.

## Manifest format

`schema_version` "1.0", `app_id`, `app_family_id` (= `app_id`),
`app_version` "1.0.0", `name`, `description`, `domain`, `instructions`,
`tools[8]` — each with `tool_id`, `name`, `description`, `parameters`
(JSON Schema) and `execution` (`risk_level`, `requires_confirmation`,
`permission_scopes`, `timeout_seconds` 1–300).

Parameters are JSON Schema with 2–5 meaningful, domain-specific parameters
per tool, using enums, min/max, date/date-time, patterns, nested objects and
arrays of structured items, with correct required/optional and at least one
optional or enum per tool. Banned parameter names (never used):
`query`, `location`, `date` (bare), `max_results`, `sort_by`.

## Diversity (measured, see metadata/capability_diversity_report.json)

| Metric | V2 | V3 |
|---|---|---|
| Distinct operation-prefix profiles (first token of tool name) | ~4 | **152** |
| Distinct (verb, object) capabilities | — | **717** |
| Distinct capability combinations (full 8-tool sets) | — | **90** (every app unique) |
| Distinct exact parameter schemas | — | **592** |
| Distinct abstract parameter structures | — | **48** |
| Min genuinely app-specific tools per app (capability used by exactly one app) | — | **7 of 8** (target ≥4) |
| Min novel tools per test app (capability absent from all training manifests) | — | **7 of 8** (target ≥4) |
| Cross-app tool-description Jaccard | — | mean 0.069, p95 0.154, max 0.571 |
| Application capability-set Jaccard | — | mean 0.000, max 0.067 |
| Duplicate tool descriptions | — | 0 |

Counting method: operation-prefix profile = first token (verb) of each tool
name; capability = (verb, object) pair; app-specific = capability used by
exactly one app; novel vs training = capability absent from all 60 training
manifests. No test app copies a training app's 8-tool inventory or merely
renames its tools; validation apps contain tool combinations not present as
complete collections in training.

## Validation performed

Structural (`python3 validate.py` in the generator folder, seed 42): all
manifests valid, all 28,800 records valid, 28,800/28,800 schema-valid calls
(jsonschema), per-tool 40/40 for all 720 tools, per-category counts exact
(direct 7,200 / paraphrase 7,200 / argument_coverage 5,760 /
optional_enum_default 4,320 / tool_disambiguation 4,320), 0 duplicate IDs,
0 duplicate requests, 0 split leakage (no app in more than one split),
0 banned parameters, 0 banned phrases, 0 value-presence failures.

Semantic review (separate from structural; full log in
`metadata/validation_report.json` under `semantic_review`): 180 records read
across three stratified samples (seeds 7, 99, 123) covering all 10 domains,
all splits and all 5 example categories, plus full-dataset regex hunts for
each awkward phrase found. Defects found and fixed dataset-wide include:
939 near-identical report-description pairs rewritten; meta-instruction
filler frames removed; 37 bare-ID clause templates rewritten to natural
forms; a double-dollar rendering bug affecting 1,885 records (`$$279.98`);
non-PDF filenames fed to PDF tools; grammar defects in paraphrase and
disambiguation frames; dangling quantity/room/assignment clauses; a
value/clause noun doubling (`the Growth Fund fund`). Counts after each fix
were re-run to 0.

## Loading

```python
import json
with open("data/train.jsonl") as f:
    train = [json.loads(line) for line in f]
with open("manifests/skyroute.json") as f:
    manifest = json.load(f)
```

## Known limitations (honest)

- Requests are template-generated from natural template banks; phrasing
  regularity remains (finite template frames per category, finite entity
  pools). Template regularity is a caveat, not a claim of human-written text.
- 12 tool archetype families recur by design across domains, but each app's
  8 tools are distinct (verb, object) capabilities.
- Short tool descriptions (5–9 words) can share words across apps; the
  maximum cross-app description Jaccard (0.571) is reported honestly in
  `metadata/manifest_similarity_report.json` — the pair is two audio
  normalisation tools in different media apps, genuinely near-identical
  functions.
- Some values are synthetic extremes allowed by schema ranges (e.g.
  retention 2106 days, 240-minute lessons); all are schema-valid.
- Semantic review read 180 sampled records, not all 28,800; structural
  checks cover all records.

## Regeneration

Generator (seed 42) kept outside the zip in `~/workspace/edge_tool_dataset_v3/`:
`common.py` (parameter library + value rendering), `build.py` (generator),
`validate.py` (structural validation + diversity/similarity reports), and
per-domain design files `apps_<domain>.py` (persona, purpose, entities,
workflows, differs, 8 tools per app). Run `python3 build.py` then
`python3 validate.py` to regenerate and re-validate.
