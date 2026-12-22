-- At least one row for every table of schema version 1, with nearly every column filled. All of it is invented.
-- tests/test_schema_migrations.py migrates a version-1 database that holds these rows. Never edit this file:
-- like version 1 itself, it is frozen. The values stand in the order of the columns in version_1.sql.

INSERT INTO papers VALUES ('p_1', 'A first invented paper', 'a first invented paper', '[]', 'abstract', '2026-11-20',
    '2026-11-20', 'source version', 'origin route', '2026-11-20T08:00:00Z', 'screened_out', '2026-11-20T08:00:00Z',
    'article', 'work type provider', 'en', 'language provider');
INSERT INTO papers VALUES ('p_2', 'A second invented paper', 'a second invented paper', '[]', 'abstract',
    '2026-11-20', '2026-11-20', 'source version', 'origin route', '2026-11-20T08:00:00Z', 'screened_out',
    '2026-11-20T08:00:00Z', 'preprint', 'work type provider', 'en', 'language provider');
INSERT INTO paper_aliases VALUES ('provider', 'paper_aliases_1', 'p_1', 'asserted by route', '2026-11-20T08:00:00Z',
    'own');
INSERT INTO paper_discoveries VALUES ('p_1', 'route', '2026-11-20T08:00:00Z', 'announcement kind', '2026-11-20', 1);
INSERT INTO paper_citation_counts VALUES ('p_1', 'counted by', 1, 'reported route', '2026-11-20T08:00:00Z');
INSERT INTO paper_editions VALUES ('e_1', 'p_1', 'arxiv:1v1', 'version label', 1, 'title', '[]', 'abstract',
    '2026-11-20', 'announcement kind', 'first seen route', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z', '[]',
    '2026-11-20T08:00:00Z');
INSERT INTO paper_editions VALUES ('e_2', 'p_2', 'arxiv:2v1', 'version label', 1, 'title', '[]', 'abstract',
    '2026-11-20', 'announcement kind', 'first seen route', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z', '[]',
    '2026-11-20T08:00:00Z');
INSERT INTO paper_withdrawals VALUES ('p_1', 'withdrawn', 'reported by route', 'evidence', '2026-11-20T08:00:00Z',
    '2026-11-20');
INSERT INTO paper_possible_matches VALUES ('p_1', 'p_2', 'match reason', '{}', '2026-11-20T08:00:00Z', 'unresolved');
INSERT INTO topics VALUES ('topics_1', 'topic key', 'active', 0.5, '2026-11-20', 1, NULL, '2026-11-20T08:00:00Z',
    '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO topic_revisions VALUES ('topics_1', 1, 'question', '[]', '[]', '[]', '00000000', 'change note',
    '2026-11-20T08:00:00Z', 'created by');
INSERT INTO topic_queries VALUES ('topic_queries_1', 'topics_1', 'phrase', 'operator', 'proposed',
    'suggestion reason', 'p_1', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z', 'decided by');
INSERT INTO topic_seed_papers VALUES ('topics_1', 'identifier', '2026-11-20T08:00:00Z', 'added by');
INSERT INTO paper_seed_memberships VALUES ('p_1', 'seed source', 'seed item key', 'seed collection key',
    '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO seed_items VALUES ('zotero', 'seed item key', 'p_1', 'item type', 1, 'title', '[]', 'abstract', 1, '[]',
    'title_and_abstract', '00000000', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO jobs VALUES ('j_1', 'job key', 'review_paper', 'p_1', 'input version',
    '{"text_kind": "abstract", "reading_generation": "initial"}', 1, 0.5, 0.5, '2026-11-20T08:00:00Z', 'queued', 1, 1,
    '2026-11-20T08:00:00Z', 'lease token', '2026-11-20T08:00:00Z', 'last error component', 'last error',
    '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO model_batches VALUES ('model_batches_1', 'model name', 'submitting', 'provider batch', 1,
    '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z',
    '2026-11-20T08:00:00Z', 0.5, 'note');
INSERT INTO batch_requests VALUES ('batch_requests_1', 'j_1', '00000000', 1, 'model name', 'role name', '{}', 0.5,
    'pending', 'model_batches_1', '{}', 'error message', 0.5, '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z',
    '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO edition_source_texts VALUES ('e_1', 'p_1', 'acquired', 'text route', 'source file name', '00000000',
    'content type', 1, 'pending', 'extracted text file name', '00000000', '00000000', 1, 'extractor image', 1,
    'last error', '2026-11-20T08:00:00Z', 1, '2026-11-20T08:00:00Z');
INSERT INTO text_embeddings VALUES ('embedding model identity', '00000000', 1, x'0001', '2026-11-20T08:00:00Z');
INSERT INTO candidate_topic_scores VALUES ('p_1', 'topics_1', 'e_1', 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
    'fusion', '2026-11-20T08:00:00Z', '[]', '[]', 1, '00000000', '00000000', '2026-11-20T08:00:00Z');
INSERT INTO paper_promotions VALUES ('p_1', 'new_release', 'topics_1', 'topics_1', 0.5, 0.5, 1, 1,
    '2026-11-20T08:00:00Z', 'fusion', '{}');
INSERT INTO paper_feedback VALUES (1, 'p_1', 'topics_1', 'relevant', 'note', 'given by', '2026-11-20T08:00:00Z');
INSERT INTO topic_fusion_fits VALUES ('topics_1', '00000000', 'learned', 'decision reason', '[]', 1, 1, 1, 0.5, 0.5,
    '2026-11-20T08:00:00Z');
INSERT INTO paper_promotion_exclusions VALUES ('p_1', 'kind', 'reason', 'p_1', '2026-11-20T08:00:00Z');
INSERT INTO abstract_triage_ratings VALUES ('p_1', 'topics_1', '00000000', 'prompt version', 1, 'reason',
    'model name', 'model identity', 'job', '2026-11-20T08:00:00Z', 1, '2026-11-20T08:00:00Z');
INSERT INTO abstract_triage_shortlist VALUES ('topics_1', 'p_1', 'top', 1, '00000000', '2026-11-20T08:00:00Z',
    '2026-11-20T08:00:00Z');
INSERT INTO abstract_triage_topic_runs VALUES ('topics_1', '2026-11-20T08:00:00Z', 1, 1, 1, 1, 1, 1, 1,
    '2026-11-20T08:00:00Z');
INSERT INTO title_only_notes VALUES ('p_1', 'topics_1', 'no_text_to_read', 0.5, 1, 1, 1, '{}',
    '2026-11-20T08:00:00Z');
INSERT INTO reviews VALUES ('r_1', 'p_1', 'e_1', 'j_1', 'review input key', '00000000', 'reading generation',
    'full_text', '{"method": {}}', '{}', 'role name', 'prompt version', 'model identity', 'backend build',
    '2026-11-20T08:00:00Z');
INSERT INTO reviews VALUES ('r_2', 'p_2', 'e_2', 'j_1', 'review input key', '00000000', 'reading generation',
    'full_text', '{"method": {}}', '{}', 'role name', 'prompt version', 'model identity', 'backend build',
    '2026-11-20T08:00:00Z');
INSERT INTO review_stage_results VALUES ('p_1', 'review input key', '00000000', 'stage key', 'prompt version',
    'role name', '{}', 'model identity', 'backend build', 'job', '2026-11-20T08:00:00Z');
INSERT INTO review_evidence_passages VALUES ('r_1', 'review_evidence_passages_1', 1, 'section title', 'passage text');
INSERT INTO review_topic_assessments VALUES ('r_1', 'topics_1', '00000000', '00000000', 1, 1, 'priority_0_to_100',
    '{}', 'role name', 'prompt version', '2026-11-20T08:00:00Z');
INSERT INTO comparisons VALUES ('comparisons_1', 'comparison key', 'topics_1', '00000000', 'r_1', 'r_2', '{}',
    'role name', 'prompt version', 'model identity', 'backend build', '2026-11-20T08:00:00Z');
INSERT INTO source_checkpoints VALUES ('search key', 'source name', 'topics_1', '{}', 'cursor', 'active',
    'stop reason', 1, 1, '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO discovery_route_runs VALUES ('coverage key', 'route family', 'topics_1', 'query', '2026-11-20T08:00:00Z',
    1, 1, 'ran', 'stop reason', '{}', '2026-11-20T08:00:00Z');
INSERT INTO outbound_requests VALUES ('outbound_requests_1', 'provider name', 'operation', 1, 'method', 'host',
    'path', '{}', 'request body', 'outcome', 1, 1, 'error message', '2026-11-20T08:00:00Z', 0.5, 0.5, 0.5);
INSERT INTO provider_request_budgets VALUES ('provider name', '2026-11-20', 1, 0.5);
INSERT INTO provider_operation_spacing VALUES ('provider name', 'operation', 0.5);
INSERT INTO provider_cost_spending VALUES ('provider name', '2026-11-20', 'cost pool', 0.5);
INSERT INTO citation_edges VALUES ('p_1', 'cited scheme', 'cited value', 'p_2', 'provenance', 'citation context',
    '2026-11-20T08:00:00Z');
INSERT INTO bibliography_identifiers VALUES ('p_1', 'identifier scheme', 'identifier value', 'passage',
    'entry excerpt', 'pending', 'p_1', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO reference_fetches VALUES ('p_1', 'r_1', 1, 'fetched', 'openalex work', 1, 1, 1, 1, 'last error',
    '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO reference_list_fetches VALUES ('p_1', 'openalex work', 'fetched', 1, 1, '2026-11-20T08:00:00Z');
INSERT INTO core_reference_parents VALUES ('topics_1', 'p_1', 'candidate', 1, '2026-11-20T08:00:00Z');
INSERT INTO core_reference_lookups VALUES ('core_reference_lookups_1', 'topics_1', 1, '2026-11-20T08:00:00Z');
INSERT INTO reference_selection_runs VALUES ('r_1', 'p_1', 'job', 1, 1, '{}', 'role name', 'prompt version',
    'model identity', 'backend build', '2026-11-20T08:00:00Z');
INSERT INTO reference_selections VALUES ('r_1', 'p_2', 'p_1', 1, 'role in parent', 1, 'explanation', 'admitted',
    'skip reason', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO research_branches VALUES ('branch key', 'topics_1', 'query', '2026-11-20', '2026-11-20', 'result order',
    'r_1', 'gap statement', 'requested', 1, 1, '[]', 'stop reason', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO model_calls VALUES ('model_calls_1', 'role name', 'prompt version', 'job', 'model name', 'backend', 1,
    'model identity', 'requested model', 'backend build', '2026-11-20T08:00:00Z', 0.5, 'outcome', 1, 1, 1, 1, 0.5,
    'refusal category', 1, 'fallback category', 1, 0.5, 0.5, 1, 1, 'error message', 'batch request', 'answer text');
INSERT INTO hosted_call_reservations VALUES ('hosted_call_reservations_1', 'model name', 'role name', 'job',
    '2026-11-20T08:00:00Z', 0.5, 'running', 'process token', 'note');
INSERT INTO inference_reservations VALUES ('reservation name', 'purpose', '2026-11-20T08:00:00Z',
    '2026-11-20T08:00:00Z');
INSERT INTO service_state VALUES ('service', '2026-11-20T08:00:00Z', 1, 'last error', '2026-11-20T08:00:00Z',
    '2026-11-20T08:00:00Z');
INSERT INTO reports VALUES ('2026-11-20', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z', 1, 'writing', 'output path',
    '{}', 'model', '[]', 'fallback reason', '00000000', x'0001', '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z');
INSERT INTO report_items VALUES ('2026-11-20', 1, 'p_1', 'r_1', 'new_release', 1, 'topics_1', 'r_1', '2026-11-20',
    '[]');
INSERT INTO activity_log VALUES ('activity_log_1', 'parent activity', 'component', 'step', '{}', 1, 'process token',
    '2026-11-20T08:00:00Z', '2026-11-20T08:00:00Z', 'outcome', 'note');
INSERT INTO applied_operator_requests VALUES ('request uid', 'kind', 'requested by', 'result message',
    '2026-11-20T08:00:00Z');
INSERT INTO ranking_evaluation_runs VALUES ('ranking_evaluation_runs_1', '2026-11-20T08:00:00Z', 'label source',
    'label source detail', 'embedder identity', 'settings fingerprint', '[]', 0.5, 1, '{}');
INSERT INTO ranking_evaluation_scores VALUES ('ranking_evaluation_runs_1', 'configuration name', 'metric name', 0.5);
