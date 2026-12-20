# Recorded provider responses

Trimmed responses of real requests to api.openalex.org and api.semanticscholar.org, sent without an API key or
contact details for well-known public papers (OpenAlex work W2741809807, arXiv 1706.03762) and a generic phrase.
Abstracts are cut to their first twelve words and author lists to three names; everything else is as received.
The tests parse them offline; nothing in the test suite contacts a provider.

| File | Request |
| --- | --- |
| `openalex_citing_works.json` | `GET /works?filter=cites:W2741809807&sort=publication_date:desc&per-page=5&select=...` |
| `openalex_semantic_search.json` | `GET /works?search.semantic=robot motion planning under uncertainty&per-page=5&select=...` |
| `openalex_related_works.json` | `GET /works?filter=related_to:W2741809807&per-page=10&select=...` |
| `semantic_scholar_recommendations.json` | `POST /recommendations/v1/papers/?limit=5&fields=...` with two positive arXiv/DOI ids and one negative |
