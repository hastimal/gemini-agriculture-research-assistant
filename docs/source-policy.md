# Trusted Agricultural Source Policy

## 1. Purpose

Agricultural management claims vary dramatically in reliability depending on whether they originate from peer-reviewed experiments and land-grant extension trials or from unverified gardening blogs and commercial marketing pages. **Gemini Agriculture Research Assistant** enforces an explicit, deterministic source hierarchy during query formulation, source normalization, claim verification, and citation ordering.

---

## 2. Source Priority Hierarchy

Sources are classified deterministically in `agriculture_research.retrieval.classify_agricultural_source` and ranked in the following priority order:

| Priority Tier | `SourceType` Enum | Category | Representative Institutions / Domains |
| :---: | :--- | :--- | :--- |
| **1** | `usda_ars` | USDA & USDA Agricultural Research Service | `ars.usda.gov`, `nrcs.usda.gov`, `nifa.usda.gov`, `nal.usda.gov`, `usda.gov` |
| **2** | `fao` | UN Food and Agriculture Organization | `fao.org` (e.g., FAO Irrigation & Drainage Papers) |
| **3** | `government_agency` | State & National Agricultural / Resource Agencies | `cdfa.ca.gov`, `fdacs.gov`, `texasagriculture.gov`, `usgs.gov`, `epa.gov` |
| **4** | `land_grant_extension` | Land-Grant Universities & Cooperative Extension | `ucanr.edu`, `ifas.ufl.edu`, `cornell.edu`, `purdue.edu`, `tamu.edu`, `extension.org`, `.edu` extension bulletins |
| **5** | `weather_climate_agency` | NOAA & Authoritative Weather / Climate Agencies | `noaa.gov`, `drought.gov`, `weather.gov`, `droughtmonitor.unl.edu`, `cimis.water.ca.gov`, `wmo.int` |
| **6** | `peer_reviewed` | Peer-Reviewed Agricultural Research | *Agricultural Water Management*, *HortScience*, *Agronomy Journal*, `sciencedirect.com`, `springer.com`, `ashs.org`, `wiley.com` |
| **7** | `research_institution` | Reputable Agricultural Research Institutions | CGIAR centers (`cgiar.org`, `cimmyt.org`, `irri.org`, `worldveg.org`), `wur.nl`, `csiro.au`, `inrae.fr` |
| **8** | `other_web` | General / Unclassified Web Sources | Commercial blogs, forums, unverified websites |

---

## 3. Recorded Provenance Metadata

Every normalized `SourceRecord` records:

- **`source_id`**: Deterministic reference (`SRC1`, `SRC2`, ...) ordered by `authority_tier`.
- **`title`**: Verified document or web page title from retrieval metadata.
- **`canonical_url`**: Normalized URL with tracking parameters (`utm_*`, `fbclid`, `gclid`) stripped while preserving meaningful document query identifiers.
- **`raw_urls`**: Every raw URL consolidated into this source record.
- **`publisher`**: Resolved institutional publisher name.
- **`source_type` & `authority_tier`**: Classification under the 8-level hierarchy above.
- **`publication_date`**: Publication or update date when present (`None` when unavailable—never fabricated).
- **`retrieval_date`**: ISO-8601 date of retrieval.
- **`geographic_scope`**: Agro-climatic or regional scope of the guidance.
- **`crop_applicability`**: Crops addressed by the source.
- **`supporting_snippets`**: Grounded text segments mapped from `grounding_supports`.
- **`grounding_metadata`**: Query provenance and chunk indices.
- **`duplicate_count`**: Number of repeated search hits or print/PDF mirrors merged into the canonical source.

---

## 4. Anti-Fabrication & Verification Rules

1. **Zero Fabricated Citations:** In live mode, `extract_grounding_metadata_safely` creates `SourceRecord` instances **exclusively** from real URIs returned in `grounding_metadata.grounding_chunks`. If a model response contains no grounding chunks, zero sources are emitted and claims remain `UNKNOWN`.
2. **Tier-8 Gatekeeping:** Claims backed solely by Tier 8 (`other_web`) sources cannot achieve `SUPPORTED` status and are never promoted to established findings (`allow_as_established_finding=False`).
3. **Deduplication Transparency:** When multiple sub-queries retrieve the same bulletin or a mirror print URL sharing the same normalized `(publisher, title)`, `aggregate_evidence` consolidates them into a single `SourceRecord` and increments `duplicate_count` so repeated citations never masquerade as independent replication.
