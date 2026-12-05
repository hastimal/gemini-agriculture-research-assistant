"""Deterministic offline demo fixtures and preset scenarios requiring zero API credentials."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from agriculture_research.models import (
    AgriculturalContext,
    ClaimCategory,
    ResearchClaim,
    SearchQuery,
    SourceRecord,
    SourceType,
)
from agriculture_research.retrieval import (
    QueryRetrievalOutcome,
    RawGroundingSupport,
    RawRetrievedFinding,
)

PRIMARY_DEMO_QUESTION = (
    "What does current research say about irrigation strategies for drought-stressed tomatoes "
    "grown in clay soil, and what additional local information is needed before "
    "applying the findings?"
)


@dataclass(frozen=True)
class DemoScenarioPreset:
    """Preset scenario surfaced in the Streamlit Crop Research Journey example loader."""

    key: str
    title: str
    question: str
    crop: str
    location: str
    soil_type: str
    growth_stage: str
    climate: str
    management_objective: str
    constraints: str


DEMO_PRESETS: tuple[DemoScenarioPreset, ...] = (
    DemoScenarioPreset(
        key="tomato_clay_drought",
        title="Primary Demo: Drought-Stressed Tomatoes in Clay Soil",
        question=PRIMARY_DEMO_QUESTION,
        crop="tomato",
        location="",
        soil_type="clay",
        growth_stage="",
        climate="drought / limited water availability",
        management_objective="evaluate evidence-grounded irrigation strategies",
        constraints="water supply limitation / drought stress",
    ),
    DemoScenarioPreset(
        key="tomato_california_drip",
        title="Processing Tomatoes — Clay Loam Deficit Drip (Central Valley, CA)",
        question=(
            "How does regulated deficit drip irrigation during fruit ripening affect yield and "
            "soluble solids in processing tomatoes on clay loam soil in California?"
        ),
        crop="tomato",
        location="Central Valley, California",
        soil_type="clay loam",
        growth_stage="fruit ripening / maturation",
        climate="semi-arid Mediterranean drought",
        management_objective="balance water conservation and fruit quality without severe yield "
        "loss",
        constraints="subsurface drip irrigation, limited seasonal water allocation",
    ),
    DemoScenarioPreset(
        key="pepper_clay_flowering",
        title="Bell Peppers — Heat & Drought Stress at Flowering on Heavy Clay",
        question=(
            "What does extension research recommend for managing soil moisture and preventing "
            "blossom drop in drought-stressed bell peppers grown in heavy clay soil?"
        ),
        crop="pepper",
        location="",
        soil_type="heavy clay",
        growth_stage="flowering / bloom",
        climate="drought and heat stress",
        management_objective="prevent flower abortion while avoiding clay waterlogging",
        constraints="limited irrigation water",
    ),
)


class DemoFixtureRetrievalBackend:
    """Deterministic offline retrieval backend modeling authoritative agricultural search
    results.
    """

    async def retrieve_for_query(
        self,
        query: SearchQuery,
        context: AgriculturalContext,
    ) -> QueryRetrievalOutcome:
        retrieval_today = date.today().isoformat()
        crop_name = (context.crop or "tomato").lower()
        q_lower = query.query.lower()

        if query.query_id == "SQ1" or "deficit" in q_lower or "strategies" in q_lower:
            src_fao = SourceRecord(
                source_id=f"{query.query_id}_S1",
                title="FAO Crop Water Information: Tomato (Solanum lycopersicum) — "
                "Irrigation & Drainage",
                canonical_url="https://fao.org/land-water/databases-and-software/crop-information/tomato/en",
                raw_urls=[
                    "https://www.fao.org/land-water/databases-and-software/crop-information/tomato/en/?utm_source=demo"
                ],
                publisher="Food and Agriculture Organization of the United Nations (FAO)",
                source_type=SourceType.FAO,
                authority_tier=2,
                publication_date="2021-06-15",
                retrieval_date=retrieval_today,
                geographic_scope="Global",
                crop_applicability=["tomato", "vegetables"],
                supporting_snippets=[
                    "Tomato flowering and fruit set are the most sensitive phenological "
                    "stages to soil water deficits; regulated deficit irrigation is "
                    "safest when restricted to late fruit ripening."
                ],
                grounding_metadata={"fixture_mode": True, "query_id": query.query_id},
            )
            src_usda = SourceRecord(
                source_id=f"{query.query_id}_S2",
                title="USDA-ARS Water Management Research: Subsurface Drip and Deficit "
                "Irrigation in Tomatoes",
                canonical_url="https://ars.usda.gov/research/programs-projects/water-management-tomato",
                raw_urls=[
                    "https://www.ars.usda.gov/research/programs-projects/water-management-tomato/"
                ],
                publisher="USDA Agricultural Research Service (ARS)",
                source_type=SourceType.USDA_ARS,
                authority_tier=1,
                publication_date="2023-04-10",
                retrieval_date=retrieval_today,
                geographic_scope="United States",
                crop_applicability=["tomato"],
                supporting_snippets=[
                    "Drip and subsurface drip irrigation deliver water directly to the "
                    "active root zone, improving crop water productivity under drought "
                    "compared with overhead or furrow systems."
                ],
                grounding_metadata={"fixture_mode": True, "query_id": query.query_id},
            )
            src_journal = SourceRecord(
                source_id=f"{query.query_id}_S3",
                title="Yield vs. Fruit Quality Trade-offs Under Regulated Deficit "
                "Irrigation in Tomato (Agricultural Water Management)",
                canonical_url="https://sciencedirect.com/science/article/pii/S0378377422004128",
                raw_urls=["https://www.sciencedirect.com/science/article/pii/S0378377422004128"],
                publisher="Agricultural Water Management (Peer-Reviewed Journal)",
                source_type=SourceType.PEER_REVIEWED,
                authority_tier=6,
                publication_date="2022-11-01",
                retrieval_date=retrieval_today,
                geographic_scope="Semi-arid & Mediterranean trial synthesis",
                crop_applicability=["tomato"],
                supporting_snippets=[
                    "Moderate regulated deficit irrigation (70–80% ETc) post-fruit-set "
                    "improves water-use efficiency and soluble solids (Brix) in "
                    "processing tomatoes, whereas severe or full-season deficit (<=50% "
                    "ETc) reduces marketable fresh-market fruit weight by 15–35%."
                ],
                grounding_metadata={"fixture_mode": True, "query_id": query.query_id},
            )
            findings = [
                RawRetrievedFinding(
                    extracted_fact=(
                        "Targeted drip or subsurface drip irrigation delivers water "
                        "directly to the "
                        "active tomato root zone, reducing soil evaporation and improving "
                        "water-use "
                        "efficiency under drought conditions compared with furrow or "
                        "overhead irrigation"
                    ),
                    direct_snippet=src_usda.supporting_snippets[0],
                    model_interpretation=(
                        "Low-volume localized delivery aligns well with water-limited "
                        "management when "
                        "emitter spacing matches clay lateral wetting patterns."
                    ),
                    source_url=src_usda.canonical_url,
                    source_title=src_usda.title,
                    publisher_hint=src_usda.publisher,
                    publication_date=src_usda.publication_date,
                    geographic_scope=src_usda.geographic_scope,
                    crop_applicability=["tomato", crop_name],
                    crop_stage_relevance="All post-establishment stages",
                    stance="supports",
                    topic_tags=["drip_efficiency"],
                ),
                RawRetrievedFinding(
                    extracted_fact=(
                        "Moderate regulated deficit irrigation (approximately 70–80% ETc) applied "
                        "during late fruit sizing and ripening increases water-use efficiency and "
                        "fruit soluble solids (Brix) in processing tomatoes with minimal yield loss"
                    ),
                    direct_snippet=src_journal.supporting_snippets[0],
                    model_interpretation=(
                        "Outcome depends strongly on cultivar market class and timing after "
                        "fruit set."
                    ),
                    source_url=src_journal.canonical_url,
                    source_title=src_journal.title,
                    publisher_hint=src_journal.publisher,
                    publication_date=src_journal.publication_date,
                    geographic_scope=src_journal.geographic_scope,
                    crop_applicability=["tomato"],
                    crop_stage_relevance="fruit ripening / maturation",
                    stance="supports",
                    topic_tags=["rdi_yield_tradeoff"],
                ),
                RawRetrievedFinding(
                    extracted_fact=(
                        "Sustained or severe deficit irrigation (50–60% ETc or deficit "
                        "imposed before "
                        "ripening) reduces total and marketable fresh-market tomato yield "
                        "by 15–35% "
                        "and elevates blossom-end rot incidence"
                    ),
                    direct_snippet=(
                        "Fresh-market trials report significant marketable fruit size "
                        "penalties and "
                        "calcium-transport disorders when deficit irrigation begins prior "
                        "to late ripening."
                    ),
                    model_interpretation=(
                        "Demonstrates why regulated deficit irrigation cannot be treated as "
                        "universally "
                        "yield-neutral across fresh-market vs. processing tomatoes."
                    ),
                    source_url=src_fao.canonical_url,
                    source_title=src_fao.title,
                    publisher_hint=src_fao.publisher,
                    publication_date=src_fao.publication_date,
                    geographic_scope=src_fao.geographic_scope,
                    crop_applicability=["tomato"],
                    crop_stage_relevance="flowering / fruit set / sizing",
                    stance="conflicts",
                    topic_tags=["rdi_yield_tradeoff"],
                ),
            ]
            return QueryRetrievalOutcome(
                query=query,
                executed_web_queries=[
                    f"{crop_name} regulated deficit drip irrigation drought USDA ARS FAO",
                ],
                sources=[src_fao, src_usda, src_journal],
                findings=findings,
                supports=[
                    RawGroundingSupport(
                        segment_text=src_usda.supporting_snippets[0],
                        chunk_indices=[1],
                    )
                ],
            )

        if query.query_id == "SQ2" or "infiltration" in q_lower or "hypoxia" in q_lower:
            src_ucanr = SourceRecord(
                source_id=f"{query.query_id}_S1",
                title="UC ANR Cooperative Extension: Drip Irrigation Management for "
                "Tomatoes on Fine-Textured Clay Soils",
                canonical_url="https://ucanr.edu/sites/vegetable_crops/tomato-irrigation-clay-soils",
                raw_urls=[
                    "https://ucanr.edu/sites/vegetable_crops/tomato-irrigation-clay-soils?ref=search"
                ],
                publisher="University of California Agriculture and Natural Resources (UC ANR "
                "Extension)",
                source_type=SourceType.LAND_GRANT_EXTENSION,
                authority_tier=4,
                publication_date="2023-08-22",
                retrieval_date=retrieval_today,
                geographic_scope="California / Western US",
                crop_applicability=["tomato", "pepper", "vegetables"],
                supporting_snippets=[
                    "In clay and heavy clay soils, low infiltration rates require "
                    "shorter, pulsed ('cycle-and-soak') irrigation applications to "
                    "rewet drought-stressed root zones gradually without surface "
                    "ponding, preferential crack bypass flow, or root-zone oxygen "
                    "depletion (hypoxia)."
                ],
                grounding_metadata={"fixture_mode": True, "query_id": query.query_id},
            )
            src_nrcs = SourceRecord(
                source_id=f"{query.query_id}_S2",
                title="USDA-NRCS National Engineering Handbook Part 652: Irrigation Guide "
                "— Soil Intake & Available Water",
                canonical_url="https://nrcs.usda.gov/resources/guides-and-instructions/national-engineering-handbook-652",
                raw_urls=[
                    "https://www.nrcs.usda.gov/resources/guides-and-instructions/national-engineering-handbook-652"
                ],
                publisher="USDA Natural Resources Conservation Service (NRCS)",
                source_type=SourceType.USDA_ARS,
                authority_tier=1,
                publication_date="2020-03-01",
                retrieval_date=retrieval_today,
                geographic_scope="United States",
                crop_applicability=["general", "tomato", "vegetables"],
                supporting_snippets=[
                    "Clay soils retain high total water content at permanent wilting "
                    "point, so volumetric water percentage alone can mislead scheduling "
                    "unless paired with soil matric tension (kPa/cb) sensors."
                ],
                grounding_metadata={"fixture_mode": True, "query_id": query.query_id},
            )
            return QueryRetrievalOutcome(
                query=query,
                executed_web_queries=[
                    "tomato clay soil infiltration pulsed irrigation root hypoxia UC "
                    "extension NRCS",
                ],
                sources=[src_ucanr, src_nrcs],
                findings=[
                    RawRetrievedFinding(
                        extracted_fact=(
                            "In clay soils with slow infiltration rates, pulsed ('cycle-and-soak') "
                            "irrigation events rehydrate drought-stressed root zones gradually "
                            "while "
                            "preventing surface ponding, shrink-swell crack bypass flow, and "
                            "root-zone "
                            "hypoxia or Phytophthora root rot"
                        ),
                        direct_snippet=src_ucanr.supporting_snippets[0],
                        model_interpretation=(
                            "Large single recovery irrigations on dry cracked clay either "
                            "bypass roots "
                            "through macropores or waterlog the upper root zone."
                        ),
                        source_url=src_ucanr.canonical_url,
                        source_title=src_ucanr.title,
                        publisher_hint=src_ucanr.publisher,
                        publication_date=src_ucanr.publication_date,
                        geographic_scope=src_ucanr.geographic_scope,
                        crop_applicability=["tomato", "pepper", crop_name],
                        crop_stage_relevance="All stages",
                        stance="supports",
                        topic_tags=["clay_pulsed_rehydration"],
                    ),
                    RawRetrievedFinding(
                        extracted_fact=(
                            "Clay soils hold substantial bound water unavailable to plants, making "
                            "soil matric potential sensors (tensiometers or granular matrix "
                            "sensors) "
                            "more reliable than visual surface inspection for scheduling irrigation"
                        ),
                        direct_snippet=src_nrcs.supporting_snippets[0],
                        model_interpretation=None,
                        source_url=src_nrcs.canonical_url,
                        source_title=src_nrcs.title,
                        publisher_hint=src_nrcs.publisher,
                        publication_date=src_nrcs.publication_date,
                        geographic_scope=src_nrcs.geographic_scope,
                        crop_applicability=["general", "tomato", crop_name],
                        crop_stage_relevance="All stages",
                        stance="supports",
                        topic_tags=["clay_matric_monitoring"],
                    ),
                ],
            )

        if query.query_id == "SQ3" or "blossom" in q_lower or "flowering" in q_lower:
            # Intentionally includes a duplicate reference to the FAO tomato page
            # (with different tracking query) so EvidenceAggregator merges duplicates.
            src_fao_dup = SourceRecord(
                source_id=f"{query.query_id}_S1",
                title="FAO Crop Water Information: Tomato (Solanum lycopersicum) — "
                "Irrigation & Drainage",
                canonical_url="https://www.fao.org/land-water/databases-and-software/crop-information/tomato/en/?utm_medium=referral",
                raw_urls=[
                    "https://www.fao.org/land-water/databases-and-software/crop-information/tomato/en/?utm_medium=referral"
                ],
                publisher="Food and Agriculture Organization of the United Nations (FAO)",
                source_type=SourceType.FAO,
                authority_tier=2,
                publication_date="2021-06-15",
                retrieval_date=retrieval_today,
                geographic_scope="Global",
                crop_applicability=["tomato"],
                supporting_snippets=[
                    "Prioritize scarce irrigation water to protect flowering and early "
                    "fruit set, as severe water stress during anthesis causes "
                    "irreversible flower abortion."
                ],
                grounding_metadata={"fixture_mode": True, "query_id": query.query_id},
            )
            src_uf_ifas = SourceRecord(
                source_id=f"{query.query_id}_S2",
                title="UF/IFAS Cooperative Extension: Physiological Disorders of Tomato — "
                "Blossom-End Rot and Fruit Cracking",
                canonical_url="https://edis.ifas.ufl.edu/publication/hs1195",
                raw_urls=["https://edis.ifas.ufl.edu/publication/hs1195"],
                publisher="University of Florida IFAS Extension",
                source_type=SourceType.LAND_GRANT_EXTENSION,
                authority_tier=4,
                publication_date="2024-02-14",
                retrieval_date=retrieval_today,
                geographic_scope="Southeastern US / Humid & Subtropical",
                crop_applicability=["tomato", "pepper"],
                supporting_snippets=[
                    "Abrupt heavy irrigation following a drought period causes rapid "
                    "water influx into developing tomato fruit, inducing radial and "
                    "concentric fruit cracking, while erratic soil moisture disrupts "
                    "xylem calcium delivery and triggers blossom-end rot."
                ],
                grounding_metadata={"fixture_mode": True, "query_id": query.query_id},
            )
            return QueryRetrievalOutcome(
                query=query,
                executed_web_queries=[
                    f"{crop_name} flowering fruit set water deficit "
                    "blossom end rot cracking extension FAO",
                ],
                sources=[src_fao_dup, src_uf_ifas],
                findings=[
                    RawRetrievedFinding(
                        extracted_fact=(
                            "Flowering and early fruit set are the most drought-sensitive "
                            "stages in "
                            "tomatoes; protecting root-zone moisture during bloom prevents "
                            "irreversible "
                            "blossom drop, while abrupt heavy re-watering after drought "
                            "triggers fruit "
                            "cracking and blossom-end rot via disrupted calcium transport"
                        ),
                        direct_snippet=src_uf_ifas.supporting_snippets[0],
                        model_interpretation=(
                            "Supports gradual multi-step moisture recovery rather than a single "
                            "heavy irrigation."
                        ),
                        source_url=src_uf_ifas.canonical_url,
                        source_title=src_uf_ifas.title,
                        publisher_hint=src_uf_ifas.publisher,
                        publication_date=src_uf_ifas.publication_date,
                        geographic_scope=src_uf_ifas.geographic_scope,
                        crop_applicability=["tomato", "pepper"],
                        crop_stage_relevance="flowering / fruit set / fruit development",
                        stance="supports",
                        topic_tags=["stage_sensitivity_disorders"],
                    ),
                ],
            )

        src_noaa = SourceRecord(
            source_id=f"{query.query_id}_S1",
            title="NOAA / NIDIS Drought.gov: Agricultural Evapotranspiration and Local "
            "Soil Moisture Monitoring",
            canonical_url="https://drought.gov/sectors/agriculture",
            raw_urls=["https://www.drought.gov/sectors/agriculture"],
            publisher="National Oceanic and Atmospheric Administration (NOAA) / NIDIS",
            source_type=SourceType.WEATHER_CLIMATE_AGENCY,
            authority_tier=5,
            publication_date="2024-05-01",
            retrieval_date=retrieval_today,
            geographic_scope="United States",
            crop_applicability=["general", "tomato", "vegetables"],
            supporting_snippets=[
                "Site-specific irrigation decisions under drought require local "
                "reference evapotranspiration (ETo), crop stage coefficients (Kc), "
                "root-zone soil moisture observations, and salinity monitoring."
            ],
            grounding_metadata={"fixture_mode": True, "query_id": query.query_id},
        )
        return QueryRetrievalOutcome(
            query=query,
            executed_web_queries=[
                f"{crop_name} local ETo soil moisture tension checklist NOAA extension",
            ],
            sources=[src_noaa],
            findings=[
                RawRetrievedFinding(
                    extracted_fact=(
                        "Translating irrigation research into field management requires local "
                        "reference evapotranspiration (ETo), stage-specific crop "
                        "coefficients (Kc), "
                        "measured soil infiltration and root-zone moisture, cultivar type, "
                        "and water "
                        "salinity (ECw) data"
                    ),
                    direct_snippet=src_noaa.supporting_snippets[0],
                    model_interpretation=(
                        "Qualifies all literature benchmarks as contingent on local station "
                        "and field data."
                    ),
                    source_url=src_noaa.canonical_url,
                    source_title=src_noaa.title,
                    publisher_hint=src_noaa.publisher,
                    publication_date=src_noaa.publication_date,
                    geographic_scope=src_noaa.geographic_scope,
                    crop_applicability=["general", "tomato", crop_name],
                    crop_stage_relevance="General",
                    stance="qualifies",
                    topic_tags=["local_eto_calibration"],
                ),
            ],
        )


def build_demo_supplementary_claims(question_id: str = "RQ1") -> list[ResearchClaim]:
    """Return an unbacked prescription claim tested alongside evidence-derived claims in demo mode.

    Including this candidate claim demonstrates that deterministic verification catches and
    suppresses unverified fixed irrigation schedules (`UNKNOWN`) rather than letting them pass.
    """
    return [
        ResearchClaim(
            claim_id="CLM_UNVERIFIED_SCHEDULE",
            statement=(
                "Irrigate drought-stressed clay-grown tomatoes on a fixed 45-minute daily schedule "
                "without local soil moisture sensors or evapotranspiration data"
            ),
            question_id=question_id,
            category=ClaimCategory.FIXED_SCHEDULE_PRESCRIPTION,
            candidate_evidence_ids=[],
            candidate_source_ids=[],
            is_prescription_instruction=True,
        )
    ]
