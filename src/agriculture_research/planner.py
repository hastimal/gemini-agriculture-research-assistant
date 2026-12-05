"""Research Planner: context extraction, question decomposition, query fan-out, and gap
detection.
"""

from __future__ import annotations

import re
from typing import Literal, Protocol

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from agriculture_research.config import Settings, get_settings
from agriculture_research.models import (
    AgriculturalContext,
    CropResearchRequest,
    MissingInformation,
    ResearchPlan,
    ResearchQuestion,
    SearchQuery,
)
from agriculture_research.telemetry import workflow_span

TRUSTED_AGRI_DOMAINS: tuple[str, ...] = (
    "ars.usda.gov",
    "usda.gov",
    "fao.org",
    "extension.org",
    "ucanr.edu",
    "ufl.edu",
    "cornell.edu",
    "tamu.edu",
    "drought.gov",
    "noaa.gov",
)

_KNOWN_CROPS: tuple[str, ...] = (
    "tomato",
    "tomatoes",
    "corn",
    "maize",
    "wheat",
    "soybean",
    "soybeans",
    "rice",
    "potato",
    "potatoes",
    "cotton",
    "alfalfa",
    "lettuce",
    "pepper",
    "peppers",
    "grape",
    "grapes",
    "almond",
    "almonds",
    "apple",
    "apples",
    "citrus",
    "strawberry",
    "strawberries",
    "sorghum",
    "barley",
    "sunflower",
    "onion",
    "onions",
)

_CROP_CANONICAL: dict[str, str] = {
    "tomatoes": "tomato",
    "soybeans": "soybean",
    "potatoes": "potato",
    "peppers": "pepper",
    "grapes": "grape",
    "almonds": "almond",
    "apples": "apple",
    "strawberries": "strawberry",
    "onions": "onion",
}

_SOIL_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bheavy\s+clay\b", "heavy clay"),
    (r"\bclay\s+loam\b", "clay loam"),
    (r"\bsilty\s+clay\b", "silty clay"),
    (r"\bsandy\s+clay\b", "sandy clay"),
    (r"\bclay\s+soil\b|\bclay\b", "clay"),
    (r"\bsandy\s+loam\b", "sandy loam"),
    (r"\bsilt\s+loam\b", "silt loam"),
    (r"\bloam\b", "loam"),
    (r"\bsandy\s+soil\b|\bsand\b", "sandy"),
    (r"\bcalcareous\b", "calcareous"),
)

_STAGE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bseedling\b|\btransplant(?:ing)?\b", "seedling / transplant establishment"),
    (r"\bvegetative\b", "vegetative growth"),
    (r"\bflowering\b|\bbloom(?:ing)?\b|\banthesis\b", "flowering / bloom"),
    (r"\bfruit\s+set\b", "fruit set"),
    (r"\bfruit\s+sizing\b|\bfruit\s+development\b|\bfruiting\b", "fruit development"),
    (r"\bripening\b|\bmaturation\b|\bbreaker\b", "fruit ripening / maturation"),
    (r"\bgrain\s+fill\b", "grain fill"),
)

_CONDITION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bdrought[- ]stressed\b|\bdrought\s+stress\b|\bwater\s+stress\b", "drought / water stress"),
    (r"\bheat\s+stress\b|\bheatwave\b", "heat stress"),
    (r"\bwaterlog(?:ged|ging)\b|\bpoor\s+drainage\b", "waterlogging / poor drainage"),
    (r"\bsalinity\b|\bsaline\b|\bsalt\s+stress\b", "salinity stress"),
    (r"\bblossom[- ]end\s+rot\b", "blossom-end rot symptoms"),
    (r"\bwilting\b|\bleaf\s+curl\b", "wilting / leaf curl"),
    (r"\bnitrogen\s+deficien(?:cy|t)\b|\bchlorosis\b", "nutrient deficiency / chlorosis"),
)


class PlannerBackend(Protocol):
    """Protocol for pluggable agricultural planning backends (Gemini or deterministic)."""

    async def build_plan(self, request: CropResearchRequest) -> ResearchPlan:
        """Extract context, decompose questions, create search queries, and identify gaps."""


class _GeminiQuestionItem(BaseModel):
    question: str
    focus_area: str
    rationale: str
    search_query: str


class _GeminiMissingItem(BaseModel):
    field_name: str
    description: str
    why_it_matters: str
    how_to_collect: str
    importance: str = "important"


class _GeminiPlanSchema(BaseModel):
    """Schema compatible with Gemini structured JSON generation."""

    crop: str | None = None
    variety: str | None = None
    location: str | None = None
    climate: str | None = None
    soil_type: str | None = None
    growth_stage: str | None = None
    observed_condition: str | None = None
    management_objective: str | None = None
    timeframe: str | None = None
    constraints: list[str] = Field(default_factory=list)
    provided_facts: list[str] = Field(default_factory=list)
    inferred_context: list[str] = Field(default_factory=list)
    questions: list[_GeminiQuestionItem] = Field(default_factory=list)
    missing_information: list[_GeminiMissingItem] = Field(default_factory=list)


PLANNER_SYSTEM_INSTRUCTION = """You are an agricultural research planning specialist.
Given a user's crop research question and any explicit context overrides:
1. Extract structured agronomic context (crop, variety, location, climate, soil_type,
growth_stage,
   observed_condition, management_objective, timeframe, constraints).
2. Strictly separate `provided_facts` (explicitly stated by the user) from `inferred_context`
   (domain context reasonably implied for framing research, never treated as confirmed field
   measurements).
3. Decompose the request into 3 to 5 focused, non-duplicative research questions covering
physiological
   crop response, soil/environmental interactions, management strategies evaluated in
   extension/USDA/FAO
   literature, and local diagnostic variables required before field application.
4. Pair each research question with a concise academic/extension search query targeting USDA-ARS,
FAO,
   Land-Grant Cooperative Extension, NOAA, and peer-reviewed agronomy sources.
5. Identify critical and important missing local information (e.g., exact growth stage, soil test
/
   infiltration rate, local evapotranspiration / weather forecast, cultivar type, irrigation
   system).
Do NOT invent farm facts or prescribe chemical dosages or fixed irrigation schedules.
"""


def _tokenize_for_dedup(text: str) -> set[str]:
    stop = {
        "what",
        "does",
        "how",
        "for",
        "the",
        "and",
        "in",
        "of",
        "to",
        "on",
        "with",
        "are",
        "is",
        "can",
        "should",
        "research",
        "current",
        "say",
        "about",
    }
    words = {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}
    return words - stop


def deduplicate_questions(
    questions: list[ResearchQuestion],
    max_questions: int,
    similarity_threshold: float = 0.72,
) -> list[ResearchQuestion]:
    """Remove duplicate or near-duplicate research questions deterministically."""
    kept: list[ResearchQuestion] = []
    kept_tokens: list[set[str]] = []

    for candidate in sorted(questions, key=lambda q: q.priority):
        tokens = _tokenize_for_dedup(candidate.question)
        if not tokens:
            continue
        is_dup = False
        for existing in kept_tokens:
            union = tokens | existing
            if union and (len(tokens & existing) / len(union)) >= similarity_threshold:
                is_dup = True
                break
        if not is_dup:
            reindexed = candidate.model_copy(
                update={"question_id": f"RQ{len(kept) + 1}", "priority": len(kept) + 1}
            )
            kept.append(reindexed)
            kept_tokens.append(tokens)
        if len(kept) >= max_questions:
            break
    return kept


def merge_context_with_overrides(
    extracted: AgriculturalContext,
    overrides: AgriculturalContext | None,
) -> AgriculturalContext:
    """Apply user-supplied context overrides while recording them as provided facts."""
    if overrides is None:
        return extracted

    merged_data = extracted.model_dump()
    provided = list(extracted.provided_facts)

    scalar_fields = (
        ("crop", "Crop"),
        ("variety", "Variety"),
        ("location", "Location"),
        ("climate", "Climate / Weather"),
        ("soil_type", "Soil type"),
        ("growth_stage", "Growth stage"),
        ("observed_condition", "Observed condition"),
        ("management_objective", "Management objective"),
        ("timeframe", "Timeframe"),
    )
    for field_key, label in scalar_fields:
        override_val = getattr(overrides, field_key)
        if override_val:
            merged_data[field_key] = override_val
            fact_entry = f"{label}: {override_val} (user-specified)"
            provided = [p for p in provided if not p.lower().startswith(f"{label.lower()}:")]
            provided.append(fact_entry)

    if overrides.constraints:
        combined_constraints = list(extracted.constraints)
        for c in overrides.constraints:
            if c not in combined_constraints:
                combined_constraints.append(c)
        merged_data["constraints"] = combined_constraints
        fact_entry = f"Constraints: {', '.join(combined_constraints)} (user-specified)"
        provided = [p for p in provided if not p.lower().startswith("constraints:")]
        provided.append(fact_entry)

    merged_data["provided_facts"] = provided
    return AgriculturalContext.model_validate(merged_data)


def extract_context_deterministically(
    question: str,
    overrides: AgriculturalContext | None = None,
) -> AgriculturalContext:
    """Deterministically parse agronomic context from natural language and separate inferences."""
    lowered = question.lower()
    provided_facts: list[str] = []
    inferred_context: list[str] = []

    crop: str | None = None
    for candidate in _KNOWN_CROPS:
        if re.search(rf"\b{re.escape(candidate)}\b", lowered):
            crop = _CROP_CANONICAL.get(candidate, candidate)
            provided_facts.append(f"Crop: {crop}")
            break

    variety: str | None = None
    var_match = re.search(
        r"\b(?:variety|cultivar|cv\.)\s+([A-Z][A-Za-z0-9\- ]{1,25})",
        question,
    )
    if var_match:
        variety = var_match.group(1).strip()
        provided_facts.append(f"Variety: {variety}")
    elif "processing tomato" in lowered:
        variety = "processing tomato"
        provided_facts.append("Crop market type: processing tomato")
    elif "fresh-market tomato" in lowered or "fresh market tomato" in lowered:
        variety = "fresh-market tomato"
        provided_facts.append("Crop market type: fresh-market tomato")

    soil_type: str | None = None
    for pattern, normalized_soil in _SOIL_PATTERNS:
        if re.search(pattern, lowered):
            soil_type = normalized_soil
            provided_facts.append(f"Soil type: {soil_type}")
            break

    growth_stage: str | None = None
    for pattern, normalized_stage in _STAGE_PATTERNS:
        if re.search(pattern, lowered):
            growth_stage = normalized_stage
            provided_facts.append(f"Growth stage: {growth_stage}")
            break

    observed_condition: str | None = None
    for pattern, normalized_cond in _CONDITION_PATTERNS:
        if re.search(pattern, lowered):
            observed_condition = normalized_cond
            provided_facts.append(f"Observed condition: {observed_condition}")
            break

    climate: str | None = None
    if "drought" in lowered:
        climate = "drought / limited water availability"
        provided_facts.append("Climate/water context: drought conditions mentioned")
    elif "arid" in lowered or "semi-arid" in lowered:
        climate = "arid / semi-arid"
        provided_facts.append(f"Climate: {climate}")
    elif "humid" in lowered:
        climate = "humid"
        provided_facts.append("Climate: humid")

    location: str | None = None
    loc_match = re.search(
        r"\bin\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,2}(?:,\s*[A-Z]{2,})?)\b",
        question,
    )
    if loc_match:
        candidate_loc = loc_match.group(1).strip()
        non_locations = {"Clay", "Clay Soil", "Sandy Soil", "Loam Soil", "Drought"}
        if candidate_loc not in non_locations:
            location = candidate_loc
            provided_facts.append(f"Location: {location}")

    management_objective: str | None = None
    if "irrigation" in lowered:
        management_objective = "evaluate evidence-grounded irrigation strategies"
        provided_facts.append("Management focus: irrigation strategy selection")
    elif "nutrient" in lowered or "fertiliz" in lowered or "nitrogen" in lowered:
        management_objective = "evaluate crop nutrient management evidence"
        provided_facts.append("Management focus: nutrient management")
    elif "pest" in lowered or "disease" in lowered or "blight" in lowered:
        management_objective = "investigate integrated pest/disease management research"
        provided_facts.append("Management focus: pest or disease investigation")
    else:
        management_objective = "synthesize trusted agronomic research and local verification needs"

    timeframe: str | None = None
    tf_match = re.search(
        r"\b(this\s+week|this\s+season|mid-season|pre-harvest|post-transplant|next\s+\d+\s+days)\b",
        lowered,
    )
    if tf_match:
        timeframe = tf_match.group(1)
        provided_facts.append(f"Timeframe: {timeframe}")

    constraints: list[str] = []
    if "organic" in lowered:
        constraints.append("organic production compliance")
    if "limited water" in lowered or "drought" in lowered or "deficit" in lowered:
        constraints.append("water supply limitation / drought stress")
    if "drip" in lowered:
        constraints.append("drip irrigation system")
    if "no synthetic" in lowered:
        constraints.append("no synthetic inputs")
    if constraints:
        provided_facts.append(f"Constraints: {', '.join(constraints)}")

    if soil_type and "clay" in soil_type:
        inferred_context.append(
            "Inferred soil physics: Clay soils generally hold higher plant-available "
            "water per unit "
            "depth than coarse sands, have slower infiltration rates (runoff/ponding "
            "risk under high "
            "application rates), and pose root-zone oxygen depletion (hypoxia) risks if saturated."
        )
    if crop == "tomato":
        inferred_context.append(
            "Inferred crop physiology: Tomato yield and fruit quality respond strongly "
            "to growth-stage "
            "moisture dynamics—flowering and fruit set are highly sensitive to severe "
            "water deficits, "
            "while rapid wet-dry swings in clay can trigger blossom-end rot (calcium "
            "transport disruption) "
            "and radial/concentric fruit cracking."
        )
    if observed_condition and "drought" in observed_condition:
        inferred_context.append(
            "Inferred agronomic framing: Rehydrating already drought-stressed plants "
            "requires gradual "
            "root-zone moisture restoration rather than sudden saturation."
        )

    base = AgriculturalContext(
        crop=crop,
        variety=variety,
        location=location,
        climate=climate,
        soil_type=soil_type,
        growth_stage=growth_stage,
        observed_condition=observed_condition,
        management_objective=management_objective,
        timeframe=timeframe,
        constraints=constraints,
        provided_facts=provided_facts,
        inferred_context=inferred_context,
    )
    return merge_context_with_overrides(base, overrides)


def identify_missing_information(context: AgriculturalContext) -> list[MissingInformation]:
    """Identify missing local agronomic parameters needed before acting on research findings."""
    missing: list[MissingInformation] = []

    def add_item(
        field_name: str,
        description: str,
        why_it_matters: str,
        how_to_collect: str,
        importance: Literal["critical", "important", "helpful"] = "important",
    ) -> None:
        missing.append(
            MissingInformation(
                item_id=f"MI{len(missing) + 1}",
                field_name=field_name,
                description=description,
                why_it_matters=why_it_matters,
                how_to_collect=how_to_collect,
                importance=importance,
            )
        )

    if not context.growth_stage:
        add_item(
            field_name="growth_stage",
            description="Current crop phenological stage (vegetative, flowering, fruit set, "
            "sizing, or ripening)",
            why_it_matters=(
                "Regulated deficit irrigation tolerances change sharply by growth "
                "stage; water deficits "
                "during flowering and early fruit set cause severe blossom drop and "
                "yield loss, whereas "
                "controlled deficit during late ripening may conserve water with lower "
                "yield penalty."
            ),
            how_to_collect="Inspect representative plants across the field block to record "
            "dominant flower/fruit stage.",
            importance="critical",
        )

    if not context.location:
        add_item(
            field_name="location_and_evapotranspiration",
            description="Field location, local reference evapotranspiration (ETo), and "
            "7-to-14-day weather forecast",
            why_it_matters=(
                "Crop water demand (ETc = ETo * Kc) depends directly on local solar "
                "radiation, vapor "
                "pressure deficit, wind, and temperature."
            ),
            how_to_collect=(
                "Check regional ag-weather networks (e.g., NOAA, CIMIS, AZMET, "
                "MesoWest, or state extension "
                "ETo stations) for local daily ETo and precipitation forecasts."
            ),
            importance="critical",
        )

    add_item(
        field_name="soil_hydraulic_properties_and_moisture",
        description=(
            "Measured root-zone soil moisture tension/volumetric water content, clay "
            "infiltration rate, "
            "effective rooting depth, and subsurface compaction or drainage status"
        ),
        why_it_matters=(
            "Clay soils vary widely (well-aggregated clay loam vs compacted smectitic heavy clay); "
            "applying water faster than the soil's basic intake rate causes surface "
            "runoff, ponding, "
            "and Phytophthora/root hypoxia risk."
        ),
        how_to_collect=(
            "Use tensiometers, granular matrix sensors, or capacitance probes at active "
            "root depths "
            "(e.g., 15 cm and 30–45 cm), inspect a soil core for compaction/hardpan, "
            "and consult USDA-NRCS "
            "Web Soil Survey plus a local soil lab texture test."
        ),
        importance="critical",
    )

    if not any(
        "drip" in c.lower() or "furrow" in c.lower() or "sprinkler" in c.lower()
        for c in context.constraints
    ):
        add_item(
            field_name="irrigation_system_and_uniformity",
            description="Irrigation delivery method (surface drip, subsurface drip, furrow, "
            "overhead) and distribution uniformity",
            why_it_matters=(
                "Cycle-and-soak pulsing, emitter spacing, and application rate limits "
                "in clay depend on "
                "delivery hardware and system pressure uniformity."
            ),
            how_to_collect="Check emitter flow rate, spacing, operating pressure, and "
            "catch-can/flow-meter uniformity.",
            importance="important",
        )

    if not context.variety:
        add_item(
            field_name="cultivar_and_market_type",
            description="Cultivar/rootstock genetics and market class (processing vs "
            "fresh-market, determinate vs indeterminate)",
            why_it_matters=(
                "Processing tomatoes often tolerate late-stage regulated deficit "
                "irrigation to raise "
                "soluble solids (Brix), whereas fresh-market cultivars face higher "
                "marketable-yield loss "
                "from fruit cracking and blossom-end rot."
            ),
            how_to_collect="Check seed packet/transplant records and rootstock vigor notes.",
            importance="important",
        )

    add_item(
        field_name="water_quality_and_salinity",
        description="Irrigation water electrical conductivity (ECw), sodium adsorption "
        "ratio (SAR), and soil salinity (ECe)",
        why_it_matters=(
            "Under drought and deficit irrigation in clay soils, salts accumulate in "
            "the root zone and "
            "high sodium degrades clay structure and infiltration."
        ),
        how_to_collect="Review recent irrigation water quality and saturated-paste soil "
        "ECe laboratory reports.",
        importance="helpful",
    )

    return missing


class DeterministicPlannerBackend:
    """Deterministic agricultural planner used in offline demo mode and as fallback."""

    async def build_plan(self, request: CropResearchRequest) -> ResearchPlan:
        context = extract_context_deterministically(request.question, request.context_overrides)
        crop_term = context.crop or "row and vegetable crops"
        soil_term = context.soil_type or "agricultural soil"
        cond_term = context.observed_condition or "water or environmental stress"
        stage_suffix = f" during {context.growth_stage}" if context.growth_stage else ""

        raw_questions = [
            ResearchQuestion(
                question_id="RQ1",
                question=(
                    "What irrigation strategies (such as regulated deficit irrigation, "
                    "root-zone moisture targets, or pulsed delivery) are supported by "
                    f"research for {cond_term} in {crop_term}{stage_suffix}?"
                ),
                focus_area="irrigation_strategy",
                rationale=(
                    "Identify evidence-backed water management strategies and "
                    "physiological trade-offs."
                ),
                priority=1,
            ),
            ResearchQuestion(
                question_id="RQ2",
                question=(
                    f"How do {soil_term} hydraulic properties (infiltration rate, "
                    "water-holding capacity, aeration, and cracking) modify irrigation "
                    f"scheduling and recovery from {cond_term} for {crop_term}?"
                ),
                focus_area="soil_water_dynamics",
                rationale=(
                    "Account for soil texture effects on infiltration, root hypoxia, "
                    "and moisture swings."
                ),
                priority=2,
            ),
            ResearchQuestion(
                question_id="RQ3",
                question=(
                    f"How does {crop_term} sensitivity to water deficit and re-watering "
                    "vary across growth stages, and what physiological disorders (such as "
                    "blossom-end rot, fruit cracking, or root disease) arise when "
                    f"rehydrating stressed plants in {soil_term}?"
                ),
                focus_area="physiological_response",
                rationale=(
                    "Capture stage-specific vulnerability and conflicting yield vs "
                    "quality outcomes."
                ),
                priority=3,
            ),
            ResearchQuestion(
                question_id="RQ4",
                question=(
                    "What site-specific soil, weather, cultivar, and irrigation system "
                    "measurements do Cooperative Extension and USDA/FAO guidelines require "
                    f"before applying research findings to a local {crop_term} field?"
                ),
                focus_area="local_diagnostics",
                rationale=(
                    "Ensure consequential on-farm decisions incorporate local "
                    "diagnostic measurements."
                ),
                priority=4,
            ),
        ]

        questions = deduplicate_questions(raw_questions, max_questions=request.max_questions)
        queries = _generate_queries_for_questions(questions, context)
        missing = identify_missing_information(context)
        return ResearchPlan(
            context=context,
            research_questions=questions,
            search_queries=queries,
            missing_information=missing,
        )


def _generate_queries_for_questions(
    questions: list[ResearchQuestion],
    context: AgriculturalContext,
) -> list[SearchQuery]:
    crop_kw = context.crop or "crop"
    soil_kw = context.soil_type or "soil"
    loc_kw = f" {context.location}" if context.location else ""
    queries: list[SearchQuery] = []

    for idx, rq in enumerate(questions, start=1):
        if rq.focus_area == "irrigation_strategy":
            q_text = (
                f"{crop_kw} drought stress regulated deficit irrigation drip strategies "
                f"USDA ARS university extension{loc_kw}"
            )
        elif rq.focus_area == "soil_water_dynamics":
            q_text = (
                f"{crop_kw} irrigation management {soil_kw} infiltration root zone hypoxia "
                f"soil moisture tension extension USDA"
            )
        elif rq.focus_area == "physiological_response":
            q_text = (
                f"{crop_kw} water stress growth stages flowering fruit set blossom end rot "
                f"cracking FAO extension research"
            )
        elif rq.focus_area == "local_diagnostics":
            q_text = (
                f"{crop_kw} evapotranspiration Kc soil moisture monitoring {soil_kw} "
                f"extension irrigation scheduling checklist"
            )
        else:
            q_text = f"{rq.question} USDA extension FAO research"

        queries.append(
            SearchQuery(
                query_id=f"SQ{idx}",
                question_id=rq.question_id,
                query=" ".join(q_text.split()),
                preferred_domains=list(TRUSTED_AGRI_DOMAINS),
                rationale=rq.rationale,
            )
        )
    return queries


class GeminiPlannerBackend:
    """Live Gemini planner using structured outputs with deterministic safety normalization."""

    def __init__(
        self,
        client: genai.Client | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client
        api_key = self._settings.resolved_api_key()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required to use GeminiPlannerBackend.")
        self._client = genai.Client(api_key=api_key)
        return self._client

    async def build_plan(self, request: CropResearchRequest) -> ResearchPlan:
        client = self._get_client()
        baseline_context = extract_context_deterministically(
            request.question,
            request.context_overrides,
        )

        override_summary = (
            request.context_overrides.model_dump_json(exclude_none=True)
            if request.context_overrides
            else "{}"
        )
        prompt = (
            f"User Research Question:\n{request.question}\n\n"
            f"Explicit User Context Overrides:\n{override_summary}\n\n"
            f"Maximum Research Questions: {request.max_questions}"
        )

        config = types.GenerateContentConfig(
            system_instruction=PLANNER_SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=_GeminiPlanSchema,
            temperature=0.1,
        )

        with workflow_span(
            "agriculture_research.gemini.generate",
            attributes={
                "workflow.stage": "gemini_call",
                "gen_ai.operation": "plan",
                "gen_ai.request.model": self._settings.gemini_model,
                "research.mode": "live",
            },
        ):
            response = await client.aio.models.generate_content(
                model=self._settings.gemini_model,
                contents=prompt,
                config=config,
            )

        parsed: _GeminiPlanSchema | None = None
        if hasattr(response, "parsed") and isinstance(response.parsed, _GeminiPlanSchema):
            parsed = response.parsed
        elif getattr(response, "text", None):
            parsed = _GeminiPlanSchema.model_validate_json(str(response.text))

        if parsed is None:
            raise RuntimeError("Gemini planner returned an empty structured plan.")

        llm_context = AgriculturalContext(
            crop=parsed.crop or baseline_context.crop,
            variety=parsed.variety or baseline_context.variety,
            location=parsed.location or baseline_context.location,
            climate=parsed.climate or baseline_context.climate,
            soil_type=parsed.soil_type or baseline_context.soil_type,
            growth_stage=parsed.growth_stage or baseline_context.growth_stage,
            observed_condition=parsed.observed_condition or baseline_context.observed_condition,
            management_objective=parsed.management_objective
            or baseline_context.management_objective,
            timeframe=parsed.timeframe or baseline_context.timeframe,
            constraints=parsed.constraints or baseline_context.constraints,
            provided_facts=parsed.provided_facts or baseline_context.provided_facts,
            inferred_context=parsed.inferred_context or baseline_context.inferred_context,
        )
        final_context = merge_context_with_overrides(llm_context, request.context_overrides)

        raw_questions: list[ResearchQuestion] = []
        query_by_qtext: dict[str, str] = {}
        for idx, item in enumerate(parsed.questions, start=1):
            if item.question.strip():
                raw_questions.append(
                    ResearchQuestion(
                        question_id=f"RQ{idx}",
                        question=item.question.strip(),
                        focus_area=item.focus_area.strip() or "general_agronomy",
                        rationale=item.rationale.strip() or "Investigate agronomic literature.",
                        priority=idx,
                    )
                )
                if item.search_query.strip():
                    query_by_qtext[item.question.strip()] = item.search_query.strip()

        if not raw_questions:
            fallback = await DeterministicPlannerBackend().build_plan(request)
            return fallback

        questions = deduplicate_questions(raw_questions, max_questions=request.max_questions)
        default_queries = _generate_queries_for_questions(questions, final_context)
        queries: list[SearchQuery] = []
        for idx, rq in enumerate(questions):
            custom_q = query_by_qtext.get(rq.question)
            queries.append(
                SearchQuery(
                    query_id=f"SQ{idx + 1}",
                    question_id=rq.question_id,
                    query=custom_q if custom_q else default_queries[idx].query,
                    preferred_domains=list(TRUSTED_AGRI_DOMAINS),
                    rationale=rq.rationale,
                )
            )

        missing: list[MissingInformation] = []
        for idx, m in enumerate(parsed.missing_information, start=1):
            imp_raw = m.importance.strip().lower()
            imp: Literal["critical", "important", "helpful"] = (
                "critical"
                if imp_raw == "critical"
                else ("helpful" if imp_raw == "helpful" else "important")
            )
            missing.append(
                MissingInformation(
                    item_id=f"MI{idx}",
                    field_name=m.field_name.strip() or f"local_factor_{idx}",
                    description=m.description.strip(),
                    why_it_matters=m.why_it_matters.strip(),
                    how_to_collect=m.how_to_collect.strip(),
                    importance=imp,
                )
            )

        baseline_missing = identify_missing_information(final_context)
        existing_fields = {m.field_name.lower() for m in missing}
        for bm in baseline_missing:
            if bm.field_name.lower() not in existing_fields:
                missing.append(bm.model_copy(update={"item_id": f"MI{len(missing) + 1}"}))

        return ResearchPlan(
            context=final_context,
            research_questions=questions,
            search_queries=queries,
            missing_information=missing,
        )
