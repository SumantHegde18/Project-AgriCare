# AgriCare Project Requirements

## Functional requirements

- Support Arecanut, Cocoa, Black Pepper, Coconut, and Chili, for farmers in Karnataka.
- Accept crop, growth stage, symptoms, and an optional image; do not collect optional district/taluk, soil or soil-test details, recent weather, or irrigation/drainage input fields from farmers.
- Track source provenance separately from Karnataka applicability at the knowledge-record level. Do not treat a source organization's location as proof that its information is either applicable or inapplicable to Karnataka.
- Distinguish Karnataka-supported guidance, regional guidance requiring local validation, and unverified claims at the internal knowledge-record level. Do not present regional or unverified recommendations as established or Karnataka-validated advice.
- Keep source provenance, record IDs, document titles, organizations, URLs, and applicability metadata internal for retrieval, grounding, and diagnostic safety; do not expose record IDs, source citations, URLs, evidence status labels, or regional verification wording in farmer-facing advisory reports.
- Prioritize scanner images captured in Karnataka; do not treat external-region images as proof of local model performance.
- Use Ollama for local text and image analysis.
- Use RAG for crop-grounded responses.
- Reject unsupported crops clearly.
- Ask follow-up questions when information is missing.
- Return structured, sustainable farming guidance across the 7 required sections.
- Mark conclusions as uncertain in plain language when evidence is insufficient, without referencing internal database records or retrieval statistics.
- Direct users to an agricultural expert when symptoms are severe or unresolved.

## Text response format

1. Crop and observations
2. Possible causes
3. Immediate checks
4. Eco-friendly next steps
5. Prevention
6. When to consult an agricultural expert
7. Confidence and limitations
