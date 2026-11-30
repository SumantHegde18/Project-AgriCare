package com.fieldwise.farmingassistant.service;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.google.genai.GoogleGenAiChatOptions;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;

import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * Google Gemini chat advisory service with crop-filtered RAG integration.
 * Uses Spring AI ChatClient and GoogleGenAiChatOptions.
 */
@Service
public class GeminiAdvisoryService {

    public static final String DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite";
    public static final double DEFAULT_TEMPERATURE = 0.3;
    public static final int DEFAULT_MAX_OUTPUT_TOKENS = 2048;

    private static final Pattern BRACKETED_RECORD_ID_INLINE =
            Pattern.compile("\\s*\\[[A-Z]{2,12}(?:-[A-Z0-9]+)*-\\d+\\]\\s*");
    private static final Pattern STANDALONE_URL_LINE =
            Pattern.compile("^[-*•\\s]*(?:\\*\\*)?(?:(?:Source\\s+)?URL(?:\\*\\*)?:?)?(?:\\*\\*)?\\s*https?://\\S+\\s*$", Pattern.CASE_INSENSITIVE);
    private static final Pattern METADATA_LINE_PREFIX =
            Pattern.compile("^[-*•\\s]*(?:\\*\\*)?(Record ID|Document Title|Source Organization|Evidence Status|Label Verification Status|Verification Notes|Applicability Scope|Applicable Region)(?:\\*\\*)?:.*$", Pattern.CASE_INSENSITIVE);

    private final ChatClient chatClient;
    private final KnowledgeBaseService knowledgeBaseService;
    private final String apiKey;
    private final String chatModelName;
    private final double temperature;
    private final int maxOutputTokens;
    private final boolean enforceApiKeyCheck;

    @Autowired
    public GeminiAdvisoryService(
            ChatClient.Builder chatClientBuilder,
            KnowledgeBaseService knowledgeBaseService,
            @Value("${spring.ai.google.genai.api-key:}") String apiKey,
            @Value("${spring.ai.google.genai.chat.model:" + DEFAULT_CHAT_MODEL + "}") String chatModelName,
            @Value("${spring.ai.google.genai.chat.temperature:0.3}") double temperature,
            @Value("${fieldwise.gemini.chat.max-output-tokens:2048}") int maxOutputTokens
    ) {
        this.chatClient = chatClientBuilder.build();
        this.knowledgeBaseService = knowledgeBaseService;
        this.apiKey = apiKey;
        this.chatModelName = (chatModelName != null && !chatModelName.isBlank()) ? chatModelName.trim() : DEFAULT_CHAT_MODEL;
        this.temperature = temperature;
        this.maxOutputTokens = maxOutputTokens;
        this.enforceApiKeyCheck = true;
    }

    // Constructor for unit testing with mock ChatClient
    public GeminiAdvisoryService(ChatClient chatClient, KnowledgeBaseService knowledgeBaseService) {
        this.chatClient = chatClient;
        this.knowledgeBaseService = knowledgeBaseService;
        this.apiKey = "test-api-key";
        this.chatModelName = DEFAULT_CHAT_MODEL;
        this.temperature = DEFAULT_TEMPERATURE;
        this.maxOutputTokens = DEFAULT_MAX_OUTPUT_TOKENS;
        this.enforceApiKeyCheck = false;
    }

    /**
     * Sends a text prompt to Gemini and returns the response.
     */
    public String ask(String prompt) {
        if (prompt == null || prompt.isBlank()) {
            throw new IllegalArgumentException("Prompt must not be blank.");
        }
        if (enforceApiKeyCheck) {
            GeminiApiException.requireApiKeyConfigured(apiKey);
        }
        try {
            String response = chatClient
                    .prompt()
                    .options(GoogleGenAiChatOptions.builder()
                            .model(chatModelName)
                            .temperature(temperature)
                            .maxOutputTokens(maxOutputTokens))
                    .user(prompt)
                    .call()
                    .content();
            if (response == null || response.isBlank()) {
                throw new GeminiApiException("Gemini API returned an empty response.", HttpStatus.SERVICE_UNAVAILABLE);
            }
            return response;
        } catch (GeminiApiException e) {
            throw e;
        } catch (Exception e) {
            throw GeminiApiException.fromException("Gemini advisory request", e);
        }
    }

    /**
     * Generates structured farming advice using crop-filtered RAG evidence.
     */
    public String generateFarmingAdvice(String crop, String growthStage, String symptoms) {
        return generateFarmingAdvice(crop, growthStage, symptoms, null);
    }

    /**
     * Generates structured farming advice combining farmer-reported symptoms and optional visual observations.
     */
    public String generateFarmingAdvice(
            String crop,
            String growthStage,
            String symptoms,
            String visualObservations
    ) {
        String retrievalQuery = symptoms;
        if (visualObservations != null && !visualObservations.isBlank()) {
            retrievalQuery = symptoms + " " + visualObservations.trim();
        }
        List<Document> evidence = knowledgeBaseService.retrieveEvidence(crop, growthStage, retrievalQuery, 3);
        String prompt = buildRagFarmingPrompt(crop, growthStage, symptoms, visualObservations, evidence);
        String rawResponse = ask(prompt);
        return cleanFarmerFacingAdvice(rawResponse);
    }

    /**
     * Builds the RAG-grounded prompt incorporating retrieved evidence records.
     * Exposed for focused unit testing.
     */
    public String buildRagFarmingPrompt(String crop, String growthStage, String symptoms, List<Document> retrievedDocs) {
        return buildRagFarmingPrompt(crop, growthStage, symptoms, null, retrievedDocs);
    }

    public String buildRagFarmingPrompt(
            String crop,
            String growthStage,
            String symptoms,
            String visualObservations,
            List<Document> retrievedDocs
    ) {
        boolean hasEvidence = retrievedDocs != null && !retrievedDocs.isEmpty();
        String visualContext = visualObservations == null || visualObservations.isBlank()
                ? "None provided (text-only consultation)."
                : visualObservations.trim();

        if (hasEvidence) {
            StringBuilder evidenceBlock = new StringBuilder();
            evidenceBlock.append("INTERNAL EVIDENCE CONTEXT (For internal grounding and safety only — do NOT expose to the farmer):\n");
            for (Document doc : retrievedDocs) {
                String id = doc.getId() != null ? doc.getId() : "UNKNOWN";
                Map<String, Object> meta = doc.getMetadata() != null ? doc.getMetadata() : Collections.emptyMap();
                String topic = String.valueOf(meta.getOrDefault("topic", "not stated"));
                String region = String.valueOf(meta.getOrDefault("applicableRegion", "not stated"));
                String applicabilityScope = String.valueOf(meta.getOrDefault("applicabilityScope", "not stated"));
                String sourceOrg = String.valueOf(meta.getOrDefault("sourceOrganization", "not stated"));
                String docTitle = String.valueOf(meta.getOrDefault("documentTitle", "not stated"));
                String url = String.valueOf(meta.getOrDefault("url", "not stated"));
                String evidenceStatus = String.valueOf(meta.getOrDefault("evidenceStatus", "not stated"));
                String labelVerification = String.valueOf(meta.getOrDefault("labelVerificationStatus", "not stated"));
                String verificationNotes = String.valueOf(meta.getOrDefault("verificationNotes", "not stated"));

                evidenceBlock.append("\n=== RECORD [").append(id).append("] ===\n");
                evidenceBlock.append("Record ID: ").append(id).append("\n");
                evidenceBlock.append("Crop: ").append(crop).append("\n");
                evidenceBlock.append("Topic: ").append(topic).append("\n");
                evidenceBlock.append("Applicable Region: ").append(region).append("\n");
                if (!applicabilityScope.equals("not stated")) {
                    evidenceBlock.append("Applicability Scope: ").append(applicabilityScope).append("\n");
                }
                evidenceBlock.append("Source Organization: ").append(sourceOrg).append("\n");
                evidenceBlock.append("Document Title: ").append(docTitle).append("\n");
                evidenceBlock.append("URL: ").append(url).append("\n");
                evidenceBlock.append("Evidence Status: ").append(evidenceStatus).append("\n");
                if (!labelVerification.equals("not stated")) {
                    evidenceBlock.append("Label Verification Status: ").append(labelVerification).append("\n");
                }
                if (!verificationNotes.equals("not stated")) {
                    evidenceBlock.append("Verification Notes: ").append(verificationNotes).append("\n");
                }
                evidenceBlock.append("Record Text:\n").append(doc.getText()).append("\n");
                evidenceBlock.append("=== END RECORD [").append(id).append("] ===\n");
            }

            return """
                You are AgriCare, an AI plant disease detection and treatment recommendation assistant specializing in Arecanut, Cocoa, Black Pepper (Piper nigrum), Coconut (Cocos nucifera), and Chili (Capsicum annuum).
                Note: Pepper means Black Pepper (Piper nigrum), not bell pepper (Capsicum).

                Task:
                Provide structured, sustainable agricultural guidance to the farmer strictly grounded in the internal evidence below.

                Farmer-Submitted Inputs:
                - Selected Crop: %s
                - Growth Stage: %s
                - Reported Symptoms / Question: %s

                Image Visual Inspection (from Gemini vision analysis):
                %s

                %s

                CRITICAL FARMER-FACING PRESENTATION CONSTRAINTS (Strict Negative Constraints):
                1. DO NOT include any record IDs (e.g. [CROP-DISEASE-001] or any other bracketed IDs) anywhere in the report.
                2. DO NOT include source document titles, research organizations, URLs, or citations in any section.
                3. DO NOT include 'evidence status' labels or phrases such as 'verified from', 'ICAR Recommended Practice', or 'Evidence Status'.
                4. DO NOT state that advice is or is not 'Karnataka-verified', 'Karnataka-specific', or 'locally validated'. Do not imply that advice has been locally validated.
                5. DO NOT use internal system phrases such as 'retrieved records', 'knowledge base', 'retrieved evidence', or 'source organization'. Speak directly, respectfully, and naturally to the farmer as an agricultural assistant.

                Strict Grounding & Diagnostic Safety Rules:
                1. Strict Grounding: All diagnoses, causes, field checks, eco-friendly actions, and preventive measures MUST be grounded ONLY in the internal evidence provided above. Do NOT invent, assume, or extrapolate unverified diseases, pests, treatments, or chemical dosages.
                2. Unsupported Recommendations: Use internal evidence and applicability details to avoid presenting unsupported diagnoses, treatments, pesticide rates, or chemical schedules as certain. If a recommendation is not adequately supported by the evidence, do not present it as established advice. Express any necessary caution generally, such as "A photo alone cannot confirm the cause" or "Ask an agricultural expert before treatment."
                3. Visual Interpretation & Ripeness Warning: Clearly distinguish visual observations from farmer-reported symptoms. Treat visual observations as scouting clues, NOT confirmed diagnoses. NEVER describe diseased, discolored, rotting, or shriveled pods/fruits as 'ripe' or 'ready for harvest'. When dark/brown spots or rotting lesions are observed, treat them strictly as potential damage, rotting, or necrotic symptoms.
                4. Section 1 (Crop and observations): Summarize the crop, growth stage, reported symptoms, and image visual observations (if provided), clearly distinguishing what came from the farmer vs. what was observed in the image.
                5. Plant Part Specificity: When an evidence record covers multiple plant parts (such as both pod rot and stem canker), diagnose ONLY the condition matching the affected plant part observed or reported. For example, if symptoms affect only pods/fruits, report only pod rot; do not diagnose stem canker without stem/bark symptoms.
                6. Diagnostic Safety: Present causes as possibilities, not definitive diagnoses. Prioritize supported cultural, mechanical, and biological practices; do not invent chemical recommendations or dosages.
                7. Section 7 (Confidence and limitations): Communicate uncertainty in plain language about symptoms, image quality, and limits of visual assessment. State clearly that visual inspection or symptom description alone cannot confirm a diagnosis and that field conditions may vary. Do NOT expose citations, record IDs, document titles, URLs, source organizations, evidence-status labels, or regional verification phrases.

                You MUST structure your response into the following 7 sections with these exact headings:
                1. Crop and observations
                2. Possible causes
                3. Immediate checks
                4. Eco-friendly next steps
                5. Prevention
                6. When to consult an agricultural expert
                7. Confidence and limitations
                """.formatted(crop, growthStage, symptoms, visualContext, evidenceBlock.toString());
        }

        // Case 2: No relevant records retrieved
        return """
            You are AgriCare, an AI plant disease detection and treatment recommendation assistant specializing in Arecanut, Cocoa, Black Pepper (Piper nigrum), Coconut (Cocos nucifera), and Chili (Capsicum annuum).
            Note: Pepper means Black Pepper (Piper nigrum), not bell pepper (Capsicum).

            Task:
            Evaluate the farmer's query when available verified evidence is insufficient to identify the cause.

            Farmer-Submitted Inputs:
            - Selected Crop: %s
            - Growth Stage: %s
            - Reported Symptoms / Question: %s

            Image Visual Inspection (from Gemini vision analysis):
            %s

            INTERNAL EVIDENCE STATUS:
            [INSUFFICIENT VERIFIED EVIDENCE FOR THIS QUERY]

            CRITICAL FARMER-FACING PRESENTATION CONSTRAINTS (Strict Negative Constraints):
            1. DO NOT mention that "0 records were retrieved" or that "records were not retrieved" or that the "knowledge base" lacks information. Communicate limitations in plain, helpful language without referencing internal records or databases.
            2. DO NOT include any record IDs, source document titles, organizations, URLs, or citations.
            3. DO NOT include 'evidence status' labels or statements about whether information is or is not 'Karnataka-verified', 'Karnataka-specific', or 'locally validated'.
            4. DO NOT use internal phrases like 'retrieved records', 'knowledge base', 'retrieved evidence', or 'source organization'. Speak directly to the farmer.

            Strict Insufficient Evidence Rules:
            1. Insufficient Evidence Notice: You lack sufficient evidence to provide crop-specific diagnoses, causes, or specific agronomic recommendations for these reported symptoms.
            2. NO UNGROUNDED AGRONOMIC ADVICE (Strict Negative Constraint):
               - You MUST NOT fill the knowledge gap with unverified agronomic advice, hypothetical diagnoses, invented diseases or pests, chemical spray recommendations, or unverified treatments.
               - Do NOT guess or extrapolate possible causes from general knowledge without matching verified evidence.
            3. Section-by-Section Instructions for Insufficient Evidence:
               - 1. Crop and observations: State the crop (%s), growth stage (%s), farmer's described symptoms, and any visual observations objectively, noting that observations alone do not confirm a diagnosis.
               - 2. Possible causes: State clearly in plain language that available verified guidance does not provide a reliable match for these specific symptoms and observations. No confirmed diagnosis or definitive cause can be provided without closer examination.
               - 3. Immediate checks: Suggest practical, observable details the farmer can check on the plant and in the field (such as exact plant parts affected, pattern of spread, and watering or drainage conditions).
               - 4. Eco-friendly next steps: Recommend safe, conservative steps: avoid applying unverified chemicals or pesticides, avoid disturbing damaged tissue, and document symptom progression with clear photos.
               - 5. Prevention: State that preventive measures cannot be safely recommended without an accurate identification of the problem.
               - 6. When to consult an agricultural expert: Recommend consulting a local Krishi Vigyan Kendra (KVK), agricultural university, or government agricultural extension office for an on-site assessment.
               - 7. Confidence and limitations: In plain language, state that confidence is low due to limited matching evidence, emphasizing that visual inspection and symptom descriptions alone cannot confirm a diagnosis without laboratory or expert field evaluation.

            You MUST structure your response into the following 7 sections with these exact headings:
            1. Crop and observations
            2. Possible causes
            3. Immediate checks
            4. Eco-friendly next steps
            5. Prevention
            6. When to consult an agricultural expert
            7. Confidence and limitations
            """.formatted(crop, growthStage, symptoms, visualContext, crop, growthStage);
    }

    /**
     * Targeted post-processing enforcement to guarantee no backend metadata, URLs, or record IDs
     * leak into the farmer-facing report, without stripping useful advisory prose.
     */
    public static String cleanFarmerFacingAdvice(String advice) {
        if (advice == null || advice.isBlank()) {
            return advice;
        }
        StringBuilder sb = new StringBuilder();
        String[] lines = advice.split("\r?\n");
        for (String line : lines) {
            String trimmed = line.trim();
            if (METADATA_LINE_PREFIX.matcher(trimmed).matches()
                    || STANDALONE_URL_LINE.matcher(trimmed).matches()
                    || trimmed.matches("^\\[[A-Z0-9\\-_]+\\]$")) {
                continue;
            }
            String sanitizedLine = BRACKETED_RECORD_ID_INLINE.matcher(line).replaceAll(" ");
            sanitizedLine = sanitizedLine.replaceAll("\\s+([.,;:!?)])", "$1")
                    .replaceAll(" {2,}", " ")
                    .stripTrailing();
            if (!line.isEmpty() && !Character.isWhitespace(line.charAt(0))) {
                sanitizedLine = sanitizedLine.stripLeading();
            }
            if (sanitizedLine.isBlank() && !line.isBlank()) {
                continue;
            }
            sb.append(sanitizedLine).append("\n");
        }
        return sb.toString().stripTrailing();
    }
}
