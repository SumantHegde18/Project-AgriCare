package com.fieldwise.farmingassistant.rag;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.core.io.Resource;
import org.springframework.stereotype.Component;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

/**
 * Module 5 — Parser for the AgriCare farming knowledge base.
 * Discovers and parses [RECORD-ID] ... --- text records as well as tabular CSV datasets.
 */
@Component
public class KnowledgeBaseParser {

    private static final Logger logger = LoggerFactory.getLogger(KnowledgeBaseParser.class);
    private static final Pattern RECORD_ID_PATTERN = Pattern.compile("^\\[([A-Z0-9\\-_]+)\\]", Pattern.MULTILINE);

    /**
     * Parses all provided resources (both TXT and CSV), ensuring no duplicate IDs across the corpus
     * and that the corpus is non-empty.
     */
    public List<KnowledgeRecord> parseAll(Resource[] resources) {
        if (resources == null || resources.length == 0) {
            throw new KnowledgeBaseParseException("Knowledge base corpus is empty: no resources found.");
        }

        List<KnowledgeRecord> allRecords = new ArrayList<>();
        Set<String> seenIds = new HashSet<>();

        for (Resource resource : resources) {
            String filename = resource.getFilename() != null ? resource.getFilename() : resource.getDescription();
            try {
                if (filename != null && filename.toLowerCase().endsWith(".csv")) {
                    try (InputStream is = resource.getInputStream()) {
                        List<KnowledgeRecord> csvRecords = parseCsv(is, filename, seenIds);
                        allRecords.addAll(csvRecords);
                    }
                } else {
                    String text;
                    try (BufferedReader reader = new BufferedReader(
                            new InputStreamReader(resource.getInputStream(), StandardCharsets.UTF_8))) {
                        text = reader.lines().collect(Collectors.joining("\n"));
                    }
                    List<KnowledgeRecord> records = parseContent(text, filename, seenIds);
                    allRecords.addAll(records);
                }
            } catch (KnowledgeBaseParseException e) {
                throw e;
            } catch (Exception e) {
                throw new KnowledgeBaseParseException("Failed to read knowledge resource: " + filename + " - " + e.getMessage(), e);
            }
        }

        if (allRecords.isEmpty()) {
            throw new KnowledgeBaseParseException("Knowledge base corpus is empty: 0 valid records found in provided resources.");
        }

        logger.info("Parsed {} total knowledge records across {} resources.", allRecords.size(), resources.length);
        return allRecords;
    }

    /**
     * Parses raw text content (single file or string) into knowledge records.
     */
    public List<KnowledgeRecord> parseContent(String content, String sourceDescription, Set<String> seenIds) {
        if (content == null || content.isBlank()) {
            return Collections.emptyList();
        }

        List<KnowledgeRecord> records = new ArrayList<>();
        // Split by delimiter '---' at start of line
        String[] chunks = content.split("(?m)^---\\s*$");

        for (int i = 0; i < chunks.length; i++) {
            String chunk = chunks[i].trim();
            if (chunk.isEmpty()) {
                continue;
            }

            KnowledgeRecord record = parseRecord(chunk, sourceDescription, seenIds);
            records.add(record);
        }

        return records;
    }

    /**
     * Parses an individual TXT record chunk.
     */
    public KnowledgeRecord parseRecord(String chunk, String sourceDescription, Set<String> seenIds) {
        Matcher idMatcher = RECORD_ID_PATTERN.matcher(chunk);
        if (!idMatcher.find()) {
            String preview = chunk.length() > 80 ? chunk.substring(0, 80) + "..." : chunk;
            throw new KnowledgeBaseParseException("Malformed record missing [RECORD-ID] in " + sourceDescription + ": " + preview);
        }

        String recordId = idMatcher.group(1).trim();
        if (recordId.isBlank()) {
            throw new KnowledgeBaseParseException("Empty record ID in " + sourceDescription);
        }

        if (seenIds != null) {
            if (seenIds.contains(recordId)) {
                throw new KnowledgeBaseParseException("Duplicate record ID detected: [" + recordId + "] in " + sourceDescription);
            }
            seenIds.add(recordId);
        }

        String crop = null;
        String topic = null;
        String applicableRegion = null;
        String sourceOrganization = null;
        String documentTitle = null;
        String url = null;
        List<String> evidenceStatuses = new ArrayList<>();
        Map<String, Object> extraMetadata = new HashMap<>();

        String[] lines = chunk.split("\r?\n");
        for (String rawLine : lines) {
            String line = rawLine.trim();
            String lower = line.toLowerCase();

            if (lower.startsWith("crop:")) {
                crop = line.substring(5).trim();
            } else if (lower.startsWith("topic:")) {
                topic = line.substring(6).trim();
            } else if (lower.startsWith("applicable region / conditions:")) {
                applicableRegion = line.substring(31).trim();
            } else if (lower.startsWith("applicable region:")) {
                if (applicableRegion == null) {
                    applicableRegion = line.substring(18).trim();
                }
            } else if (lower.startsWith("source organization:")) {
                sourceOrganization = line.substring(20).trim();
            } else if (lower.startsWith("document title:")) {
                documentTitle = line.substring(15).trim();
            } else if (lower.startsWith("url:")) {
                url = line.substring(4).trim();
            } else if (lower.startsWith("evidence status / scope:")) {
                evidenceStatuses.add(line.substring(24).trim());
            } else if (lower.startsWith("evidence status:")) {
                evidenceStatuses.add(line.substring(16).trim());
            } else if (lower.startsWith("causal organism:")) {
                extraMetadata.put("causalOrganism", line.substring(16).trim());
            } else if (lower.startsWith("growth stage:")) {
                extraMetadata.put("growthStage", line.substring(13).trim());
            }
        }

        // Validate required fields
        if (crop == null || crop.isBlank()) {
            throw new KnowledgeBaseParseException("Missing required field 'Crop' in record [" + recordId + "] (" + sourceDescription + ")");
        }
        if (topic == null || topic.isBlank()) {
            throw new KnowledgeBaseParseException("Missing required field 'Topic' in record [" + recordId + "] (" + sourceDescription + ")");
        }

        // Missing evidence status must mean "not stated", never "verified"
        String evidenceStatus = evidenceStatuses.isEmpty() ? "not stated" : String.join("; ", evidenceStatuses);

        applicableRegion = (applicableRegion != null && !applicableRegion.isBlank()) ? applicableRegion : "not stated";
        sourceOrganization = (sourceOrganization != null && !sourceOrganization.isBlank()) ? sourceOrganization : "not stated";
        documentTitle = (documentTitle != null && !documentTitle.isBlank()) ? documentTitle : "not stated";
        url = (url != null && !url.isBlank()) ? url : "not stated";

        String normalizedCrop = normalizeCrop(crop);

        Map<String, Object> metadata = new HashMap<>(extraMetadata);
        metadata.put("recordId", recordId);
        metadata.put("crop", normalizedCrop);
        metadata.put("topic", topic);
        metadata.put("applicableRegion", applicableRegion);
        metadata.put("sourceOrganization", sourceOrganization);
        metadata.put("documentTitle", documentTitle);
        metadata.put("url", url);
        metadata.put("evidenceStatus", evidenceStatus);

        return new KnowledgeRecord(
                recordId,
                normalizedCrop,
                topic,
                applicableRegion,
                sourceOrganization,
                documentTitle,
                url,
                evidenceStatus,
                chunk,
                metadata
        );
    }

    /**
     * Parses an input stream of CSV data into knowledge records.
     */
    public List<KnowledgeRecord> parseCsv(InputStream in, String sourceDescription, Set<String> seenIds) {
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
            return parseCsv(reader, sourceDescription, seenIds);
        } catch (KnowledgeBaseParseException e) {
            throw e;
        } catch (Exception e) {
            throw new KnowledgeBaseParseException("Failed to parse CSV resource " + sourceDescription + ": " + e.getMessage(), e);
        }
    }

    /**
     * Parses a Reader of RFC 4180 CSV data into knowledge records.
     */
    public List<KnowledgeRecord> parseCsv(Reader reader, String sourceDescription, Set<String> seenIds) {
        CSVFormat format = CSVFormat.DEFAULT.builder()
                .setHeader()
                .setSkipHeaderRecord(true)
                .setIgnoreSurroundingSpaces(true)
                .setTrim(true)
                .build();

        List<KnowledgeRecord> records = new ArrayList<>();

        try (CSVParser csvParser = format.parse(reader)) {
            Map<String, Integer> headerMap = csvParser.getHeaderMap();
            if (headerMap == null || headerMap.isEmpty()) {
                throw new KnowledgeBaseParseException("CSV file is empty or missing headers in " + sourceDescription);
            }

            // Map normalized header name (lowercase alphanumeric with underscores) to original header
            Map<String, String> normalizedHeaders = new HashMap<>();
            for (String originalHeader : headerMap.keySet()) {
                if (originalHeader != null) {
                    String normalized = originalHeader.trim().toLowerCase().replaceAll("[^a-z0-9]", "_");
                    normalizedHeaders.put(normalized, originalHeader);
                }
            }

            // Verify essential header concepts exist
            boolean hasRecordId = normalizedHeaders.containsKey("record_id") || normalizedHeaders.containsKey("id");
            boolean hasCrop = normalizedHeaders.containsKey("crop") || normalizedHeaders.containsKey("crop_name");
            boolean hasTopic = normalizedHeaders.containsKey("topic_name") || normalizedHeaders.containsKey("disorder_name")
                    || normalizedHeaders.containsKey("topic") || normalizedHeaders.containsKey("disorder") || normalizedHeaders.containsKey("title");

            if (!hasRecordId) {
                throw new KnowledgeBaseParseException("Missing required column header 'record_id' in " + sourceDescription);
            }
            if (!hasCrop) {
                throw new KnowledgeBaseParseException("Missing required column header 'crop' in " + sourceDescription);
            }
            if (!hasTopic) {
                throw new KnowledgeBaseParseException("Missing required column header for topic/disorder in " + sourceDescription);
            }

            for (CSVRecord record : csvParser) {
                if (!record.isConsistent()) {
                    throw new KnowledgeBaseParseException("Malformed row at line " + record.getRecordNumber()
                            + " (expected " + headerMap.size() + " columns, got " + record.size() + ") in " + sourceDescription);
                }

                // Check for completely blank row
                boolean allBlank = true;
                for (int i = 0; i < record.size(); i++) {
                    if (record.get(i) != null && !record.get(i).trim().isBlank()) {
                        allBlank = false;
                        break;
                    }
                }
                if (allBlank) {
                    throw new KnowledgeBaseParseException("Malformed blank row at line " + record.getRecordNumber() + " in " + sourceDescription);
                }

                String recordId = getField(record, normalizedHeaders, "record_id", "id");
                if (recordId.equals("not stated") || recordId.isBlank()) {
                    throw new KnowledgeBaseParseException("Row at line " + record.getRecordNumber()
                            + " has empty required record_id in " + sourceDescription);
                }

                if (seenIds != null) {
                    if (seenIds.contains(recordId)) {
                        throw new KnowledgeBaseParseException("Duplicate record ID detected: [" + recordId + "] in " + sourceDescription);
                    }
                    seenIds.add(recordId);
                }

                String rawCrop = getField(record, normalizedHeaders, "crop", "crop_name");
                if (rawCrop.equals("not stated") || rawCrop.isBlank()) {
                    throw new KnowledgeBaseParseException("Row for record [" + recordId + "] is missing required crop in " + sourceDescription);
                }

                String topic = getField(record, normalizedHeaders, "disorder_name", "topic_name", "topic", "disorder", "title");
                if (topic.equals("not stated") || topic.isBlank()) {
                    throw new KnowledgeBaseParseException("Row for record [" + recordId + "] is missing required topic in " + sourceDescription);
                }

                String botanicalName = getField(record, normalizedHeaders, "botanical_name", "scientific_name");
                String category = getField(record, normalizedHeaders, "category", "domain");
                String causalAgent = getField(record, normalizedHeaders, "causal_agent", "causal_organism", "pathogen", "nutrient", "pest");
                String taxonomyCaveat = getField(record, normalizedHeaders, "taxonomy_status_note", "taxonomy_note", "caveat");
                String affectedParts = getField(record, normalizedHeaders, "affected_parts", "plant_part", "parts_affected");
                String conditions = getField(record, normalizedHeaders, "peak_season_or_conditions", "target_stage_or_season", "growth_stage", "season", "conditions");
                String symptoms = getField(record, normalizedHeaders, "symptoms", "symptom", "description", "key_parameters_or_targets");
                String management = getField(record, normalizedHeaders, "management_suggestions", "guidance_details", "remedy_and_management", "management", "remedy");
                String sourcePublication = getField(record, normalizedHeaders, "source_publication", "document_title", "publication", "source");
                String sourceSection = getField(record, normalizedHeaders, "source_section", "section");
                String sourceUrl = getField(record, normalizedHeaders, "source_url", "url");
                String evidenceStatus = getField(record, normalizedHeaders, "evidence_status", "evidence_status_scope");
                String labelVerification = getField(record, normalizedHeaders, "label_verification_status", "label_verification");
                String verificationNotes = getField(record, normalizedHeaders, "verification_notes", "verification_note");

                String applicabilityScope = getField(record, normalizedHeaders, "applicability_scope", "applicability");
                String applicableRegion = getField(record, normalizedHeaders, "applicable_region", "region");

                // Determine Source Organization
                String sourceOrg = getField(record, normalizedHeaders, "source_organization", "organization");
                if (sourceOrg.equals("not stated")) {
                    if (sourcePublication.startsWith("ICAR-CPCRI") || sourcePublication.contains("ICAR-CPCRI")) {
                        sourceOrg = "ICAR-CPCRI";
                    } else if (sourcePublication.startsWith("ICAR-IISR") || sourcePublication.contains("ICAR-IISR")) {
                        sourceOrg = "ICAR-IISR";
                    } else if (sourcePublication.contains("KAU")) {
                        sourceOrg = "Kerala Agricultural University (KAU)";
                    } else if (sourcePublication.contains("TNAU")) {
                        sourceOrg = "Tamil Nadu Agricultural University (TNAU)";
                    } else if (!sourcePublication.equals("not stated")) {
                        sourceOrg = sourcePublication.split("[:\\-]")[0].trim();
                    }
                }

                String normalizedCrop = normalizeCrop(rawCrop);

                // Build structured record text preserving all row fields
                StringBuilder sb = new StringBuilder();
                sb.append("[").append(recordId).append("]\n");
                sb.append("Crop: ").append(normalizedCrop).append("\n");
                sb.append("Topic: ").append(topic).append("\n");
                sb.append("Category: ").append(category).append("\n");
                sb.append("Botanical Name: ").append(botanicalName).append("\n");
                sb.append("Affected Parts: ").append(affectedParts).append("\n");
                sb.append("Peak Conditions: ").append(conditions).append("\n");
                sb.append("Observable Symptoms:\n").append(symptoms).append("\n");
                sb.append("Management:\n").append(management).append("\n");
                sb.append("Source Organization: ").append(sourceOrg).append("\n");
                sb.append("Document Title: ").append(sourcePublication).append("\n");
                sb.append("Source Section: ").append(sourceSection).append("\n");
                sb.append("URL: ").append(sourceUrl).append("\n");
                sb.append("Evidence Status: ").append(evidenceStatus).append("\n");
                sb.append("Label Verification Status: ").append(labelVerification).append("\n");
                sb.append("Verification Notes: ").append(verificationNotes).append("\n");
                sb.append("Applicability Scope: ").append(applicabilityScope).append("\n");
                sb.append("Applicable Region: ").append(applicableRegion).append("\n");
                sb.append("Taxonomy/Caveat: ").append(taxonomyCaveat).append("\n");
                sb.append("---\n");
                String content = sb.toString();

                Map<String, Object> metadata = new HashMap<>();
                metadata.put("recordId", recordId);
                metadata.put("crop", normalizedCrop);
                metadata.put("topic", topic);
                metadata.put("category", category);
                metadata.put("botanicalName", botanicalName);
                metadata.put("affectedParts", affectedParts);
                metadata.put("peakConditions", conditions);
                metadata.put("causalAgent", causalAgent);
                metadata.put("labelVerificationStatus", labelVerification);
                metadata.put("verificationNotes", verificationNotes);
                metadata.put("applicabilityScope", applicabilityScope);
                metadata.put("applicableRegion", applicableRegion);
                metadata.put("taxonomyCaveat", taxonomyCaveat);
                metadata.put("sourceSection", sourceSection);
                metadata.put("sourceOrganization", sourceOrg);
                metadata.put("documentTitle", sourcePublication);
                metadata.put("url", sourceUrl);
                metadata.put("evidenceStatus", evidenceStatus);
                if (!conditions.equals("not stated")) {
                    metadata.put("growthStage", conditions);
                }

                records.add(new KnowledgeRecord(
                        recordId,
                        normalizedCrop,
                        topic,
                        applicableRegion,
                        sourceOrg,
                        sourcePublication,
                        sourceUrl,
                        evidenceStatus,
                        content,
                        metadata
                ));
            }
        } catch (KnowledgeBaseParseException e) {
            throw e;
        } catch (Exception e) {
            throw new KnowledgeBaseParseException("Failed to parse CSV in " + sourceDescription + ": " + e.getMessage(), e);
        }

        return records;
    }

    private String getField(CSVRecord record, Map<String, String> normalizedHeaders, String... candidateKeys) {
        for (String candidate : candidateKeys) {
            String originalHeader = normalizedHeaders.get(candidate);
            if (originalHeader != null && record.isSet(originalHeader)) {
                String val = record.get(originalHeader);
                if (val != null && !val.trim().isBlank()) {
                    return val.trim();
                }
            }
        }
        return "not stated";
    }

    private String normalizeCrop(String rawCrop) {
        if (rawCrop == null) return "";
        String trimmed = rawCrop.trim();
        if (trimmed.equalsIgnoreCase("Arecanut")) return "Arecanut";
        if (trimmed.equalsIgnoreCase("Cocoa")) return "Cocoa";
        if (trimmed.equalsIgnoreCase("Pepper") || trimmed.equalsIgnoreCase("Black Pepper")) return "Pepper";
        if (trimmed.equalsIgnoreCase("Coconut") || trimmed.equalsIgnoreCase("Coco Nut")) return "Coconut";
        if (trimmed.equalsIgnoreCase("Chili") || trimmed.equalsIgnoreCase("Chilli")) return "Chili";
        return trimmed;
    }
}
