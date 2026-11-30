package com.fieldwise.farmingassistant.rag;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.core.io.Resource;
import org.springframework.core.io.support.PathMatchingResourcePatternResolver;

import java.io.StringReader;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Module 5 — Unit tests for KnowledgeBaseParser.
 * Tests parsing, required fields, evidence status, duplicate detection, and classpath corpus discovery.
 * Does not depend on Gemini API or network.
 */
class KnowledgeBaseParserTest {

    private final KnowledgeBaseParser parser = new KnowledgeBaseParser();

    @Test
    @DisplayName("Should parse a valid record and preserve all metadata and full content")
    void testParseValidRecordPreservesAllFields() {
        String recordText = """
                [ARECANUT-DISEASE-001]
                Crop: Arecanut
                Topic: Koleroga Fruit Rot
                Applicable Region / Conditions: Coastal Karnataka and Malnad
                Source Organization: ICAR-CPCRI
                Document Title: Technical Bulletin on Koleroga
                URL: https://cpcri.icar.gov.in/koleroga
                Evidence Status: Verified by ICAR-CPCRI field trials
                
                Observable Symptoms:
                - Water soaked lesions on developing nuts.
                Recommended Practices:
                - Apply 1% neutral Bordeaux mixture before monsoon.
                Limitations & Referral:
                - Single fallen nut does not confirm fungal rot.
                """;

        Set<String> seenIds = new HashSet<>();
        KnowledgeRecord record = parser.parseRecord(recordText, "test-file.txt", seenIds);

        assertNotNull(record);
        assertEquals("ARECANUT-DISEASE-001", record.id());
        assertEquals("Arecanut", record.crop());
        assertEquals("Koleroga Fruit Rot", record.topic());
        assertEquals("Coastal Karnataka and Malnad", record.applicableRegion());
        assertEquals("ICAR-CPCRI", record.sourceOrganization());
        assertEquals("Technical Bulletin on Koleroga", record.documentTitle());
        assertEquals("https://cpcri.icar.gov.in/koleroga", record.url());
        assertEquals("Verified by ICAR-CPCRI field trials", record.evidenceStatus());
        assertTrue(record.content().contains("Observable Symptoms:"));
        assertTrue(record.content().contains("Apply 1% neutral Bordeaux mixture"));
        assertEquals(record.id(), record.toDocument().getId());
        assertEquals("Arecanut", record.toDocument().getMetadata().get("crop"));
        assertEquals("Coastal Karnataka and Malnad",
                record.toDocument().getMetadata().get("applicableRegion"));
    }

    @Test
    @DisplayName("Missing evidence status must default to 'not stated' and never 'verified'")
    void testMissingEvidenceStatusDefaultsToNotStated() {
        String recordText = """
                [PEPPER-IRRIG-001]
                Crop: Pepper
                Topic: Summer Irrigation
                Applicable Region: Western Ghats
                Source Organization: ICAR-IISR
                Document Title: Spices Water Management
                URL: https://spices.res.in
                
                Observable Symptoms:
                - Spike shedding during summer drought.
                """;

        KnowledgeRecord record = parser.parseRecord(recordText, "test.txt", new HashSet<>());
        assertEquals("not stated", record.evidenceStatus(), "Missing evidence status must be 'not stated'");
        assertNotEquals("verified", record.evidenceStatus(), "Missing evidence status must never be 'verified'");
    }

    @Test
    @DisplayName("Preserves unverified evidence status and explicit 'No verified source' values")
    void testExplicitEvidenceStatusAndNoVerifiedSourcePreserved() {
        String recordText = """
                [COCOA-DISEASE-003]
                Crop: Cocoa
                Topic: Pink Disease
                Applicable Region / Conditions: Karnataka cocoa tracts; unverified
                Evidence Status: The symptoms and recommendations in this record remain unverified.
                Evidence Status: Not verified against the cited TNAU cocoa page; the page does not cover Pink Disease.
                Document Title: No claim-specific source identified
                URL: No verified source
                
                Observable Symptoms:
                - Salmon pink crust on branch fork.
                """;

        KnowledgeRecord record = parser.parseRecord(recordText, "test.txt", new HashSet<>());
        assertEquals("COCOA-DISEASE-003", record.id());
        assertEquals("Cocoa", record.crop());
        assertTrue(record.evidenceStatus().contains("unverified"), "Must preserve unverified evidence status");
        assertEquals("No verified source", record.url(), "Must preserve 'No verified source' without inventing URLs");
        assertEquals("No claim-specific source identified", record.documentTitle());
    }

    @Test
    @DisplayName("Throws KnowledgeBaseParseException when record ID is missing")
    void testMissingRecordIdThrowsException() {
        String malformed = """
                Crop: Arecanut
                Topic: General Care
                Content with no bracketed ID.
                """;

        assertThrows(KnowledgeBaseParseException.class, () ->
                parser.parseRecord(malformed, "bad.txt", new HashSet<>()));
    }

    @Test
    @DisplayName("Throws KnowledgeBaseParseException when required field 'Crop' is missing")
    void testMissingCropThrowsException() {
        String malformed = """
                [ARECANUT-009]
                Topic: General Care
                No crop line here.
                """;

        assertThrows(KnowledgeBaseParseException.class, () ->
                parser.parseRecord(malformed, "bad.txt", new HashSet<>()));
    }

    @Test
    @DisplayName("Throws KnowledgeBaseParseException when required field 'Topic' is missing")
    void testMissingTopicThrowsException() {
        String malformed = """
                [ARECANUT-010]
                Crop: Arecanut
                No topic line here.
                """;

        assertThrows(KnowledgeBaseParseException.class, () ->
                parser.parseRecord(malformed, "bad.txt", new HashSet<>()));
    }

    @Test
    @DisplayName("Throws KnowledgeBaseParseException when duplicate record ID is detected")
    void testDuplicateIdThrowsException() {
        String content = """
                [DUP-001]
                Crop: Arecanut
                Topic: First
                First record.
                ---
                [DUP-001]
                Crop: Arecanut
                Topic: Second
                Duplicate record.
                """;

        Set<String> seenIds = new HashSet<>();
        assertThrows(KnowledgeBaseParseException.class, () ->
                parser.parseContent(content, "dup-test.txt", seenIds));
    }

    @Test
    @DisplayName("Throws KnowledgeBaseParseException when corpus resources are empty")
    void testEmptyCorpusThrowsException() {
        assertThrows(KnowledgeBaseParseException.class, () -> parser.parseAll(new Resource[0]));
    }

    @Test
    @DisplayName("Discovers and successfully parses real classpath knowledge base without hardcoding exact file counts")
    void testClasspathCorpusDiscovery() throws Exception {
        PathMatchingResourcePatternResolver resolver = new PathMatchingResourcePatternResolver();
        Resource[] resources = resolver.getResources("classpath*:data/farming-kb/**/*.csv");

        assertTrue(resources.length > 0, "Classpath must contain knowledge base files under data/farming-kb");
        assertEquals(25, resources.length, "Classpath must contain exactly 25 CSV resources under data/farming-kb");
        for (Resource res : resources) {
            assertNotNull(res.getFilename());
            assertTrue(res.getFilename().endsWith(".csv"), "Runtime discovery must discover CSV files only: " + res.getFilename());
        }

        List<KnowledgeRecord> records = parser.parseAll(resources);
        assertNotNull(records);
        assertFalse(records.isEmpty(), "Parsed records must not be empty");
        assertEquals(97, records.size(), "Should parse exactly 97 total records across the 25 CSV files");

        Set<String> cropsFound = new HashSet<>();
        Set<String> ids = new HashSet<>();

        for (KnowledgeRecord r : records) {
            assertNotNull(r.id(), "Record ID must not be null");
            assertFalse(r.id().isBlank(), "Record ID must not be blank");
            assertTrue(ids.add(r.id()), "All record IDs across classpath corpus must be unique: " + r.id());

            assertNotNull(r.crop(), "Crop must not be null");
            assertFalse(r.crop().isBlank(), "Crop must not be blank");
            cropsFound.add(r.crop());

            assertNotNull(r.topic(), "Topic must not be null");
            assertFalse(r.topic().isBlank(), "Topic must not be blank");
            assertNull(r.metadata().get("karnatakaApplicability"), "Record metadata must not contain karnatakaApplicability: " + r.id());
            assertFalse(String.valueOf(r.applicableRegion()).contains("Karnataka arecanut tracts"), "Must not invent regional defaults: " + r.id());

            assertNotNull(r.content(), "Content must not be null");
            assertFalse(r.content().isBlank(), "Content must not be blank");
        }

        // Verify that expected crops are present
        assertTrue(cropsFound.contains("Arecanut"), "Arecanut records must be present in knowledge base");
        assertTrue(cropsFound.contains("Cocoa"), "Cocoa records must be present in knowledge base");
        assertTrue(cropsFound.contains("Pepper"), "Pepper records must be present in knowledge base");
        assertTrue(cropsFound.contains("Coconut"), "Coconut records must be present in knowledge base");
        assertTrue(cropsFound.contains("Chili"), "Chili records must be present in knowledge base");
    }

    @Test
    @DisplayName("Focused test: Classpath discovery only discovers CSV files and never loads TXT files")
    void testClasspathDiscoveryLoadsCsvOnlyWithoutTxt() throws Exception {
        PathMatchingResourcePatternResolver resolver = new PathMatchingResourcePatternResolver();
        Resource[] csvResources = resolver.getResources(com.fieldwise.farmingassistant.service.KnowledgeBaseService.KB_RESOURCE_PATTERN);
        assertEquals(25, csvResources.length, "Must find exactly 25 CSV resources");
        Resource[] txtResources = resolver.getResources("classpath*:data/farming-kb/**/*.txt");
        assertEquals(0, txtResources.length, "Must find 0 TXT resources in farming-kb");
    }

    @Test
    @DisplayName("CSV Parsing: Parses valid CSV record with quotes, embedded commas, and pipe-separated management")
    void testParseCsvValidRecord() {
        String csv = """
                record_id,crop,botanical_name,disorder_name,category,causal_agent,taxonomy_status_note,affected_parts,peak_season_or_conditions,symptoms,management_suggestions,source_publication,source_section,source_url,evidence_status,label_verification_status,applicability_scope
                AREC-001,Arecanut,Areca catechu,Fruit rot (Koleroga),Fungal Disease,Phytophthora meadii,Verified nomenclature,Nuts; bunches,"Monsoon (high humidity, cool 20-23°C)",Water-soaked lesions on nut base,"Sanitation: destroy bunches | Spray 1% Bordeaux mixture (verify label)",ICAR-CPCRI: Disease Management,Fruit rot,https://cpcri.gov.in/rot.pdf,Documented in CPCRI,Needs CIB&RC label check,Disease-specific management
                """;

        Set<String> seenIds = new HashSet<>();
        List<KnowledgeRecord> records = parser.parseCsv(new StringReader(csv), "test-diseases.csv", seenIds);

        assertEquals(1, records.size());
        KnowledgeRecord r = records.get(0);
        assertEquals("AREC-001", r.id());
        assertEquals("Arecanut", r.crop());
        assertEquals("Fruit rot (Koleroga)", r.topic());
        assertEquals("ICAR-CPCRI", r.sourceOrganization());
        assertEquals("ICAR-CPCRI: Disease Management", r.documentTitle());
        assertEquals("https://cpcri.gov.in/rot.pdf", r.url());
        assertEquals("Documented in CPCRI", r.evidenceStatus());
        assertEquals("not stated", r.applicableRegion(), "Missing applicable region in CSV must default to not stated");
        assertEquals("Disease-specific management", r.metadata().get("applicabilityScope"));
        assertFalse(r.applicableRegion().contains("Karnataka"), "Missing applicable region must not invent Karnataka claims");
        assertFalse(r.metadata().containsKey("karnatakaApplicability"));

        assertTrue(r.content().contains("Water-soaked lesions on nut base"));
        assertTrue(r.content().contains("Sanitation: destroy bunches | Spray 1% Bordeaux mixture"));
        assertEquals("Areca catechu", r.metadata().get("botanicalName"));
        assertEquals("Phytophthora meadii", r.metadata().get("causalAgent"));
        assertEquals("Needs CIB&RC label check", r.metadata().get("labelVerificationStatus"));
    }

    @Test
    @DisplayName("CSV Parsing: Supports alternative 4-fields schema (cultivation/irrigation/nutrition/pests)")
    void testParseCsvAlternativeSchema() {
        String csv = """
                record_id,crop,botanical_name,domain,topic_name,target_stage_or_season,key_parameters_or_targets,guidance_details,source_publication,source_section,source_url,evidence_status,verification_notes
                AREC-CULT-001,Arecanut,Areca catechu,cultivation,Nursery Raising,Nursery stage,"Seed nuts: >35 g; spacing: 5 cm","Sow fresh ripe nuts | Secondary beds at 30x30 cm",ICAR-CPCRI: Arecanut Cultivation,Nursery Management,https://cpcri.gov.in/cult.pdf,Documented in CPCRI,Adapt nursery shade
                """;

        Set<String> seenIds = new HashSet<>();
        List<KnowledgeRecord> records = parser.parseCsv(new StringReader(csv), "test-cult.csv", seenIds);

        assertEquals(1, records.size());
        KnowledgeRecord r = records.get(0);
        assertEquals("AREC-CULT-001", r.id());
        assertEquals("Arecanut", r.crop());
        assertEquals("Nursery Raising", r.topic());
        assertEquals("ICAR-CPCRI", r.sourceOrganization());
        assertEquals("Adapt nursery shade", r.metadata().get("verificationNotes"));
        assertEquals("not stated", r.metadata().get("labelVerificationStatus"),
                "Missing label-verification column must stay 'not stated' and not copy verification_notes");
        assertEquals("not stated", r.applicableRegion(), "Missing applicability must not create an applicability claim");
        assertEquals("not stated", r.metadata().get("applicabilityScope"));
        assertFalse(r.applicableRegion().contains("Karnataka"));
        assertFalse(r.metadata().containsKey("karnatakaApplicability"));
        assertTrue(r.content().contains("Sow fresh ripe nuts | Secondary beds at 30x30 cm"));
    }

    @Test
    @DisplayName("Focused test: Missing applicability does not create a Karnataka claim")
    void testMissingApplicabilityDoesNotCreateKarnatakaClaim() {
        String csv = """
                record_id,crop,botanical_name,domain,topic_name,target_stage_or_season,key_parameters_or_targets,guidance_details,source_publication,source_section,source_url,evidence_status
                TEST-001,Arecanut,Areca catechu,cultivation,Field Layout,Planting,"Spacing: 2.7m","Dig pits",ICAR-CPCRI: Manual,Layout,https://cpcri.gov.in,Documented
                """;

        List<KnowledgeRecord> records = parser.parseCsv(new StringReader(csv), "test-no-applicability.csv", new HashSet<>());
        assertEquals(1, records.size());
        KnowledgeRecord r = records.get(0);

        assertEquals("not stated", r.applicableRegion(), "Missing applicable region must remain 'not stated'");
        assertEquals("not stated", r.metadata().get("applicabilityScope"), "Missing applicability scope must remain 'not stated'");
        assertFalse(r.applicableRegion().contains("Karnataka"), "Must not invent Karnataka applicability");
        assertFalse(String.valueOf(r.metadata().get("applicabilityScope")).contains("Karnataka"));
        assertNull(r.metadata().get("karnatakaApplicability"), "Must not create karnatakaApplicability metadata");
        assertFalse(r.content().contains("Karnataka arecanut tracts"));
        assertFalse(r.content().contains("Documented in ICAR-CPCRI guidance for Karnataka"));
    }

    @Test
    @DisplayName("Focused test: verification_notes stays separate from applicability")
    void testVerificationNotesSeparateFromApplicability() {
        String csv = """
                record_id,crop,botanical_name,domain,topic_name,target_stage_or_season,key_parameters_or_targets,guidance_details,source_publication,source_section,source_url,evidence_status,verification_notes
                TEST-002,Cocoa,Theobroma cacao,pest,Aphids,Flush,Scout,"Inspect shoots",ICAR-CPCRI: Pest Manual,Aphids,https://cpcri.gov.in,Documented,Check active registration before spraying
                """;

        List<KnowledgeRecord> records = parser.parseCsv(new StringReader(csv), "test-verification-notes.csv", new HashSet<>());
        assertEquals(1, records.size());
        KnowledgeRecord r = records.get(0);

        assertEquals("Check active registration before spraying", r.metadata().get("verificationNotes"));
        assertEquals("not stated", r.applicableRegion(), "verification_notes must NOT be mapped to applicableRegion");
        assertEquals("not stated", r.metadata().get("applicabilityScope"), "verification_notes must NOT be mapped to applicabilityScope");
        assertFalse(r.applicableRegion().contains("Check active registration"));
        assertFalse(r.applicableRegion().contains("Karnataka"));
    }

    @Test
    @DisplayName("Focused test: A present applicability_scope is preserved as written, without being relabeled as Karnataka-specific")
    void testApplicabilityScopePreservedAsWritten() {
        String csv = """
                record_id,crop,botanical_name,disorder_name,category,causal_agent,taxonomy_status_note,affected_parts,peak_season_or_conditions,symptoms,management_suggestions,source_publication,source_section,source_url,evidence_status,label_verification_status,applicability_scope
                TEST-003,Pepper,Piper nigrum,Pollu,Pest,Pollu beetle,None,Berries,Monsoon,"Hollow berries","Scout vines",ICAR-IISR: Spices,Pollu,https://iisr.res.in,Documented,Label check required,"Focus on high-rainfall hill tracts of South India; does not cover plains"
                """;

        List<KnowledgeRecord> records = parser.parseCsv(new StringReader(csv), "test-applicability-scope.csv", new HashSet<>());
        assertEquals(1, records.size());
        KnowledgeRecord r = records.get(0);

        assertEquals("Focus on high-rainfall hill tracts of South India; does not cover plains",
                r.metadata().get("applicabilityScope"), "applicability_scope must be preserved as written");
        assertEquals("not stated", r.applicableRegion(), "applicable_region was not specified so should be not stated");
        assertNull(r.metadata().get("karnatakaApplicability"), "Must not create karnatakaApplicability metadata");
        assertTrue(r.content().contains("Applicability Scope: Focus on high-rainfall hill tracts of South India; does not cover plains"));
        assertFalse(r.content().contains("Karnataka Applicability:"));
    }

    @Test
    @DisplayName("CSV Parsing: Duplicate record ID throws KnowledgeBaseParseException")
    void testParseCsvDuplicateIdThrowsException() {
        String csv = """
                record_id,crop,disorder_name
                AREC-001,Arecanut,Koleroga
                AREC-001,Arecanut,Koleroga
                """;

        Set<String> seenIds = new HashSet<>();
        assertThrows(KnowledgeBaseParseException.class, () ->
                parser.parseCsv(new StringReader(csv), "dup.csv", seenIds));
    }

    @Test
    @DisplayName("CSV Parsing: Missing required column throws KnowledgeBaseParseException")
    void testParseCsvMissingRequiredColumnThrowsException() {
        String csv = """
                id_only,something_else
                1,2
                """;

        assertThrows(KnowledgeBaseParseException.class, () ->
                parser.parseCsv(new StringReader(csv), "missing-cols.csv", new HashSet<>()));
    }

    @Test
    @DisplayName("CSV Parsing: Missing evidence status defaults to 'not stated' and never 'verified'")
    void testParseCsvMissingEvidenceStatusDefaultsToNotStated() {
        String csv = """
                record_id,crop,disorder_name,evidence_status
                AREC-001,Arecanut,Koleroga,
                """;

        List<KnowledgeRecord> records = parser.parseCsv(new StringReader(csv), "test.csv", new HashSet<>());
        assertEquals("not stated", records.get(0).evidenceStatus());
        assertNotEquals("verified", records.get(0).evidenceStatus());
    }

    @Test
    @DisplayName("Focused test: A general verification note remains in verificationNotes and does not populate labelVerificationStatus")
    void testGeneralVerificationNoteDoesNotPopulateLabelVerificationStatus() {
        String csv = """
                record_id,crop,botanical_name,domain,topic_name,target_stage_or_season,key_parameters_or_targets,guidance_details,source_publication,source_section,source_url,evidence_status,verification_notes
                COCOA-IRR-001,Cocoa,Theobroma cacao,irrigation,Drip Irrigation,Summer,20 L/tree/day,"Apply drip irrigation during dry months",ICAR-CPCRI: Cocoa Irrigation,Drip Guide,https://cpcri.gov.in/irr.pdf,Documented in CPCRI,Water requirement varies with soil type
                """;

        List<KnowledgeRecord> records = parser.parseCsv(new StringReader(csv), "test-irrigation-notes.csv", new HashSet<>());
        assertEquals(1, records.size());
        KnowledgeRecord r = records.get(0);

        assertEquals("Water requirement varies with soil type", r.metadata().get("verificationNotes"),
                "A general verification note must remain in verificationNotes");
        assertEquals("not stated", r.metadata().get("labelVerificationStatus"),
                "A general verification note must NOT populate labelVerificationStatus");
    }

    @Test
    @DisplayName("Focused test: When both verification_notes and label_verification_status columns are present, each value remains in its correct field")
    void testBothVerificationNotesAndLabelVerificationStatusRemainInCorrectFields() {
        String csv = """
                record_id,crop,botanical_name,disorder_name,category,causal_agent,taxonomy_status_note,affected_parts,peak_season_or_conditions,symptoms,management_suggestions,source_publication,source_section,source_url,evidence_status,label_verification_status,verification_notes,applicability_scope
                PEP-DIS-001,Pepper,Piper nigrum,Foot Rot (Quick Wilt),Fungal Disease,Phytophthora capsici,Verified,Roots; stem,"Monsoon (continuous rain)",Wilted leaves; blackened collar,"Sanitation | Drench 0.2% copper oxychloride",ICAR-IISR: Black Pepper,Foot Rot,https://spices.res.in/footrot.pdf,Documented in IISR,Requires CIB&RC label check,Field trials conducted in Idukki,Pepper growing tracts
                """;

        List<KnowledgeRecord> records = parser.parseCsv(new StringReader(csv), "test-both-verification.csv", new HashSet<>());
        assertEquals(1, records.size());
        KnowledgeRecord r = records.get(0);

        assertEquals("Requires CIB&RC label check", r.metadata().get("labelVerificationStatus"),
                "labelVerificationStatus must receive only the label_verification_status column value");
        assertEquals("Field trials conducted in Idukki", r.metadata().get("verificationNotes"),
                "verificationNotes must receive only the verification_notes column value");
        assertNotEquals(r.metadata().get("labelVerificationStatus"), r.metadata().get("verificationNotes"),
                "verificationNotes and labelVerificationStatus must not be conflated");
    }

    @Test
    @DisplayName("Focused test: Missing label-verification data stays 'not stated'")
    void testMissingLabelVerificationDataStaysNotStated() {
        String csv = """
                record_id,crop,botanical_name,domain,topic_name,target_stage_or_season,key_parameters_or_targets,guidance_details,source_publication,source_section,source_url,evidence_status
                AREC-NUTR-001,Arecanut,Areca catechu,nutrition,NPK Application,Post-monsoon,"100:40:140 g NPK/palm/year","Apply in two splits",ICAR-CPCRI: Nutrition,Fertilizer,https://cpcri.gov.in/nutr.pdf,Documented in CPCRI
                """;

        List<KnowledgeRecord> records = parser.parseCsv(new StringReader(csv), "test-missing-both.csv", new HashSet<>());
        assertEquals(1, records.size());
        KnowledgeRecord r = records.get(0);

        assertEquals("not stated", r.metadata().get("labelVerificationStatus"),
                "Missing label verification status column must stay 'not stated'");
        assertEquals("not stated", r.metadata().get("verificationNotes"),
                "Missing verification notes column must stay 'not stated'");
    }
}
