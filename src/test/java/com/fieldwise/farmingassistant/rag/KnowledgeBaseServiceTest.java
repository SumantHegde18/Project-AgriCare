package com.fieldwise.farmingassistant.rag;

import com.fieldwise.farmingassistant.service.GeminiApiException;
import com.fieldwise.farmingassistant.service.KnowledgeBaseService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.api.io.TempDir;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.SimpleVectorStore;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.core.io.FileSystemResource;
import org.springframework.core.io.Resource;
import org.springframework.core.io.support.ResourcePatternResolver;
import org.springframework.http.HttpStatus;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.*;

/**
 * Unit tests for KnowledgeBaseService.
 * Tests crop-filtered retrieval, cross-crop prevention, SHA-256 SimpleVectorStore disk caching,
 * CSV-only discovery, and Gemini error handling.
 */
@ExtendWith(MockitoExtension.class)
class KnowledgeBaseServiceTest {

    @Mock
    private VectorStore vectorStore;

    @Mock
    private KnowledgeBaseParser parser;

    private KnowledgeBaseService knowledgeBaseService;

    @BeforeEach
    void setUp() {
        knowledgeBaseService = new KnowledgeBaseService(vectorStore, parser);
    }

    @Test
    @DisplayName("Should retrieve documents strictly matching requested crop with full metadata and sources")
    void testCropFilteredRetrievalWithSources() {
        knowledgeBaseService.setIndexed(true, 97);

        Document docAreca = new Document(
                "ARECANUT-DISEASE-001",
                "Koleroga details and sanitation guidance.",
                Map.of(
                        "recordId", "ARECANUT-DISEASE-001",
                        "crop", "Arecanut",
                        "topic", "Fruit Rot / Koleroga / Mahali",
                        "sourceOrganization", "ICAR-CPCRI",
                        "documentTitle", "Koleroga (Mahali) of Arecanut, Extension Folder 17",
                        "url", "https://cpcri.gov.in/filemgr/webfs/publication/ext17.pdf",
                        "evidenceStatus", "Documented in ICAR-CPCRI"
                )
        );
        when(vectorStore.similaritySearch(any(SearchRequest.class))).thenReturn(List.of(docAreca));

        List<Document> results = knowledgeBaseService.retrieveEvidence("Arecanut", "Fruiting", "Fruit drop and rotting", 3);

        assertNotNull(results);
        assertEquals(1, results.size());
        Document resultDoc = results.get(0);
        assertEquals("Arecanut", resultDoc.getMetadata().get("crop"));
        assertEquals("ARECANUT-DISEASE-001", resultDoc.getId());
        assertEquals("Koleroga (Mahali) of Arecanut, Extension Folder 17", resultDoc.getMetadata().get("documentTitle"));
        assertEquals("ICAR-CPCRI", resultDoc.getMetadata().get("sourceOrganization"));
        assertEquals("Documented in ICAR-CPCRI", resultDoc.getMetadata().get("evidenceStatus"));

        ArgumentCaptor<SearchRequest> captor = ArgumentCaptor.forClass(SearchRequest.class);
        verify(vectorStore).similaritySearch(captor.capture());
        SearchRequest request = captor.getValue();
        assertFalse(request.getQuery().contains("Karnataka"), "Search query must not force Karnataka prefix");
        assertTrue(request.getQuery().contains("Arecanut"));
        assertTrue(request.hasFilterExpression(), "SearchRequest must have a crop filter expression");
    }

    @Test
    @DisplayName("Should return empty list cleanly when vector store returns no matching records")
    void testNoRelevantResultsReturnsEmptyList() {
        knowledgeBaseService.setIndexed(true, 97);

        when(vectorStore.similaritySearch(any(SearchRequest.class))).thenReturn(List.of());

        List<Document> results = knowledgeBaseService.retrieveEvidence("Pepper", "Vegetative", "Unknown rare symptoms", 3);

        assertNotNull(results, "Results must never be null");
        assertTrue(results.isEmpty(), "Must return an empty list when no relevant records match");
    }

    @Test
    @DisplayName("Should include crop, stage, and symptoms in semantic search query without forced region")
    void testRetrievalQueryIncludesCropStageAndSymptomsWithoutForcedRegion() {
        knowledgeBaseService.setIndexed(true, 97);
        Document arecaDoc = new Document("ARECANUT-DISEASE-001", "Koleroga details", Map.of("crop", "Arecanut"));
        when(vectorStore.similaritySearch(any(SearchRequest.class))).thenReturn(List.of(arecaDoc));

        knowledgeBaseService.retrieveEvidence("Arecanut", "Fruiting", "Nuts are falling", 3);

        ArgumentCaptor<SearchRequest> captor = ArgumentCaptor.forClass(SearchRequest.class);
        verify(vectorStore).similaritySearch(captor.capture());
        String query = captor.getValue().getQuery();
        assertFalse(query.contains("Karnataka"), "Search query must not force Karnataka prefix");
        assertTrue(query.contains("Arecanut"));
        assertTrue(query.contains("Fruiting"));
        assertTrue(query.contains("Nuts are falling"));
    }

    @Test
    @DisplayName("Should prevent cross-crop results even if vector store returns mixed documents")
    void testPreventionOfCrossCropResults() {
        knowledgeBaseService.setIndexed(true, 97);

        Document arecaDoc = new Document("ARECANUT-001", "Areca details", Map.of("crop", "Arecanut"));
        Document cocoaDoc = new Document("COCOA-001", "Cocoa details", Map.of("crop", "Cocoa"));
        Document pepperDoc = new Document("PEPPER-001", "Pepper details", Map.of("crop", "Pepper"));

        when(vectorStore.similaritySearch(any(SearchRequest.class)))
                .thenReturn(List.of(arecaDoc, cocoaDoc, pepperDoc));

        List<Document> arecaResults = knowledgeBaseService.retrieveEvidence("Arecanut", "Fruiting", "Fruit drop", 3);
        assertEquals(1, arecaResults.size(), "Only Arecanut documents must be retained");
        assertEquals("Arecanut", arecaResults.get(0).getMetadata().get("crop"));
        assertEquals("ARECANUT-001", arecaResults.get(0).getId());

        List<Document> pepperResults = knowledgeBaseService.retrieveEvidence("Pepper", "Flowering", "Pollination", 3);
        assertEquals(1, pepperResults.size(), "Only Pepper documents must be retained");
        assertEquals("Pepper", pepperResults.get(0).getMetadata().get("crop"));
        assertEquals("PEPPER-001", pepperResults.get(0).getId());
    }

    @Test
    @DisplayName("Should throw GeminiApiException when Gemini embedding indexing failed")
    void testUnavailableEmbeddingThrowsActionableException() {
        knowledgeBaseService.setIndexingError(
                "Gemini API key is missing. Set the GEMINI_API_KEY environment variable and restart the application.",
                HttpStatus.SERVICE_UNAVAILABLE);

        GeminiApiException ex = assertThrows(GeminiApiException.class, () ->
                knowledgeBaseService.retrieveEvidence("Cocoa", "Flowering", "Pod wilt", 3));

        assertEquals(HttpStatus.SERVICE_UNAVAILABLE, ex.getStatus());
        assertTrue(ex.getMessage().contains("GEMINI_API_KEY"), "Must contain actionable API key message");
    }

    @Test
    @DisplayName("Should translate 429 quota error during similaritySearch into GeminiApiException")
    void testQuotaExceededDuringSearchThrows429() {
        knowledgeBaseService.setIndexed(true, 97);
        when(vectorStore.similaritySearch(any(SearchRequest.class)))
                .thenThrow(new RuntimeException("429 RESOURCE_EXHAUSTED: Embedding quota exceeded"));

        GeminiApiException ex = assertThrows(GeminiApiException.class, () ->
                knowledgeBaseService.retrieveEvidence("Cocoa", "Fruiting", "Black pod", 3));

        assertEquals(HttpStatus.TOO_MANY_REQUESTS, ex.getStatus());
        assertTrue(ex.getMessage().contains("429"));
    }

    @Test
    @DisplayName("Should throw IllegalStateException when unindexed")
    void testUnindexedStoreThrowsException() {
        assertThrows(IllegalStateException.class, () ->
                knowledgeBaseService.retrieveEvidence("Pepper", "Vegetative", "Leaf yellowing", 3));
    }

    @Test
    @DisplayName("Should provide crop-filtered corpus evidence while startup indexing is still in progress")
    void testCorpusFallbackDuringStartup(@TempDir Path tempDir) throws Exception {
        Path csvPath = tempDir.resolve("startup-fallback.csv");
        Files.writeString(csvPath, """
                record_id,crop,botanical_name,disorder_name,category,affected_parts,peak_season_or_conditions,symptoms,management_suggestions,source_publication,source_section,source_url,evidence_status
                AREC-FALLBACK-001,Arecanut,Areca catechu,Fruit rot,Fungal Disease,Nuts,Monsoon,Water-soaked lesions on nuts,Remove fallen nuts,ICAR-CPCRI,Rot,https://cpcri.gov.in,Documented
                """, StandardCharsets.UTF_8);

        ResourcePatternResolver resolver = mock(ResourcePatternResolver.class);
        when(resolver.getResources(KnowledgeBaseService.KB_RESOURCE_PATTERN))
                .thenReturn(new Resource[]{new FileSystemResource(csvPath)});

        KnowledgeBaseService fallbackService = new KnowledgeBaseService(
                vectorStore, new KnowledgeBaseParser(), resolver);
        fallbackService.indexOnStartup();
        fallbackService.setIndexed(false, 0);

        List<Document> evidence = fallbackService.retrieveEvidence(
                "Arecanut", "Fruiting", "Fruit rot", 3);
        assertEquals(1, evidence.size());
        assertEquals("AREC-FALLBACK-001", evidence.get(0).getId());
        assertEquals("Arecanut", evidence.get(0).getMetadata().get("crop"));
    }

    @Test
    @DisplayName("Runtime discovery requests CSV resources only and never loads TXT files")
    void testRuntimeDiscoveryRequestsOnlyCsvResources() throws Exception {
        ResourcePatternResolver mockResolver = mock(ResourcePatternResolver.class);
        when(mockResolver.getResources(KnowledgeBaseService.KB_RESOURCE_PATTERN))
                .thenReturn(new Resource[0]);

        KnowledgeBaseService serviceWithMockResolver = new KnowledgeBaseService(vectorStore, parser, mockResolver);
        serviceWithMockResolver.indexOnStartup();

        verify(mockResolver).getResources(KnowledgeBaseService.KB_RESOURCE_PATTERN);
        verify(mockResolver, never()).getResources(argThat(p -> p != null && p.contains(".txt")));
    }

    @Test
    @DisplayName("SimpleVectorStore disk cache saves embeddings on first startup and loads with 0 embedding API calls on restart")
    void testSimpleVectorStoreDiskCacheHitAndInvalidation(@TempDir Path tempDir) throws Exception {
        Path kbDir = tempDir.resolve("farming-kb");
        Files.createDirectories(kbDir);
        Path csvPath = kbDir.resolve("arecanut-diseases.csv");
        Files.writeString(csvPath, """
                record_id,crop,botanical_name,disorder_name,category,affected_parts,peak_season_or_conditions,symptoms,management_suggestions,source_publication,source_section,source_url,evidence_status
                AREC-TEST-001,Arecanut,Areca catechu,Fruit rot,Fungal Disease,Nuts,Monsoon,Water-soaked lesions on nuts,Remove fallen nuts,ICAR-CPCRI,Rot,https://cpcri.gov.in,Documented
                """, StandardCharsets.UTF_8);

        Path cacheDir = tempDir.resolve("cache");

        EmbeddingModel mockEmbeddingModel = mock(EmbeddingModel.class);
        when(mockEmbeddingModel.embed(any(Document.class))).thenReturn(new float[]{1.0f, 0.0f, 0.0f});
        when(mockEmbeddingModel.embed(anyString())).thenReturn(new float[]{1.0f, 0.0f, 0.0f});

        ResourcePatternResolver resolver = mock(ResourcePatternResolver.class);
        when(resolver.getResources(KnowledgeBaseService.KB_RESOURCE_PATTERN))
                .thenAnswer(inv -> new Resource[]{new FileSystemResource(csvPath)});

        KnowledgeBaseParser realParser = new KnowledgeBaseParser();

        // First startup: cache miss -> embeds 1 document and saves cache + SHA-256 hash
        SimpleVectorStore store1 = SimpleVectorStore.builder(mockEmbeddingModel).build();
        KnowledgeBaseService service1 = new KnowledgeBaseService(
                store1, realParser, resolver, cacheDir, "gemini-embedding-2", 768);
        service1.indexOnStartup();

        assertTrue(service1.isIndexed());
        assertEquals(1, service1.getIndexedCount());
        assertFalse(service1.isLoadedFromCache(), "First startup should generate embeddings");
        assertTrue(Files.isRegularFile(cacheDir.resolve(KnowledgeBaseService.CACHE_JSON_FILENAME)));
        assertTrue(Files.isRegularFile(cacheDir.resolve(KnowledgeBaseService.CACHE_HASH_FILENAME)));
        verify(mockEmbeddingModel, times(1)).embed(any(Document.class));

        // Second startup with unchanged CSV and model: cache hit -> 0 document embedding calls
        clearInvocations(mockEmbeddingModel);
        SimpleVectorStore store2 = SimpleVectorStore.builder(mockEmbeddingModel).build();
        KnowledgeBaseService service2 = new KnowledgeBaseService(
                store2, realParser, resolver, cacheDir, "gemini-embedding-2", 768);
        service2.indexOnStartup();

        assertTrue(service2.isIndexed());
        assertEquals(1, service2.getIndexedCount());
        assertTrue(service2.isLoadedFromCache(), "Second startup must load from disk cache");
        verify(mockEmbeddingModel, never()).embed(any(Document.class));

        // Query retrieval uses cached vectors and never triggers corpus re-embedding
        List<Document> retrieved = service2.retrieveEvidence("Arecanut", "Fruiting", "Water-soaked lesions on nuts", 3);
        assertEquals(1, retrieved.size());
        assertEquals("AREC-TEST-001", retrieved.get(0).getId());
        verify(mockEmbeddingModel, never()).embed(any(Document.class));

        // Third startup with changed embedding model -> fingerprint mismatch -> re-embeds & updates cache
        clearInvocations(mockEmbeddingModel);
        SimpleVectorStore store3 = SimpleVectorStore.builder(mockEmbeddingModel).build();
        KnowledgeBaseService service3 = new KnowledgeBaseService(
                store3, realParser, resolver, cacheDir, "gemini-embedding-3", 768);
        service3.indexOnStartup();

        assertTrue(service3.isIndexed());
        assertFalse(service3.isLoadedFromCache(), "Model change must invalidate cache and re-embed");
        verify(mockEmbeddingModel, times(1)).embed(any(Document.class));

        // Fourth startup with modified CSV content -> fingerprint mismatch -> re-embeds & updates cache
        clearInvocations(mockEmbeddingModel);
        Files.writeString(csvPath, """
                record_id,crop,botanical_name,disorder_name,category,affected_parts,peak_season_or_conditions,symptoms,management_suggestions,source_publication,source_section,source_url,evidence_status
                AREC-TEST-001,Arecanut,Areca catechu,Fruit rot,Fungal Disease,Nuts,Monsoon,Water-soaked dark lesions on immature nuts,Remove and destroy fallen nuts,ICAR-CPCRI,Rot,https://cpcri.gov.in,Documented
                """, StandardCharsets.UTF_8);

        SimpleVectorStore store4 = SimpleVectorStore.builder(mockEmbeddingModel).build();
        KnowledgeBaseService service4 = new KnowledgeBaseService(
                store4, realParser, resolver, cacheDir, "gemini-embedding-3", 768);
        service4.indexOnStartup();

        assertTrue(service4.isIndexed());
        assertFalse(service4.isLoadedFromCache(), "CSV edit must invalidate cache and re-embed");
        verify(mockEmbeddingModel, times(1)).embed(any(Document.class));
    }

    @Test
    @DisplayName("Cold-cache indexing processes >12 documents in 12-doc chunks with rate-limit pauses and persists cache")
    void testChunkedRateLimitedIndexing(@TempDir Path tempDir) throws Exception {
        Path kbDir = tempDir.resolve("farming-kb");
        Files.createDirectories(kbDir);
        Path csvPath = kbDir.resolve("arecanut-many.csv");

        StringBuilder csv = new StringBuilder();
        csv.append("record_id,crop,botanical_name,disorder_name,category,affected_parts,peak_season_or_conditions,symptoms,management_suggestions,source_publication,source_section,source_url,evidence_status\n");
        for (int i = 1; i <= 25; i++) {
            csv.append(String.format(
                    "AREC-CHUNK-%03d,Arecanut,Areca catechu,Disorder %d,Fungal Disease,Nuts,Monsoon,Symptom %d,Remedy %d,ICAR-CPCRI,Section,https://cpcri.gov.in,Documented%n",
                    i, i, i, i));
        }
        Files.writeString(csvPath, csv.toString(), StandardCharsets.UTF_8);

        Path cacheDir = tempDir.resolve("cache");
        EmbeddingModel mockEmbeddingModel = mock(EmbeddingModel.class);
        when(mockEmbeddingModel.embed(any(Document.class))).thenReturn(new float[]{1.0f, 0.0f, 0.0f});

        ResourcePatternResolver resolver = mock(ResourcePatternResolver.class);
        when(resolver.getResources(KnowledgeBaseService.KB_RESOURCE_PATTERN))
                .thenReturn(new Resource[]{new FileSystemResource(csvPath)});

        List<Long> recordedSleeps = new ArrayList<>();
        SimpleVectorStore store = SimpleVectorStore.builder(mockEmbeddingModel).build();

        // Use recording sleeper with 65000ms configured delay to verify exact chunk pacing without real waiting
        KnowledgeBaseService service = new KnowledgeBaseService(
                store, new KnowledgeBaseParser(), resolver, cacheDir,
                "gemini-embedding-2", 768,
                12, 65_000L, 3, recordedSleeps::add);
        service.indexOnStartup();

        assertTrue(service.isIndexed());
        assertEquals(25, service.getIndexedCount());
        assertFalse(service.isLoadedFromCache());
        verify(mockEmbeddingModel, times(25)).embed(any(Document.class));
        assertEquals(List.of(65_000L, 65_000L), recordedSleeps,
                "25 docs in chunks of 12 must pause twice (after 12 and 24), not after final doc");
        assertTrue(Files.isRegularFile(cacheDir.resolve(KnowledgeBaseService.CACHE_JSON_FILENAME)));
        assertTrue(Files.isRegularFile(cacheDir.resolve(KnowledgeBaseService.CACHE_HASH_FILENAME)));

        // Also verify 0ms delay constructor runs with 0 sleeps
        Path zeroDelayCacheDir = tempDir.resolve("cache-zero-delay");
        List<Long> zeroSleeps = new ArrayList<>();
        SimpleVectorStore zeroStore = SimpleVectorStore.builder(mockEmbeddingModel).build();
        KnowledgeBaseService zeroDelayService = new KnowledgeBaseService(
                zeroStore, new KnowledgeBaseParser(), resolver, zeroDelayCacheDir,
                "gemini-embedding-2", 768,
                12, 0L, 3, zeroSleeps::add);
        zeroDelayService.indexOnStartup();

        assertTrue(zeroDelayService.isIndexed());
        assertEquals(25, zeroDelayService.getIndexedCount());
        assertTrue(zeroSleeps.isEmpty(), "0ms delay must not call sleeper");
    }

    @Test
    @DisplayName("Cold-cache indexing retries transient 429 RESOURCE_EXHAUSTED up to 3 times and succeeds")
    void testRetryOnTransient429ThenSucceed(@TempDir Path tempDir) throws Exception {
        Path kbDir = tempDir.resolve("farming-kb");
        Files.createDirectories(kbDir);
        Path csvPath = kbDir.resolve("cocoa-retry.csv");
        Files.writeString(csvPath, """
                record_id,crop,botanical_name,disorder_name,category,affected_parts,peak_season_or_conditions,symptoms,management_suggestions,source_publication,source_section,source_url,evidence_status
                COCO-RETRY-001,Cocoa,Theobroma cacao,Black pod,Fungal Disease,Pods,Monsoon,Dark lesion,Sanitation,ICAR-CPCRI,Pods,https://cpcri.gov.in,Documented
                """, StandardCharsets.UTF_8);

        Path cacheDir = tempDir.resolve("cache");
        AtomicInteger attempts = new AtomicInteger(0);
        EmbeddingModel mockEmbeddingModel = mock(EmbeddingModel.class);
        when(mockEmbeddingModel.embed(any(Document.class))).thenAnswer(inv -> {
            if (attempts.incrementAndGet() <= 2) {
                throw new RuntimeException("429 RESOURCE_EXHAUSTED: Rate limit exceeded");
            }
            return new float[]{0.5f, 0.5f, 0.0f};
        });

        ResourcePatternResolver resolver = mock(ResourcePatternResolver.class);
        when(resolver.getResources(KnowledgeBaseService.KB_RESOURCE_PATTERN))
                .thenReturn(new Resource[]{new FileSystemResource(csvPath)});

        List<Long> recordedSleeps = new ArrayList<>();
        SimpleVectorStore store = SimpleVectorStore.builder(mockEmbeddingModel).build();
        KnowledgeBaseService service = new KnowledgeBaseService(
                store, new KnowledgeBaseParser(), resolver, cacheDir,
                "gemini-embedding-2", 768,
                12, 65_000L, 3, recordedSleeps::add);

        service.indexOnStartup();

        assertTrue(service.isIndexed());
        assertEquals(1, service.getIndexedCount());
        assertEquals(3, attempts.get(), "Should succeed on 3rd attempt after 2 retries");
        assertEquals(List.of(65_000L, 65_000L), recordedSleeps);
        assertTrue(Files.isRegularFile(cacheDir.resolve(KnowledgeBaseService.CACHE_JSON_FILENAME)));
    }

    @Test
    @DisplayName("Cold-cache indexing fails with 429 GeminiApiException after exhausting 3 retries without saving partial cache")
    void testPersistent429FailsAfterThreeRetries(@TempDir Path tempDir) throws Exception {
        Path kbDir = tempDir.resolve("farming-kb");
        Files.createDirectories(kbDir);
        Path csvPath = kbDir.resolve("pepper-fail.csv");
        Files.writeString(csvPath, """
                record_id,crop,botanical_name,disorder_name,category,affected_parts,peak_season_or_conditions,symptoms,management_suggestions,source_publication,source_section,source_url,evidence_status
                PEPR-FAIL-001,Black Pepper,Piper nigrum,Quick wilt,Fungal Disease,Roots,Monsoon,Wilting,Drainage,ICAR-IISR,Wilt,https://spices.res.in,Documented
                """, StandardCharsets.UTF_8);

        Path cacheDir = tempDir.resolve("cache");
        AtomicInteger attempts = new AtomicInteger(0);
        EmbeddingModel mockEmbeddingModel = mock(EmbeddingModel.class);
        when(mockEmbeddingModel.embed(any(Document.class))).thenAnswer(inv -> {
            attempts.incrementAndGet();
            throw new RuntimeException("429 RESOURCE_EXHAUSTED: Quota exceeded");
        });

        ResourcePatternResolver resolver = mock(ResourcePatternResolver.class);
        when(resolver.getResources(KnowledgeBaseService.KB_RESOURCE_PATTERN))
                .thenReturn(new Resource[]{new FileSystemResource(csvPath)});

        List<Long> recordedSleeps = new ArrayList<>();
        SimpleVectorStore store = SimpleVectorStore.builder(mockEmbeddingModel).build();
        KnowledgeBaseService service = new KnowledgeBaseService(
                store, new KnowledgeBaseParser(), resolver, cacheDir,
                "gemini-embedding-2", 768,
                12, 0L, 3, recordedSleeps::add);

        service.indexOnStartup();

        assertFalse(service.isIndexed());
        assertEquals(4, attempts.get(), "1 initial attempt + 3 retries = 4 total attempts");
        assertFalse(Files.exists(cacheDir.resolve(KnowledgeBaseService.CACHE_JSON_FILENAME)),
                "Partial/failed indexing must not persist vector-store.json");

        GeminiApiException ex = assertThrows(GeminiApiException.class, () ->
                service.retrieveEvidence("Pepper", "Vegetative", "Wilting", 3));
        assertEquals(HttpStatus.TOO_MANY_REQUESTS, ex.getStatus());
    }
}
