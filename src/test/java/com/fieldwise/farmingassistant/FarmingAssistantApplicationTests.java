package com.fieldwise.farmingassistant;

import com.fieldwise.farmingassistant.service.KnowledgeBaseService;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.EmbeddingResponse;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.context.TestConfiguration;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Primary;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

@SpringBootTest(properties = {
        "spring.ai.google.genai.api-key=test-api-key",
        "spring.ai.google.genai.embedding.api-key=test-api-key",
        "fieldwise.vectorstore.embedding-delay-ms=0"
})
class FarmingAssistantApplicationTests {

    @TempDir
    static Path tempCacheDir;

    @DynamicPropertySource
    static void registerProperties(DynamicPropertyRegistry registry) {
        registry.add("fieldwise.vectorstore.cache-dir", () -> tempCacheDir.toAbsolutePath().toString());
    }

    @TestConfiguration
    static class StubEmbeddingConfig {
        @Bean
        @Primary
        EmbeddingModel testEmbeddingModel() {
            return new EmbeddingModel() {
                @Override
                public EmbeddingResponse call(EmbeddingRequest request) {
                    throw new UnsupportedOperationException("Not needed for context startup test");
                }

                @Override
                public float[] embed(Document document) {
                    return new float[]{0.1f, 0.2f, 0.3f};
                }

                @Override
                public float[] embed(String text) {
                    return new float[]{0.1f, 0.2f, 0.3f};
                }
            };
        }
    }

    @Autowired
    private KnowledgeBaseService knowledgeBaseService;

    @Test
    void contextLoadsAndIndexesAll97CsvRecords() {
        assertTrue(knowledgeBaseService.isIndexed(), "Knowledge base should index cleanly on startup");
        assertEquals(97, knowledgeBaseService.getIndexedCount(), "All 97 CSV records should be indexed");
    }
}
