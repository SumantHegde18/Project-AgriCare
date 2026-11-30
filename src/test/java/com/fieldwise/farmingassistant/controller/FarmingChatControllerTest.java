package com.fieldwise.farmingassistant.controller;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fieldwise.farmingassistant.model.FarmingChatRequest;
import com.fieldwise.farmingassistant.service.GeminiAdvisoryService;
import com.fieldwise.farmingassistant.service.GeminiApiException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.setup.MockMvcBuilders;

import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

/**
 * Focused unit tests for FarmingChatController.
 * Tests valid crops, unsupported crops, invalid/missing fields, and Gemini API failure handling.
 * Does NOT depend on live Gemini API or network.
 */
@ExtendWith(MockitoExtension.class)
class FarmingChatControllerTest {

    private MockMvc mockMvc;

    @Mock
    private GeminiAdvisoryService advisoryService;

    @InjectMocks
    private FarmingChatController farmingChatController;

    private final ObjectMapper objectMapper = new ObjectMapper();

    @BeforeEach
    void setUp() {
        mockMvc = MockMvcBuilders.standaloneSetup(farmingChatController).build();
    }

    @Test
    @DisplayName("Should return 200 OK with advice for valid crop Arecanut")
    void testValidCropArecanut() throws Exception {
        String mockAdvice = "1. Crop and observations\nArecanut yellowing.\n2. Possible causes\nNutrient imbalance.";
        when(advisoryService.generateFarmingAdvice(eq("Arecanut"), eq("Vegetative"), eq("Leaves are turning yellow")))
                .thenReturn(mockAdvice);

        FarmingChatRequest request = new FarmingChatRequest("Arecanut", "Vegetative", "Leaves are turning yellow");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("SUCCESS"))
                .andExpect(jsonPath("$.crop").value("Arecanut"))
                .andExpect(jsonPath("$.growthStage").value("Vegetative"))
                .andExpect(jsonPath("$.response").value(mockAdvice));
    }

    @Test
    @DisplayName("Should return 200 OK for valid crop Cocoa (case-insensitive)")
    void testValidCropCocoaCaseInsensitive() throws Exception {
        when(advisoryService.generateFarmingAdvice(eq("Cocoa"), anyString(), anyString()))
                .thenReturn("Cocoa advice");

        FarmingChatRequest request = new FarmingChatRequest("cocoa", "Fruiting", "Black pods observed");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("SUCCESS"))
                .andExpect(jsonPath("$.crop").value("Cocoa"));
    }

    @Test
    @DisplayName("Should return 200 OK for valid crop Pepper")
    void testValidCropPepper() throws Exception {
        when(advisoryService.generateFarmingAdvice(eq("Pepper"), anyString(), anyString()))
                .thenReturn("Pepper advice");

        FarmingChatRequest request = new FarmingChatRequest("Pepper", "Flowering", "Spike shedding observed");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("SUCCESS"))
                .andExpect(jsonPath("$.crop").value("Pepper"));
    }

    @Test
    @DisplayName("Should return 200 OK for valid crop Coconut")
    void testValidCropCoconut() throws Exception {
        when(advisoryService.generateFarmingAdvice(eq("Coconut"), anyString(), anyString()))
                .thenReturn("Coconut advice");

        FarmingChatRequest request = new FarmingChatRequest("Coconut", "Fruiting", "Yellowing fronds observed");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.crop").value("Coconut"));
    }

    @Test
    @DisplayName("Should return 200 OK for valid crop Chili")
    void testValidCropChili() throws Exception {
        when(advisoryService.generateFarmingAdvice(eq("Chili"), anyString(), anyString()))
                .thenReturn("Chili advice");

        FarmingChatRequest request = new FarmingChatRequest("Chilli", "Vegetative", "Leaf curl observed");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.crop").value("Chili"));
    }

    @Test
    @DisplayName("Should return 400 Bad Request for unsupported crop Tomato")
    void testUnsupportedCropTomato() throws Exception {
        FarmingChatRequest request = new FarmingChatRequest("Tomato", "Vegetative", "Yellow curl leaves");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Unsupported crop: 'Tomato'. AgriCare supports Arecanut, Cocoa, Black Pepper, Coconut, and Chili."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request for unsupported crop Wheat")
    void testUnsupportedCropWheat() throws Exception {
        FarmingChatRequest request = new FarmingChatRequest("Wheat", "Seedling", "Brown rust on leaves");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Unsupported crop: 'Wheat'. AgriCare supports Arecanut, Cocoa, Black Pepper, Coconut, and Chili."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request for null crop")
    void testNullCrop() throws Exception {
        FarmingChatRequest request = new FarmingChatRequest(null, "Vegetative", "Leaves turning yellow");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Crop must not be blank."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request for blank crop")
    void testBlankCrop() throws Exception {
        FarmingChatRequest request = new FarmingChatRequest("   ", "Vegetative", "Leaves turning yellow");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Crop must not be blank."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request for null growthStage")
    void testNullGrowthStage() throws Exception {
        FarmingChatRequest request = new FarmingChatRequest("Arecanut", null, "Leaves turning yellow");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Growth stage must not be blank."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request for blank growthStage")
    void testBlankGrowthStage() throws Exception {
        FarmingChatRequest request = new FarmingChatRequest("Arecanut", "   ", "Leaves turning yellow");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Growth stage must not be blank."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request for null symptoms")
    void testNullSymptoms() throws Exception {
        FarmingChatRequest request = new FarmingChatRequest("Arecanut", "Vegetative", null);

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Symptoms must not be blank."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request for blank symptoms")
    void testBlankSymptoms() throws Exception {
        FarmingChatRequest request = new FarmingChatRequest("Arecanut", "Vegetative", "   ");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Symptoms must not be blank."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request when crop exceeds maximum length")
    void testCropExceedsMaxLength() throws Exception {
        String longCrop = "A".repeat(51);
        FarmingChatRequest request = new FarmingChatRequest(longCrop, "Vegetative", "Yellow leaves");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Crop name exceeds maximum length of 50 characters."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request when growthStage exceeds maximum length")
    void testGrowthStageExceedsMaxLength() throws Exception {
        String longStage = "S".repeat(51);
        FarmingChatRequest request = new FarmingChatRequest("Arecanut", longStage, "Yellow leaves");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Growth stage exceeds maximum length of 50 characters."));
    }

    @Test
    @DisplayName("Should return 400 Bad Request when symptoms exceed maximum length")
    void testSymptomsExceedsMaxLength() throws Exception {
        String longSymptoms = "X".repeat(2001);
        FarmingChatRequest request = new FarmingChatRequest("Arecanut", "Vegetative", longSymptoms);

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Symptoms exceed maximum length of 2000 characters."));
    }

    @Test
    @DisplayName("Should return 503 SERVICE_UNAVAILABLE when Gemini API key is missing or API is unavailable")
    void testGeminiUnavailable() throws Exception {
        when(advisoryService.generateFarmingAdvice(eq("Arecanut"), eq("Vegetative"), eq("Leaves are yellow")))
                .thenThrow(new GeminiApiException(
                        "Gemini API key is missing. Set the GEMINI_API_KEY environment variable and restart the application.",
                        HttpStatus.SERVICE_UNAVAILABLE));

        FarmingChatRequest request = new FarmingChatRequest("Arecanut", "Vegetative", "Leaves are yellow");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Gemini API key is missing. Set the GEMINI_API_KEY environment variable and restart the application."));
    }

    @Test
    @DisplayName("Should return 429 TOO_MANY_REQUESTS when Gemini quota is exceeded")
    void testGeminiRateLimit() throws Exception {
        when(advisoryService.generateFarmingAdvice(eq("Arecanut"), eq("Vegetative"), eq("Leaves are yellow")))
                .thenThrow(new GeminiApiException(
                        "Gemini API rate limit or quota exceeded (429). Please wait a moment and try again.",
                        HttpStatus.TOO_MANY_REQUESTS));

        FarmingChatRequest request = new FarmingChatRequest("Arecanut", "Vegetative", "Leaves are yellow");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isTooManyRequests())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Gemini API rate limit or quota exceeded (429). Please wait a moment and try again."));
    }

    @Test
    @DisplayName("Should return 500 INTERNAL_SERVER_ERROR for unexpected runtime exceptions")
    void testUnexpectedException() throws Exception {
        when(advisoryService.generateFarmingAdvice(eq("Arecanut"), eq("Vegetative"), eq("Leaves are yellow")))
                .thenThrow(new RuntimeException("Something broke unexpectedly"));

        FarmingChatRequest request = new FarmingChatRequest("Arecanut", "Vegetative", "Leaves are yellow");

        mockMvc.perform(post("/api/chat")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isInternalServerError())
                .andExpect(jsonPath("$.status").value("ERROR"))
                .andExpect(jsonPath("$.error").value("Failed to generate farming advice: Something broke unexpectedly"));
    }
}
