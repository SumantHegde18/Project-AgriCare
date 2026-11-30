# AgriCare

AgriCare is an AI-assisted plant disease detection and treatment recommendation system for **Arecanut, Cocoa, Black Pepper, Coconut, and Chili**. It combines text queries and crop/leaf image scanning with Google Gemini multimodal vision and retrieval-augmented generation (RAG) to produce structured, evidence-grounded advice.

## Features

- Text-based agricultural consultations
- Crop and leaf image scanning
- Visual inspection with Google Gemini (`gemini-3.5-flash-lite`)
- Structured seven-section advisory reports
- Crop-specific retrieval over a disk-cached Spring AI `SimpleVectorStore`
- SHA-256 corpus/model fingerprinting so cached embeddings load from disk with zero embedding API calls when unchanged
- CSV-only runtime knowledge base
- Separate coverage for diseases, cultivation, pests, nutrition, and irrigation
- Defensive cross-crop filtering
- Diagnostic uncertainty and expert-referral guidance
- Internal source metadata without exposing record IDs or citations to farmers
- Separate storage for evidence, applicability, and verification metadata
- JPEG, PNG, and WebP image validation with a 5 MB upload limit
- Responsive web interface built with Thymeleaf

## Technology Stack

- Java 21
- Spring Boot 4.1.2
- Spring AI 2.0.0 (Google GenAI Chat & Text Embeddings)
- `gemini-3.5-flash-lite` chat and multimodal vision model
- `gemini-embedding-2` (768 dimensions) text embedding model
- Apache Commons CSV 1.12.0
- Spring AI `SimpleVectorStore` with local JSON + SHA-256 disk cache
- Thymeleaf
- HTML, CSS, and JavaScript
- Maven
- JUnit 5 and Mockito

## Supported Crops

- Arecanut
- Cocoa
- Black Pepper (`Pepper` in API requests)
- Coconut
- Chili (`Chilli` is normalized to `Chili`)

## Knowledge Base

The runtime knowledge base contains 25 CSV resources and 97 records:

| Crop | Diseases | Cultivation | Pests | Nutrition | Irrigation |
|---|---:|---:|---:|---:|---:|
| Arecanut | 11 | 2 | 4 | 2 | 2 |
| Cocoa | 9 | 2 | 3 | 2 | 2 |
| Black Pepper | 7 | 2 | 2 | 2 | 2 |

The Commons CSV parser supports RFC 4180-style quoted fields, embedded commas, multiline values, header-based field mapping, pipe-separated guidance, malformed-row detection, and duplicate record-ID validation.

## How It Works

```text
Web browser
  -> Thymeleaf interface
  -> Spring Boot REST controller
  -> Text query or image upload
  -> Gemini multimodal visual inspection, if an image is supplied
  -> CSV knowledge-base indexing (persisted to .fieldwise-cache via SHA-256 fingerprint)
  -> Crop-filtered vector similarity search
  -> Gemini advisory generation (gemini-3.5-flash-lite)
  -> Seven-section farmer-facing report
```

Knowledge records are embedded into a Spring AI `SimpleVectorStore` at application startup and persisted locally under `.fieldwise-cache/` (`vector-store.json` + `vector-store.sha256`). On the very first cold boot (or whenever CSV files or the embedding model change), `KnowledgeBaseService` embeds records in rate-limited chunks of 12 with a 65-second pause between chunks (~4 minutes total) and 429 retry handling to respect Gemini's 15 RPM embedding quota. All subsequent restarts with unchanged CSVs and embedding model load directly from disk in under a second with zero embedding API calls. Retrieval is filtered by the selected crop, and a secondary check prevents cross-crop documents from reaching the advisory model.

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Render the web application |
| `POST` | `/api/chat` | Submit a text-based farming query |
| `POST` | `/api/scan` | Submit a crop query with an image |
| `GET` | `/setup/verify` | Verify the Gemini API setup |

### Text chat request

```json
{
  "crop": "Cocoa",
  "growthStage": "Fruiting",
  "symptoms": "Brown lesions are spreading across the pod."
}
```

### Image scan request

`POST /api/scan` uses multipart form data:

- `crop`
- `growthStage`
- `symptoms`
- `image`

## Run the Application

### Prerequisites

- Java 21
- Google Gemini API key (`GEMINI_API_KEY`)
- Maven Wrapper

Set your Gemini API key and start the application:

```powershell
$env:GEMINI_API_KEY="your-gemini-api-key"
.\mvnw.cmd spring-boot:run
```

Open:

```text
http://localhost:8080
```

## Test

Run the complete Maven test suite:

```powershell
.\mvnw.cmd test
```

The tests cover CSV parsing and metadata mapping, CSV-only corpus discovery, `SimpleVectorStore` disk caching and SHA-256 invalidation, crop-filtered retrieval, chat and scan controllers, vision prompts, image validation, RAG prompts, and application startup indexing.

## Safety and Limitations

AgriCare is a decision-support application, not a replacement for an agricultural professional. Its prompts and response filtering:

- Present possible causes rather than confirmed diagnoses
- Avoid unsupported pesticide doses or chemical schedules
- Do not expose internal record IDs, URLs, or source citations
- Distinguish visual observations from farmer-reported symptoms
- Recommend expert or extension-office consultation when evidence is insufficient
- Treat discoloration, lesions, rot, or shriveling as possible damage rather than ripeness

## Resume Summary

Developed AgriCare, a Java 21 and Spring AI plant disease detection and treatment recommendation platform for Arecanut, Cocoa, Black Pepper, Coconut, and Chili. Integrated Google Gemini multimodal vision and language models with a 97-record CSV knowledge base, crop-filtered RAG retrieval, SHA-256-cached `SimpleVectorStore` persistence, image scanning, structured reporting, and automated JUnit coverage.

## Resume Bullet

Built a Spring Boot agricultural assistant combining Google Gemini multimodal image analysis, RAG over a 97-record CSV knowledge base, disk-cached vector indexing, crop-specific retrieval, image validation, and structured advisory reports for Arecanut, Cocoa, Black Pepper, Coconut, and Chili.
