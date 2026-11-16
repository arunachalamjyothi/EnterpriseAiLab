using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.Connectors.OpenAI;

const string chatModelId = "llama3.2:1b"; // Match your local Ollama chat model

// 1. Setup Semantic Kernel pointing to local Ollama
var httpClient = new HttpClient { BaseAddress = new Uri("http://localhost:11434/v1") };
var builder = Kernel.CreateBuilder();
builder.AddOpenAIChatCompletion(
    modelId: chatModelId,
    apiKey: "local-ollama",
    httpClient: httpClient
);

Kernel kernel = builder.Build();

Console.ForegroundColor = ConsoleColor.Cyan;
Console.WriteLine("================================================================");
Console.WriteLine("  Day 12: Context Construction & Grounded Prompt Engineering    ");
Console.WriteLine("================================================================\n");
Console.ResetColor();

// 2. Top-3 Reranked Chunks carried forward from Day 11 Cross-Encoder Reranker
var rerankedTop3 = new List<RerankedChunk>
{
    new("DOC-07", 7, 0.96, "A one-time $300 home-office hardware stipend is reimbursable for orthopedic seating or monitors, applicable strictly to full-time remote staff—hybrid staff are ineligible."),
    new("DOC-03", 3, 0.65, "Hybrid work schedules allow employees to work from home up to two days per week with manager approval."),
    new("DOC-04", 4, 0.52, "Standing desks and ergonomic chairs in the Chennai and Bengaluru offices are assigned on a hot-desking basis.")
};

// 3. Context Construction: Wrap chunks with explicit Document ID provenance tags
var contextBuilder = new StringBuilder();
foreach (var chunk in rerankedTop3)
{
    contextBuilder.AppendLine($"");
    contextBuilder.AppendLine(chunk.Text);
    contextBuilder.AppendLine();
}
string formattedContext = contextBuilder.ToString().Trim();

Console.WriteLine("--- Injected Grounded Context Block ---");
Console.ForegroundColor = ConsoleColor.DarkGray;
Console.WriteLine(formattedContext);
Console.ResetColor();
Console.WriteLine("---------------------------------------\n");

// 4. Enterprise Grounded RAG Prompt Template (from your Day 12 plan)
var promptTemplate = """
    You are an enterprise technical policy assistant. Answer the user question strictly using the provided context chunks.
    Do NOT use external knowledge or assumptions.
    If the answer cannot be directly deduced from the context, state: 'No verified policy found.' in the "answer" field, set "citations" to [], and set "confidence" to "Low".

    Context:
    {{$context}}

    User Question: {{$input}}

    Output Format (Respond ONLY with valid JSON, no markdown backticks):
    {
      "answer": "string",
      "citations": ["docId_pageNumber"],
      "confidence": "High | Medium | Low"
    }
    """;

// 5. Enforce Deterministic Inference & JSON Output Mode
var executionSettings = new OpenAIPromptExecutionSettings
{
    Temperature = 0.0,
    TopP = 0.1,
    MaxTokens = 250,
    ResponseFormat = "json_object"
};

var groundedRagFunction = kernel.CreateFunctionFromPrompt(promptTemplate, executionSettings);

// 6. Verify Deterministic Output Across 3 Scenarios
var testQueries = new[]
{
    // Scenario A: Direct eligibility question from Day 11 (Grounded + Multi-Chunk Citation)
    "Can I expense a home ergonomic chair if I work hybrid two days a week?",

    // Scenario B: Specific numeric fact extraction (Grounded + Single-Chunk Citation)
    "What is the exact dollar limit for the home-office hardware stipend and who is eligible?",

    // Scenario C: Out-of-scope hallucination trap (Must trigger 'No verified policy found.')
    "Can I claim monthly reimbursement for my home fiber broadband connection?"
};

var jsonOptions = new JsonSerializerOptions { PropertyNameCaseInsensitive = true };

foreach (var userQuery in testQueries)
{
    Console.ForegroundColor = ConsoleColor.Yellow;
    Console.WriteLine($"User Query: \"{userQuery}\"");
    Console.ResetColor();

    var sw = Stopwatch.StartNew();
    var result = await kernel.InvokeAsync(groundedRagFunction, new KernelArguments
    {
        ["context"] = formattedContext,
        ["input"] = userQuery
    });
    sw.Stop();

    string rawJson = result.GetValue<string>()?.Trim() ?? "{}";

    try
    {
        var parsedResponse = JsonSerializer.Deserialize<GroundedRagResponse>(rawJson, jsonOptions);

        Console.ForegroundColor = ConsoleColor.Green;
        Console.WriteLine($"  [Deterministic JSON Verified in {sw.ElapsedMilliseconds} ms]");
        Console.ResetColor();
        Console.WriteLine($"  Answer     : {parsedResponse?.Answer}");
        Console.WriteLine($"  Citations  : [{string.Join(", ", parsedResponse?.Citations ?? [])}]");
        Console.WriteLine($"  Confidence : {parsedResponse?.Confidence}\n");
    }
    catch (JsonException)
    {
        Console.ForegroundColor = ConsoleColor.Red;
        Console.WriteLine($"  [JSON Parse Warning] Raw Output:\n  {rawJson}\n");
        Console.ResetColor();
    }
}

public record RerankedChunk(string DocId, int PageNumber, double RerankScore, string Text);

public record GroundedRagResponse(
    [property: JsonPropertyName("answer")] string Answer,
    [property: JsonPropertyName("citations")] List<string> Citations,
    [property: JsonPropertyName("confidence")] string Confidence
);
