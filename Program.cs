using EnterpriseAiLab.Plugins;
using EnterpriseAiLab.Services;
using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.ChatCompletion;
using Microsoft.SemanticKernel.Connectors.OpenAI;

// --------------------------------------------------
// 1. Create Kernel Builder
// --------------------------------------------------

var builder = Kernel.CreateBuilder();

// --------------------------------------------------
// 2. Configure Ollama Chat Completion
// --------------------------------------------------

var httpClient = new HttpClient
{
    Timeout = TimeSpan.FromMinutes(5)
};

#pragma warning disable SKEXP0010

builder.AddOpenAIChatCompletion(
    modelId: "llama3.2:1b",
    apiKey: "ollama",
    endpoint: new Uri("http://localhost:11434/v1"),
    httpClient: httpClient);

#pragma warning restore SKEXP0010

// --------------------------------------------------
// 3. Build Kernel
// --------------------------------------------------

var kernel = builder.Build();

// --------------------------------------------------
// 4. Register Native C# Plugins
// --------------------------------------------------

var policyPlugin = new PolicyPlugin();
var claimPlugin = new ClaimPlugin();

// --------------------------------------------------
// 5. Get Chat Completion Service
// --------------------------------------------------

var chatService =
    kernel.GetRequiredService<IChatCompletionService>();

var router = new RequestRouter();

Console.WriteLine("EnterpriseAiLab - Controlled Function Calling");
Console.WriteLine("Type exit to quit.");

while (true)
{
    Console.Write("\nYou: ");

    var input = Console.ReadLine();

    if (string.IsNullOrWhiteSpace(input))
        continue;

    if (input.Equals("exit",
        StringComparison.OrdinalIgnoreCase))
        break;

    var routed = router.Route(input);

    try
    {
        switch (routed.Type)
        {
            case RequestType.Policy:

                Console.WriteLine("[ROUTER] Policy request");

                Console.WriteLine(
                    policyPlugin.SearchPolicyDocuments(
                        routed.PolicyId!));

                break;

            case RequestType.Claim:

                Console.WriteLine("[ROUTER] Claim request");

                Console.WriteLine(
                    claimPlugin.GetClaimSubmissionRequirements());

                break;

            case RequestType.General:

                Console.WriteLine("[ROUTER] General question");

                var history = new ChatHistory();

                history.AddUserMessage(input);

                var response =
                    await chatService.GetChatMessageContentAsync(
                        history,
                        cancellationToken: CancellationToken.None);

                Console.WriteLine(
                    $"\nAssistant: {response.Content}");

                break;

            default:

                Console.WriteLine("Unable to identify request.");

                break;
        }
    }
    catch (Exception ex)
    {
        Console.WriteLine($"[ERROR] {ex.Message}");
    }
}

httpClient.Dispose();

Console.WriteLine("Application stopped.");