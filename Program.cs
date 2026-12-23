
using Microsoft.SemanticKernel;
using EnterpriseAiLab.Plugins;

var builder = Kernel.CreateBuilder();

Kernel kernel = builder.Build();

// Register native C# plugin
var plugin = kernel.ImportPluginFromObject(
    new EnterprisePolicyPlugin(),
    "EnterprisePolicyPlugin"
);

Console.WriteLine("------------------------------------");
Console.WriteLine("EnterpriseAiLab - Native Plugin");
Console.WriteLine("------------------------------------");

try
{
    var arguments = new KernelArguments
    {
        ["policyTier"] = "Platinum",
        ["claimAmount"] = 100000m
    };

    // Explicit function invocation
    var result = await kernel.InvokeAsync(
        plugin["calculate_deductible"],
        arguments
    );

    decimal deductible = result.GetValue<decimal>();

    Console.WriteLine($"Deductible: {deductible:F2}");
}
catch (Exception ex)
{
    Console.WriteLine($"Error: {ex.Message}");
}
