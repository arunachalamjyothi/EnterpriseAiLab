using System.ComponentModel;
using Microsoft.SemanticKernel;

namespace EnterpriseAiLab.Plugins;

public sealed class PolicyPlugin
{
    private static readonly Dictionary<string, string>
        Policies = new(StringComparer.OrdinalIgnoreCase)
        {
            ["4819"] =
                "Pre-existing disease waiting period is 36 months.",

            ["5820"] =
                "Specified illness waiting period is 24 months."
        };

    [KernelFunction("SearchPolicyDocuments")]
    [Description(
        "ONLY use this function when the user asks about " +
    "health insurance policy information, policy waiting periods, " +
    "coverage, exclusions, policy numbers or policy terms. " +
    "For example: waiting period for policy 4819.")]
    public string SearchPolicyDocuments(
        [Description("The health insurance policy ID.")]
        string policyId)
    {
        Console.WriteLine(
            $"[PLUGIN] SearchPolicyDocuments invoked: {policyId}");

        if (string.IsNullOrWhiteSpace(policyId))
        {
            return "Invalid policy ID.";
        }

        if (Policies.TryGetValue(policyId, out var policy))
        {
            return $"Policy ID: {policyId}. {policy}";
        }

        return $"No verified policy found for policy ID {policyId}.";
    }
}