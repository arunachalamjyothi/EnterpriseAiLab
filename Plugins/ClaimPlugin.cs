using System.ComponentModel;
using Microsoft.SemanticKernel;

namespace EnterpriseAiLab.Plugins;

public sealed class ClaimPlugin
{
    [KernelFunction("GetClaimSubmissionRequirements")]
    [Description(
        "ONLY use this function when the user asks which documents " +
    "are required to submit a health insurance claim. " +
    "Do not use this function for policy waiting periods, " +
    "coverage, exclusions or policy numbers.")]
    public string GetClaimSubmissionRequirements()
    {
        Console.WriteLine(
            "[PLUGIN] GetClaimSubmissionRequirements invoked");

        return """
            Claim submission requirements:

            1. Completed claim form.
            2. Hospital discharge summary.
            3. Original medical bills.
            4. Prescriptions and diagnostic reports.
            5. Policy details and identification documents.

            All documents are subject to policy terms.
            """;
    }
}