
using System.ComponentModel;
using Microsoft.SemanticKernel;

namespace EnterpriseAiLab.Plugins;

public class EnterprisePolicyPlugin
{
    [KernelFunction("calculate_deductible")]
    [Description(
        "Calculates the insurance deductible based on " +
        "the policy tier and claim amount in INR.")]
    public decimal CalculateDeductible(
        [Description("Policy tier: Standard, Gold or Platinum")]
        string policyTier,

        [Description("Total claim amount in INR")]
        decimal claimAmount)
    {
        // Validate policy tier
        if (string.IsNullOrWhiteSpace(policyTier))
        {
            throw new ArgumentException(
                "Policy tier is required.");
        }

        // Validate claim amount
        if (claimAmount <= 0)
        {
            throw new ArgumentException(
                "Claim amount must be greater than zero.");
        }

        // Apply business rules
        decimal deductibleRate = policyTier
            .Trim()
            .ToUpperInvariant() switch
        {
            "STANDARD" => 0.15m,
            "GOLD" => 0.10m,
            "PLATINUM" => 0.05m,

            _ => throw new ArgumentException(
                "Invalid policy tier.")
        };

        // Calculate deductible
        decimal deductible = claimAmount * deductibleRate;

        return Math.Round(deductible, 2);
    }
}
