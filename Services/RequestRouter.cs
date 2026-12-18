
using System.Text.RegularExpressions;

namespace EnterpriseAiLab.Services;

public enum RequestType
{
    Policy,
    Claim,
    General,
    Unknown
}

public sealed record RoutedRequest(
    RequestType Type,
    string? PolicyId);

public sealed class RequestRouter
{
    public RoutedRequest Route(string question)
    {
        if (string.IsNullOrWhiteSpace(question))
        {
            return new RoutedRequest(
                RequestType.Unknown, null);
        }

        var policyMatch = Regex.Match(
            question,
            @"\bpolicy\s*(?:number\s*)?(?<id>\d+)\b",
            RegexOptions.IgnoreCase);

        if (policyMatch.Success)
        {
            return new RoutedRequest(
                RequestType.Policy,
                policyMatch.Groups["id"].Value);
        }

        if (Regex.IsMatch(
            question,
            @"\b(claim|claims|submission documents|claim requirements)\b",
            RegexOptions.IgnoreCase))
        {
            return new RoutedRequest(
                RequestType.Claim,
                null);
        }

        return new RoutedRequest(
            RequestType.General,
            null);
    }
}
