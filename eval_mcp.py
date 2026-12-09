"""Eval Archive MCP: aggregate reports only, served locally over stdio."""
import argparse
import json
from pathlib import Path
import sys

from mcp import types
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError

from eval_archive import Archive, ArchiveError, Comparison, ID, LIMIT, RunDetail, RunPage

READ_ONLY = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                  idempotentHint=True, openWorldHint=False)


def server_for(archive: Archive) -> MCPServer:
    server = MCPServer(
        "Eval Archive", version="0.1.0", log_level="WARNING", subscriptions=False,
        instructions="Inspect preloaded evaluation aggregates. Use delta direction and sample counts "
                     "to triage; two scores alone do not measure statistical significance.",
    )

    @server.tool(annotations=READ_ONLY, structured_output=True)
    def list_runs(limit: LIMIT = 8, after: ID | None = None, dataset: ID | None = None) -> RunPage:
        """List run IDs, dataset versions and stable summary URIs. Page using next_after."""
        try:
            return archive.list(limit, after, dataset)
        except ArchiveError as e:
            raise ToolError(str(e)) from None

    @server.tool(annotations=READ_ONLY, structured_output=True)
    def get_run(run_id: ID) -> RunDetail:
        """Read aggregate metrics and sample counts for a known run ID, never a path."""
        try:
            return archive.get(run_id)
        except ArchiveError as e:
            raise ToolError(str(e)) from None

    @server.tool(annotations=READ_ONLY, structured_output=True)
    def compare_runs(baseline_id: ID, candidate_id: ID) -> Comparison:
        """Compare candidate minus baseline. Withhold deltas if datasets or counts differ."""
        try:
            return archive.compare(baseline_id, candidate_id)
        except ArchiveError as e:
            raise ToolError(str(e)) from None

    @server.resource("eval://archive/catalog", mime_type="application/json")
    def catalog() -> str:
        """A bounded manifest view; local filenames and paths are excluded."""
        first = archive.list(16)
        rest = archive.list(16, first.next_after).runs if first.next_after else ()
        return json.dumps({"schema_version":1,
                           "runs":[r.model_dump() for r in first.runs + rest]})

    @server.resource("eval://run/{run_id}/summary", mime_type="application/json")
    def summary(run_id: str) -> str:
        """Versioned aggregate detail addressed by logical run ID, not a local file."""
        try:
            return archive.get(run_id).model_dump_json()
        except ArchiveError:
            raise ResourceNotFoundError("unknown run ID") from None

    @server.prompt()
    def triage_regression(baseline_id: ID, candidate_id: ID) -> str:
        """A user-selected prompt to review a regression without inventing causal explanations."""
        try:
            base = archive.get(baseline_id).run.run_id
            candidate = archive.get(candidate_id).run.run_id
        except ArchiveError as e:
            raise ValueError(str(e)) from None
        return (f"Call compare_runs with baseline_id={base} and candidate_id={candidate}. "
                "Report comparable regressions first, including direction and counts. List missing "
                "or mismatched metrics separately; do not infer significance or causality. "
                "Recommend one follow-up diagnostic. Do not edit results or trigger a run.")

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Local directory containing index.json")
    args = parser.parse_args()
    try:
        table = Archive(args.archive)
    except ArchiveError as e:
        print(f"Eval Archive: {e}",file=sys.stderr)
        return 2
    server_for(table).run(transport="stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
