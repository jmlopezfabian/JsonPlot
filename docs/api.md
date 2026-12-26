# Python API

Everything below is importable from the package root: `import jsonplot as jp`.

## Drawing and checking

::: jsonplot.api
    options:
      members: [plot, validate, inspect, build_frame, describe_dataframe, supported, resolve]

## Writing the prompt

::: jsonplot.spec.briefing
    options:
      members: [contract, sections, vocabulary, coverage]

::: jsonplot.spec.schema
    options:
      members: [json_schema, tool_definition, capability_summary]

## The agent surface

::: jsonplot.agent
    options:
      members: [context, columns, repair, RepairResult, errors_as_json]

## Errors

::: jsonplot.binding.errors
    options:
      members: [SpecError, SpecErrorGroup, Code]

## The contract, as types

::: jsonplot.spec.models
    options:
      members: [Spec, Encoding, Channel, DataOps, Filter, Sort, Style, Output]
      show_source: false

## Streamlit

::: jsonplot.streamlit
    options:
      members: [st_plot, png, active_theme, show_errors]

## Interactive charts

::: jsonplot.export
    options:
      members: [to_vega_lite]

## Dashboards

::: jsonplot.dashboard.streamlit
    options:
      members: [st_dashboard]

::: jsonplot.dashboard
    options:
      members: [validate_dashboard, parse_dashboard, apply_controls, compute_kpi, compute_table, dashboard_contract, dashboard_schema]

## New chart types

::: jsonplot.render.registry
    options:
      members: [register, unregister]

::: jsonplot.spec.capabilities
    options:
      members: [Capability]

::: jsonplot.render.base
    options:
      members: [Renderer, RenderContext]

## MCP server

::: jsonplot.mcp
    options:
      members: [create_server, main]
