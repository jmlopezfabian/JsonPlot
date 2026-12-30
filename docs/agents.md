# Driving it from an agent

This is what the library was built for. The repair loop lives *outside* the
framework — whoever orchestrates the model decides how many retries to grant —
but the framework has to make it possible: validate without rendering, and
return errors a model can act on.

## 1. Tell it what it may produce

```python
import jsonplot as jp

prompt = jp.contract(df)     # the whole contract, plus this DataFrame's columns
```

That document is **generated from the definitions the framework executes** — the
capability table, the `Literal`s in the models, the installed renderers, the
palettes, the dialect's alias tables. Not one line of it is transcribed, so it
cannot describe a version of the library that no longer exists.

Read it: [The contract](CONTRACT.md). `docs/CONTRACT.md` in the repository is a
committed snapshot of the same document.

=== "Narrow it"

    ```python
    jp.contract(df, include=("types", "channels", "rules"))
    ```

    For when the prompt budget is tight — but narrow it gently. `uv run evals
    ablation` puts the loss from dropping any single section inside the noise,
    while cutting down to these three costs 51 of 144 requests even with the
    column list kept: the document is redundant rather than padded. Sections:
    `overview`, `shape`, `types`, `channels`, `data`, `style`, `output`, `flat`,
    `vega_lite`, `rules`, `example`. `agent.context(df, sections=...)` takes the
    same names.

=== "Machine-readable"

    ```python
    jp.contract(format="json")
    # {"version", "schema", "capabilities", "vocabulary", "flat_dialect", "data"}
    ```

=== "Tool-calling"

    ```python
    jp.tool_definition()
    # {"name": "render_chart", "description": ..., "input_schema": ...}
    ```

    The description is the same generated document, minus what the JSON Schema
    already states — so the tool and a text prompt cannot drift apart.

=== "Just the columns"

    ```python
    from jsonplot import agent
    agent.columns(df)
    ```

    When the contract already sits in a system prompt, this is all a turn needs
    to add.

=== "A whole dashboard"

    ```python
    jp.dashboard_contract(df)
    ```

    The same document for a page of filters, KPIs, charts and tables, checked
    with `jp.validate_dashboard`. See [Dashboards](dashboard.md).

!!! info "Why this is generated and not written"

    A prompt describing the framework by hand is stale by the second commit, and
    a stale prompt is worse than none: it offers a chart type that no longer
    exists and hides the one that replaced it. `jsonplot.spec.briefing.coverage()`
    returns every value in the contract's vocabulary the document fails to
    mention, and the test suite asserts it is empty.

## 2. Validate what comes back

```python
errors = jp.validate(spec, df)     # draws nothing
```

Every error is a JSON object with `code`, `path`, `message`, `hint` and
`did_you_mean` — written to be read by a model, not by a human staring at a
traceback. See [Errors](errors.md).

## 3. Repair

The loop, if you want one already written:

```python
from jsonplot import agent

result = agent.repair(spec, df, fix=my_model_call, max_attempts=2)
result.ok        # bool
result.figure    # the figure, when ok
result.spec      # the contract that worked (or the last one tried)
result.history   # the errors from each attempt
```

`fix(spec, errors)` receives the contract that failed and the errors already
serialized to dicts, ready to drop into a prompt, and returns the next contract.

One exchange recorded by the eval: asked for "Revenue per day.",
`qwen2.5:7b-instruct` left out the aggregation, got `AGGREGATE_REQUIRED` back and
answered with this, which validates:

```json
{"viz_type": "line",
 "encoding": {"x": {"field": "date", "type": "temporal"},
              "y": {"field": "revenue", "type": "quantitative", "aggregate": "sum"}},
 "style": {"title": "Revenue per day"}}
```

## 4. Let it see the chart

A contract can be valid and still draw labels on top of each other. `preview`
draws it for a model to look at:

```python
shown = agent.preview(spec, df)

shown.png               # PNG bytes
shown.to_anthropic()    # image block for Anthropic's Messages API
shown.to_openai()       # image block for OpenAI's Chat Completions
shown.to_openai(api="responses")    # the same for OpenAI's Responses API
```

The blocks are plain dicts for the `content` list of a user message; `jsonplot`
does not depend on either SDK. OpenAI's two APIs spell the block differently and
each one rejects the other's, so name the one you call. The default is Chat
Completions because most OpenAI-compatible servers speak it.

The image is at most 2000 px per side and 4 million pixels, whatever `figsize`
and `dpi` say. The rest of `output` is ignored: nothing is written to
`output.path`, the model does not have to ask for `base64`, and the background
is opaque even with `transparent`.

One example. This contract validates and cannot be read:

```json
{"viz_type": "bar", "x_axis": "date", "y_axis": "revenue", "group_by": "region",
 "agg": "sum", "time_unit": "month", "title": "Revenue by month and region",
 "annotate": true, "figsize": [4, 3]}
```

**Before**

![A small bar chart where the value labels and the months overlap until they cannot be read](images/review_before.png)

DeepSeek (`deepseek-flash`) looked at that one and answered with
`"figsize": [16, 7]`, `"legend": "right"` and `"annotate": false`:

**After**

![The same data in a wider chart, with every month readable and the legend at the right](images/review_after.png)

It is one example, not a benchmark.

`repair` can ask for that look once the contract validates:

```python
import json
import anthropic

client = anthropic.Anthropic()

def look(spec, preview):
    reply = client.messages.create(
        model=MODEL, max_tokens=4000,
        system=jp.contract(df),     # or it will guess the option names
        messages=[{"role": "user", "content": [
            preview.to_anthropic(),
            {"type": "text", "text":
                f"This chart was drawn from the contract {json.dumps(spec)}. "
                "If it is readable, answer only OK. If labels overlap or the "
                "legend hides data, answer only with the corrected JSON."},
        ]}],
    )
    text = "".join(b.text for b in reply.content if b.type == "text").strip()
    return None if text == "OK" else text

result = agent.repair(spec, df, fix=my_model_call, review=look, max_reviews=1)
result.spec       # the contract that was drawn
result.reviews    # one entry per round: .outcome, .spec, .history, .error
```

`review(spec, preview)` **accepts** by returning `None` or an equivalent
contract. Anything else is a corrected contract, as a dict or JSON text, and is
validated like the first one, with up to `max_attempts` calls to `fix`.

| `outcome` | What happened |
| --- | --- |
| `accepted` | the chart was kept as shown |
| `corrected` | the returned contract replaced the previous one |
| `discarded` | the returned contract did not validate, or could not be drawn; the last valid one was kept |
| `not_previewed` | the preview could not be drawn, for instance because it does not fit the size limit; `review` was not called |

Every outcome but `corrected` ends the review, and so does `max_reviews`. A
correction from the last round is validated and drawn, but nobody looks at it
again. `result.attempts` and `result.history` are still about the original
contract. Only the final chart is written to `output.path`.

!!! warning "What it is not for"

    Looking helps with what is visible: overlapping labels, a legend over the
    data. It does not check that the numbers are right; a chart of the wrong
    column can look perfect. Use `jp.build_frame(spec, df)` to see the data
    being drawn. Each round also costs one more model call, with an image in it,
    plus any calls to `fix`. Whether it improves the results has not been
    measured: the figures below do not include it.

## Without writing the loop

An agent that speaks MCP — Claude Code, Claude Desktop, an editor — needs no
glue at all: `jsonplot-mcp` serves the contract, the validator and the renderer
as tools over the files in a folder you choose. See [MCP server](mcp.md).

## With Pydantic AI

The contract is a pydantic model and Pydantic AI is an agent framework built on
pydantic, so there is no glue to write: `Spec` is the agent's `output_type`, the
generated contract is its `instructions`, `jp.validate` is an
`output_validator`, and `ModelRetry` runs the repair loop.

```python
chart_agent = Agent(
    model,
    deps_type=Deps,
    output_type=NativeOutput(Spec),
    instructions=jp.contract(df),
    retries=2,
)


@chart_agent.output_validator
def must_run_on_this_data(ctx: RunContext[Deps], spec: Spec) -> Spec:
    errors = jp.validate(spec, ctx.deps.df)
    if errors:
        raise ModelRetry(jp_agent.errors_as_json(errors))
    return spec
```

The full version — follow-up questions with `message_history`, a diff of what
each turn changed in the contract, and the drift a small model introduces — is a
notebook, run against a local model and committed with its output:
[A Pydantic AI agent](notebook.ipynb).

## Does it work?

Three models, and how to read the numbers: [Does the contract help?](evals.md)

`uv run evals` puts 144 natural-language requests, over three DataFrames,
through a model and scores every contract that comes back. Every answer is
recorded in `evals/runs/`, so without `--live` it replays them and needs no
model.

```bash
uv run evals --split readme core           # replay the recorded answers
ollama serve &
uv run evals --split readme core --live    # ask qwen2.5:7b-instruct again
```

| Prompt | Right chart | Valid contract |
| --- | --- | --- |
| columns + a sentence naming the flat keys | 28 / 144 | 51 / 144 |
| columns + "write me Vega-Lite", translated by the dialect | 39 / 144 | 43 / 144 |
| columns + the generated contract | 79 / 144 | 98 / 144 |
| …plus one repair round | 89 / 144 | 123 / 144 |

A contract that validates is not yet the chart that was asked for: the eval
compares the plot frame — chart type, columns per role, aggregation, rows — to a
gold contract written by hand for each request.

Accepting Vega-Lite's spelling is worth doing — it costs a lookup table and it
means a contract in the dialect a model knows best does not die on vocabulary —
but the second row is the honest result: it does not replace the document. What
still fails there is semantics, not spelling.

The eval is also how the document gets edited. Its first run showed the model
omitting `aggregate` on half the contracts: the rule was in the document, stated
abstractly. Naming the failure ("the data is one row per record") and giving a
default (`sum` for amounts, `mean` for rates) fixed almost all of them without a
repair round. Guessing at prompt wording is how prompts get long; measuring is
how they get short.
