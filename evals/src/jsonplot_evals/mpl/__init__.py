"""The other way to get a chart out of a model: ask it for matplotlib code.

`sandbox` runs that code, `child` is what runs inside it, `drawn` decides whether
the figure that came out is the chart that was asked for, and `bench` compares
the result with the contract conditions. Only `sandbox` executes model code;
replaying the recording never does.
"""
