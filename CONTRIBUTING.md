# Contributing to Ripple.jl

Contributions are welcome. Ripple follows the conventions of [Oceananigans](https://github.com/CliMA/Oceananigans.jl)
and [ColPrac](https://github.com/SciML/ColPrac); `AGENTS.md` summarizes the conventions for code.

## Running the tests

```bash
julia --project -e 'using Pkg; Pkg.test()'
```

Tests run on the CPU by default. To run them on a GPU, add CUDA to the test environment and set
`TEST_ARCHITECTURE=GPU`.

## Building the documentation

```bash
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The documentation build runs every script in `examples/`, which produce the figures and movies
in the documentation. Do not commit figures, movies, or simulation output.

## Pull requests

- Add tests for new features, preferably against analytical solutions or conservation laws.
- Add or update docstrings and documentation for changes to the user interface.
- Keep pull requests focused on one concern.
