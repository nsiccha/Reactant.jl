# Opt-in integration branch

`nsiccha/Reactant.jl:dogfood` integrates fork fixes with upstream
`main` for compiler integration and representative CPU workloads. Normal consumers
continue using upstream releases. The source set is recorded in `stack.json`.
The compiler dependency pins in `deps/ReactantExtra/WORKSPACE` and the companion
Enzyme-JAX fork identify the matching Enzyme-JAX and Enzyme sources.

## Use a tested revision

Use an isolated Julia project and pin an exact Reactant commit. This branch does
not change the registered Reactant_jll artifact: installing the Julia source
alone does not load the proposed compiler changes. Build or obtain the matching
`libReactantExtra.so`, record its SHA256 with the source commits from the manifest, and set
`[Reactant_jll] libReactantExtra_path` in that project's `LocalPreferences.toml`.
Reactant_jll must be a direct dependency of that project for the preference to
apply. Follow the repository's `docs/src/tutorials/local-build.md` for a local
build. Verify the actual loaded path with `Libdl.dllist()` before interpreting
any results. Do not copy the preference into a global Julia environment.

Keep the previous passing project, exact commit, library and receipt together.
Rollback selects that project and library. The branch is opt-in for projects that select this compiler.

## Refresh and promote

1. Fetch each upstream `main` and the selected proposal branches. Record exact
   commits. Check closed or merged proposals before carrying them forward.
2. Create candidate branches from the previous dogfood tips, then merge
   upstream and selected inputs without rewriting their original history.
   Update dependency pins from Enzyme through Enzyme-JAX to Reactant and refresh
   `stack.json`. Keep incompatible alternatives in separate candidates.
3. Build the compiler tools and matching library from those exact sources.
   Run the full Enzyme-JAX lit suite, custom-rule MLIR/HLO regressions, Julia
   frontend and independent gradient checks, plus representative linear-algebra,
   GP and PK/PD workloads. Record failures and timings as well as successes.
4. Promote only a passing candidate with ordinary fast-forward pushes, in
   dependency order. Record the source commits and library SHA256 in the
   acceptance receipt. Preserve the previous passing receipt and artifacts.
   A moving branch name is not a reproducible dependency pin.

The weekly refresh checks upstream and fork topics, updates the problem index
and requests a publication decision for validated changes. Original proposal
branches remain available for upstream review.

## Native Enzyme.jl

The opt-in test project pins Enzyme.jl 0.13.221 and its bundled EnzymeCore
to the source in `stack.json`. On Julia 1.12.7 the project resolves LLVM.jl 10.8.1,
GPUCompiler 2.24.0 and Enzyme_jll 0.0.301+0. Set the Enzyme_jll
preferences for both libEnzyme and libEnzymeBCLoad to the native build
identified by that Enzyme.jl revision, selecting the LLVM major used by
the running Julia. Record the loaded paths and hashes with the Julia version.

Enzyme's `dogfood` source includes both the MLIR rules used by Reactant and
the native fixes used by Julia. Enzyme.jl's own dogfood branch selects its
published native build by the exact commit in `deps/dogfood_libenzyme.toml`.
The static matrix exponential regressions also use the StaticArrays revision
in `stack.json`.

## Structured control flow frontend

`lib/StructuredReactant` is the structured control-flow frontend of the
draft upstream pull request EnzymeAD/Reactant.jl#3709, with extensions, from
the `kb/rk-default-lowering` input in `stack.json`. It is a package of its
own and is not loaded by Reactant. It requires IRStructurizer 0.8, whose
registered releases require Julia 1.11. On Julia 1.10, develop
`lib/ReactantCore`, the repository root and `lib/StructuredReactant` by path
and add IRStructurizer.jl by URL and the commit in `stack.json`, which adds
Julia 1.10 support. The package's test project finds Reactant through
`[sources]`, which Julia 1.10 ignores, so develop the same paths there.

## Compiler source compatibility

This candidate pins an Enzyme-JAX main-based source that provides the Z3
Bazel package. Reactant's `deps/ReactantExtra/WORKSPACE` loads that package,
and the combined library build validates the pin. Keep the compiler pin and Z3
load together in subsequent refreshes.
