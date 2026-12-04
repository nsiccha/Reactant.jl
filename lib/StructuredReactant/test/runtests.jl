using Test
using Reactant, StructuredReactant, Enzyme
using Reactant: @allowscalar
using StructuredReactant: FrontendError

Reactant.set_default_backend("cpu")

R(x) = Reactant.to_rarray(x; track_numbers=Number)   # scalars are inputs, not constants

# Bring compiled results back to the host so they compare like Julia values.
host(x::Union{Tuple,NamedTuple}) = map(host, x)
host(x::Reactant.ConcreteRNumber) = x[]
host(x::Reactant.AbstractConcreteArray) = Array(x)
host(x) = x

matches(got, want) = host(got) ≈ want
matches(got::Union{Tuple,NamedTuple}, want) = all(map(matches, got, want))

# Compile `f` once through the frontend and check it against Julia on every
# input; opposite inputs of one case exercise both sides of every branch.
function agrees(f, cases...; kwargs...)
    compiled = Reactant.@compile structured(f)(map(R, first(cases))...; kwargs...)
    return all(cases) do args
        return matches(compiled(map(R, args)...), f(args...; kwargs...))
    end
end

hlo(f, args...) = string(Reactant.@code_hlo structured(f)(map(R, args)...))
function unoptimized(f, args...)
    return string(Reactant.@code_hlo optimize = false structured(f)(map(R, args)...))
end

const x = Float32[1, 2]
const y = Float32[-1, -2]

@enum Outcome success failure

# A callable struct, not a `Function`, with a branch and a typed local in a loop.
struct PiecewiseSquares end
function (::PiecewiseSquares)(u)
    local s::Float64 = 0.0
    for i in 1:2
        v = @allowscalar u[i]
        s += v > 0.5 ? v * v : -v
    end
    return s
end

# A layer-like struct with a traced field, for loops over host collections.
struct Scaling{W}
    w::W
end
(s::Scaling)(x) = s.w .* x
# A concretely typed number field cannot become traced.
struct Tally{V}
    n::Int
    v::V
end

module PreparedGlobals
gain = 1.0f0
apply(x) = x .* gain
set_gain!(value) = (global gain = value)
end

# These helpers have host-only signatures, but still need Reactant's compilation
# context. HiddenLoop also exercises runtime detection through an untyped field.
module HostBoundary
using Reactant, Random

function tables(x)
    angles = Float32.(1:size(x, 1)) .* 0.01f0
    c, s = cos.(angles), sin.(angles)
    return x .* c .+ s
end
function context_table(n)
    scale = Reactant.ReactantCore.within_compile() ? 2.0f0 : 3.0f0
    return cos.(Float32.(1:n)) .* scale
end
context_user(x) = x .* context_table(size(x, 1))
host_gain(x::Float32) = x + 1.0f0
Base.Experimental.@overlay Reactant.REACTANT_METHOD_TABLE host_gain(x::Float32) = x + 2.0f0
overlay_user(x) = x .* host_gain.(Float32.(1:size(x, 1)))

struct HiddenLoop
    value::Any
end
function (h::HiddenLoop)()
    x = h.value
    for i in 1:3
        x = sum(x) > 0 ? x .* 0.5f0 : -x
    end
    return x
end
hidden_user(x) = HiddenLoop(x)()

# Host arguments only, but Reactant's `rand` on a host RNG makes the loop traced.
function draw_above(rng, threshold)
    u = rand(rng, Float32)
    while u < threshold
        u = rand(rng, Float32)
    end
    return u
end
rng_user(x) = x .+ draw_above(Random.default_rng(), 0.5f0)
end

@testset "StructuredReactant" begin
    @testset "branches" begin
        helper(x) = sum(x) > 0.0f0 ? x + x : x - x
        outer(x) = helper(x)
        @test agrees(outer, (x,), (y,))
        @test occursin("stablehlo.if", hlo(outer, x))

        # Host values a branch yields are taken from one side: an enum is traced
        # like a number, and other host values that differ are refused.
        outcome(x) = (sum(x) > 0.0f0 ? success : failure) == success
        @test agrees(outcome, (x,), (y,))
        sign_symbol(x) = (sum(x) > 0.0f0 ? :positive : :negative) === :positive
        @test_throws FrontendError Reactant.@compile structured(sign_symbol)(R(x))
        nested_count(x) = (sum(x) > 0.0f0 ? (x, 1) : (x, 2))[2]
        @test_throws FrontendError Reactant.@compile structured(nested_count)(R(x))

        function bare(x)
            y = x
            if sum(x) > 0.0f0
                y = x + x
            end
            return y
        end
        @test agrees(bare, (x,), (y,))

        function nested(x)
            if sum(x) > 2.0f0
                if sum(x) > 5.0f0
                    x + x
                else
                    x - x
                end
            elseif sum(x) < -2.0f0
                x * 3.0f0
            else
                x * 4.0f0
            end
        end
        @test agrees(nested, [(Float32[a, a],) for a in (-3, -1, 1, 2, 4)]...)

        shortand(x, y) = sum(x) > 0.0f0 && sum(y) > 0.0f0 ? x + y : x - y
        shortor(x, y) = sum(x) > 0.0f0 || sum(y) > 0.0f0 ? x + y : x - y
        pairs = [(Float32[a, a], Float32[b, b]) for a in (-2, 2) for b in (-3, 3)]
        @test agrees(shortand, pairs...)
        @test agrees(shortor, pairs...)

        # Structurization multiplexes the shared `elseif` chain behind an
        # integer discriminator that it tests with `===`.
        function chained(x, y)
            xs, ys = sum(x), sum(y)
            if xs > 0.0f0 && ys > 0.0f0
                z = xs + ys
            elseif xs > 0.0f0
                z = xs - ys
            else
                z = ys - xs
            end
            return z
        end
        @test agrees(chained, pairs...)

        function multiple(x, y)
            a, b = x, y
            if sum(x) > 0.0f0
                a = x + y
                b = x - y
            else
                a = x - y
                b = x + y
            end
            return a + b, a - b
        end
        @test agrees(multiple, (x, y), (y, x))

        named(x) = sum(x) > 0.0f0 ? (; a=x, b=2x) : (; a=2x, b=x)
        @test agrees(named, (x,), (y,))

        function early(x)
            if sum(x) > 0.0f0
                return x .* 2.0f0
            end
            z = x .- 1.0f0
            return z .* 3.0f0
        end
        @test agrees(early, (x,), (y,))

        function nested_early(x)
            if sum(x) > 0.0f0
                if sum(x) > 10.0f0
                    return x .* 10.0f0
                end
                return x .* 2.0f0
            end
            return x .- 1.0f0
        end
        @test agrees(nested_early, (x,), (y,), (Float32[10, 20],))

        # A lazy branch as RK writes it: a host condition picks an arm, and a traced
        # one is handed to a function that branches on it.
        @inline choose(condition, yes, no, args) = condition ? yes(args...) : no(args...)
        function lazy(x)
            s = sum(x)
            c = s > 0.0f0
            return c isa Bool ? (c ? 3.0f0 * s : -s) :
                   choose(c, v -> 3.0f0 * v, v -> -v, (s,))
        end
        @test agrees(lazy, (x,), (y,))
        function narrowed(x)
            s = sum(x)
            c = s > 0.0f0
            return c isa Bool ? (c ? 3.0f0 * s : -s) : (c ? 3.0f0 * s : -s)
        end
        @test agrees(narrowed, (x,), (y,))
    end

    @testset "scalar and boolean inputs" begin
        scalar(x) = x > 0.0f0 ? sin(x) + exp(x) : cos(x) - tanh(x)
        @test agrees(scalar, (1.0f0,), (-1.0f0,))

        choose(p, x) = p ? x .+ x : x .- x
        @test agrees(choose, (true, x), (false, x))

        scale(x, n) = n > 2 ? x .* n : x
        @test agrees(scale, (x, 3), (x, 1))

        comparisons(a, b) = (a > b, a < b, a >= b, a <= b, a == b, a != b)
        compiled = Reactant.@compile structured(comparisons)(R(1.0f0), R(1.0f0))
        for (a, b) in ((1.0f0, 1.0f0), (1.0f0, 2.0f0), (2.0f0, 1.0f0))
            @test host(compiled(R(a), R(b))) == comparisons(a, b)
        end
    end

    @testset "loops" begin
        function convergence(x)
            n = 0
            while sum(x) > 1.0f0
                x = x * 0.5f0
                n = n + 1
            end
            return x, n
        end
        @test agrees(
            convergence, (Float32[0.25, 0.25],), (Float32[1, 1],), (Float32[4, 4],)
        )
        @test occursin("stablehlo.while", hlo(convergence, x))

        function counted(x)
            for i in 1:3
                x = x * 0.5f0
            end
            return x
        end
        @test agrees(counted, (x,))

        function indexed(x)
            for i in 1:3
                if i < 3
                    x = x * (i + 1)
                else
                    x = x * i
                end
            end
            return x
        end
        @test agrees(indexed, (x,))

        # A loop over a host collection of structs: its iterator cannot be
        # carried, so the loop unrolls even though `x` is traced from the start.
        function stack(layers, x)
            for l in layers
                x = l(x)
            end
            return x
        end
        layers = [Scaling(Float32[2, 3]), Scaling(Float32[0.5, 1])]
        @test agrees(stack, (layers, x))
        @test !occursin("stablehlo.while", hlo(stack, layers, x))

        # A host vector of traced arrays likewise: `iterate` indexes it by the state.
        function apply_all(ws, x)
            for w in ws
                x = w .* x
            end
            return x
        end
        ws = [Float32[2, 3], Float32[0.5, 1]]
        @test agrees(apply_all, (ws, x))
        @test !occursin("stablehlo.while", hlo(apply_all, ws, x))

        # An immutable struct is carried field by field, like a tuple.
        function rescale(s::Scaling, x)
            for i in 1:3
                s = Scaling(s.w .* x)
            end
            return s.w
        end
        @test agrees(rescale, (Scaling(x), y))
        @test occursin("stablehlo.while", unoptimized(rescale, Scaling(x), y))

        # A field the loop cannot trace (`n::Int`) is carried as it is: fine while
        # it stays the same, refused once the body changes it.
        function keep_count(t::Tally, x)
            while sum(t.v) < 8
                t = Tally(t.n, t.v .* x)
            end
            return t.n, t.v
        end
        t = Reactant.to_rarray(Tally(2, x))   # `n` stays a host Int
        compiled = Reactant.@compile structured(keep_count)(t, R(Float32[2, 2]))
        @test matches(compiled(t, R(Float32[2, 2])), keep_count(Tally(2, x), Float32[2, 2]))
        function count_up(t::Tally, x)
            while sum(t.v) < 8
                t = Tally(t.n + 1, t.v .* x)
            end
            return t.v
        end
        @test_throws FrontendError Reactant.@code_hlo structured(count_up)(
            t, R(Float32[2, 2])
        )

        # Host code reaching a loop with a carry that is unassigned on entry
        # (`2f0 ^ -0.25f0` does): the loop must run at emission, not roll.
        powers(x) = x .* (2.0f0 .^ (-Float32.(0:2:7) ./ 8))
        @test agrees(powers, (Float32[1, 2, 3, 4],))

        # The range comes from a leaf call, so `iterate` re-reads its `stop`
        # field inside the loop.
        function over_eachindex(x)
            acc = x
            for i in eachindex(x)
                acc = acc .+ x .* i
            end
            return acc
        end
        @test agrees(over_eachindex, (x,))

        function over_axes(x)
            for i in axes(x, 1)
                x = x .* i
            end
            return x
        end
        @test agrees(over_axes, (x,))

        # Pre-allocation idiom: the initializer is dead, so the carry has no
        # initial value and the first iteration is peeled.
        function preallocated(x)
            v = similar(x)
            for _ in 1:3
                v = x .* 2.0f0
                x = v .+ 1.0f0
            end
            return v
        end
        @test agrees(preallocated, (x,))

        # Host condition and host carries: the loop runs at emission, like Julia.
        function host_loops(x)
            n = 1
            while n < 8
                n *= 2
            end
            s = 0
            for i in 1:3
                s += i
            end
            return x .* (n + s)
        end
        @test agrees(host_loops, (x,))
        @test !occursin("stablehlo.while", hlo(host_loops, x))

        # The accumulator is traced after the first iteration: the rest rolls.
        function host_accumulator(x)
            acc = 0.0f0
            for i in 1:3
                acc += sum(x) * i
            end
            return acc
        end
        @test agrees(host_accumulator, (x,))
        @test occursin("stablehlo.while", unoptimized(host_accumulator, x))

        # General loops: `break`, `continue`, and `return` inside loops, and
        # `for` over a range with a traced endpoint.
        function breaking(x)
            while true
                x = x .* 0.5f0
                sum(x) < 1.0f0 && break
            end
            return x
        end
        @test agrees(breaking, (Float32[8, 8],), (Float32[0.5, 0.5],))
        @test occursin("stablehlo.while", unoptimized(breaking, x))

        function for_break(x)
            for i in 1:10
                x = x .* 0.5f0
                sum(x) < 1.0f0 && break
            end
            return x
        end
        @test agrees(for_break, (Float32[8, 8],), (Float32[0.5, 0.5],))

        function continuing(x)
            for i in 1:4
                i == 2 && continue
                x = x .* i
            end
            return x
        end
        @test agrees(continuing, (x,))

        function returning(x)
            while sum(x) > 1.0f0
                sum(x) < 4.0f0 && return x .+ 100.0f0
                x = x .* 0.5f0
            end
            return x
        end
        @test agrees(
            returning, (Float32[8, 8],), (Float32[0.5, 0.5],), (Float32[1.5, 1.5],)
        )

        function traced_bound(x, n)
            for i in 1:n
                x = x .* 2.0f0
            end
            return x
        end
        @test agrees(traced_bound, (x, 3), (x, 0))

        function traced_start(x, n)
            for i in n:4
                x = x .+ i
            end
            return x
        end
        @test agrees(traced_start, (x, 2), (x, 5))

        function for_in_while(x)
            while sum(x) > 1.0f0
                for i in 1:2
                    x = x .* (0.5f0 * i)
                end
            end
            return x
        end
        @test agrees(for_in_while, (Float32[8, 8],), (Float32[0.5, 0.5],))

        function while_in_for(x)
            for i in 1:2
                while sum(x) > 1.0f0
                    x = x .* 0.5f0
                end
                x = x .* i
            end
            return x
        end
        @test agrees(while_in_for, (Float32[8, 8],))

        function for_in_for(x)
            for i in 1:2
                for j in 1:2
                    x = x .* (i + j)
                end
            end
            return x
        end
        # IRStructurizer 0.6.4 failed to structurize a `for` nested directly in a
        # `for` (maleadt/IRStructurizer.jl#61).
        @test agrees(for_in_for, (x,))

        # A loop rolled inside a general loop's body once inherited that body's
        # exit flag and yielded one value too many. `stamp!` has no value escaping
        # its inner loop, so the released structurizer handles it as well.
        function stamp!(B, n)
            for i in 1:n
                for j in 1:3
                    Reactant.allowscalar(() -> B[i, j] = B[i, j] + i)
                end
            end
            return B
        end
        @test agrees(stamp!, (zeros(Float32, 4, 4), 2))
        function double_until(x)
            while true
                for j in 1:3
                    x = x .* 2
                end
                sum(x) > 100 && break
            end
            return x
        end
        @test agrees(double_until, (x,))

        # Host iterations that emit operations are counted; past the threshold
        # the loop is reported once, with the `@trace` hint that rolls it.
        function stamp_all!(x)
            for i in 1:4
                @allowscalar x[i] = x[i] * 2.0f0
            end
            return x
        end
        threshold = StructuredReactant.UNROLL_WARNING[]
        StructuredReactant.UNROLL_WARNING[] = 2
        try
            @test_logs (:warn, r"unrolled") match_mode = :any Reactant.@compile structured(
                stamp_all!
            )(
                R(Float32[1, 2, 3, 4])
            )
        finally
            StructuredReactant.UNROLL_WARNING[] = threshold
        end

        function loop_with_branch(x)
            while sum(x) > 1.0f0
                if sum(x) > 8.0f0
                    x = x * 0.25f0
                else
                    x = x * 0.5f0
                end
            end
            return x
        end
        @test agrees(loop_with_branch, (Float32[16, 16],), (Float32[2, 2],))

        function scalar_loop(x)
            y = 0.0f0
            while x > 1.0f0
                y = y + x
                x = x * 0.5f0
            end
            return x, y
        end
        @test agrees(scalar_loop, (0.5f0,), (2.0f0,), (8.0f0,))

        # Reactant's own while_convergence test, without `@trace`.
        function regression(x, y)
            diff = x .- y
            while sum(diff) >= 10.0f0
                x = x .- diff ./ 2.0f0
                diff = x .- y
            end
            return diff
        end
        target = Float32[0, -2, -3]
        @test agrees(
            regression,
            (Float32[1, 10, 20], target),
            (target .+ 32, target),
            (target, target),
        )

        # A carry whose next value is another carry's old value.
        function fibonacci(n)
            a, b = zero(n), one(n)
            for _ in 1:n
                a, b = b, a + b
            end
            return a
        end
        @test agrees(fibonacci, (0,), (1,), (10,))
        function swap_until(a, b)
            while sum(a) < 100.0f0
                a, b = b, a .+ b
            end
            return a, b
        end
        @test agrees(
            swap_until, (Float32[1, 0], Float32[0, 1]), (Float32[60, 60], Float32[1, 1])
        )
        # A recurrence that shifts its past outputs, as Polybench's Deriche does.
        function recurrence(x, n)
            ym1 = ym2 = zero(x)
            for _ in 1:n
                y = x .+ 0.5f0 .* ym1 .- 0.25f0 .* ym2
                ym2 = ym1
                ym1 = y
            end
            return ym1, ym2
        end
        @test agrees(recurrence, (x, 0), (x, 1), (x, 5))
        function shifted_state(x, n)
            state = (last=x, previous=zero(x))
            for _ in 1:n
                state = (last=state.last .+ state.previous, previous=state.last)
            end
            return state
        end
        @test agrees(shifted_state, (x, 0), (x, 6))

        # A condition runs as often as in Julia, and so do its effects: once more
        # than the body, including when the body never runs.
        function halve_while(x)
            k = 0
            while (x .*= 0.5f0; sum(x) > 1.0f0)
                k += 1
            end
            return x, k
        end
        @test agrees(
            halve_while, (Float32[0.25, 0.25],), (Float32[1, 1],), (Float32[8, 8],)
        )
        function count_checks(x, checks)
            while (checks .+= 1; sum(x) > 1.0f0)
                x = x .* 0.5f0
            end
            return x, checks
        end
        @test agrees(
            count_checks,
            (Float32[0.25, 0.25], zeros(Int32, 1)),
            (Float32[8, 8], zeros(Int32, 1)),
        )
    end

    @testset "calls" begin
        Base.@noinline noinline_helper(x) = sum(x) > 0.0f0 ? x + x : x - x
        through_noinline(x) = noinline_helper(x)
        @test agrees(through_noinline, (x,), (y,))

        dynamic_helper(x, k::Int) = sum(x) > 0.0f0 ? x .* k : x
        dynamic_helper(x, k::Float32) = sum(x) > 0.0f0 ? x ./ k : x
        dynamic_int(x) = dynamic_helper(x, Base.inferencebarrier(3))
        dynamic_float(x) = dynamic_helper(x, Base.inferencebarrier(2.0f0))
        @test agrees(dynamic_int, (x,), (y,))
        @test agrees(dynamic_float, (x,), (y,))

        varargs(x, ys...) = sum(x) > 0.0f0 ? x + ys[1] : x - ys[end]
        @test agrees(varargs, (x, y, x), (y, y, x))

        # Calls of different arities and nested activations keep the tuples that
        # earlier calls returned.
        Base.@noinline saved_args(xs...) = xs
        no_args() = 4.0f0
        function retained_args(x)
            saved = saved_args(x, 2.0f0, 3.0f0)
            next = saved_args(noinline_helper(x))
            return saved, saved_args(next..., no_args(), saved...)
        end
        @test agrees(retained_args, (x,), (y,))

        keywords(x; scale=2.0f0) = sum(x) > 0.0f0 ? x .* scale : x ./ scale
        @test agrees(keywords, (x,), (y,); scale=3.0f0)

        gain = 2.0f0
        scalar_closure = z -> sum(z) > gain ? z * gain : z / gain
        @test agrees(scalar_closure, (x,), (y,))

        function capturing_counter(x)
            for i in 1:3
                scale = y -> y .* i
                x = scale(x)
            end
            return x
        end
        @test agrees(capturing_counter, (x,))

        weights = R(Float32[10, 20])
        array_closure = z -> sum(z) > 0.0f0 ? z .* weights : z .- weights
        compiled = Reactant.@compile structured(array_closure)(R(x))
        @test host(compiled(R(x))) ≈ x .* Float32[10, 20]
        @test host(compiled(R(y))) ≈ y .- Float32[10, 20]
    end

    @testset "exception handlers are dropped" begin
        # `@allowscalar` is a `try`/`finally`; only its normal path is traced, and
        # that path still restores the task's scalar-indexing state.
        function scalar_block(x)
            if sum(x) > 0.0f0
                @allowscalar x[1] = 1.0f0
            end
            return x
        end
        @test agrees(scalar_block, (Float32[1, -2, 3],), (Float32[-1, -2, -3],))
        @test get(task_local_storage(), :ScalarIndexing, nothing) === nothing
        function scalar_sum(x)
            s = 0.0f0
            for i in 1:2
                s += @allowscalar x[i]
            end
            return s
        end
        @test agrees(scalar_sum, (x,))
        # Julia 1.11 keeps the values a `try` body reads in slots, which left the
        # arrays as loop carries: the loops must carry nothing here and the
        # writes must land in the argument itself.
        function stamp_grid!(h, a, b)
            m, n = size(h)
            for i in 1:m
                for j in 1:n
                    @allowscalar h[i, j] = a[i, j] + b[i, j]
                end
            end
            return nothing
        end
        grid = R(zeros(Float32, 2, 3))
        a = Float32[1 2 3; 4 5 6]
        b = Float32[0.5 1.5 2.5; 3.5 4.5 5.5]
        Reactant.@jit structured(stamp_grid!)(grid, R(a), R(b))
        @test host(grid) ≈ a .+ b
        @test !occursin("stablehlo.while", hlo(stamp_grid!, zeros(Float32, 2, 3), a, b))
        # A handler that would only run on a trace-time exception is dropped.
        function protected(x)
            try
                return sum(x) * 2.0f0
            catch
                return sum(x)
            end
        end
        @test agrees(protected, (x,))
    end

    @testset "leaves are Reactant's" begin
        # Straight-line code emits exactly what Reactant's frontend emits.
        fused(x) = sum(sin.(x) .+ abs.(x) ./ 2.0f0)
        theirs = split(string(Reactant.@code_hlo fused(R(x))), '\n'; limit=2)[2]
        ours = split(hlo(fused, x), '\n'; limit=2)[2]
        @test ours == theirs
        @test agrees(fused, (x,))

        matmul(a, b) = a * b + a
        m = Float32[1 2; 3 4]
        @test agrees(matmul, (m, m))

        # Dispatch on traced values is unchanged, including where Reactant has no method.
        classify(::Bool) = 10.0f0
        classify(::Integer) = 20.0f0
        bool_sum(x) = classify(sum(x .> 0.0f0))
        @test_throws MethodError Reactant.@jit bool_sum(R(x))
        @test_throws MethodError Reactant.@jit structured(bool_sum)(R(x))

        identity_branch(a, b) = a === b ? 10.0f0 : 20.0f0
        @test agrees(identity_branch, (1, 1), (1, 2))
        @test_throws FrontendError Reactant.@compile structured(identity_branch)(
            R(0.0f0), R(-0.0f0)
        )
    end

    @testset "host call boundary" begin
        for f in (HostBoundary.tables, HostBoundary.context_user, HostBoundary.overlay_user)
            rx = R(ones(Float32, 8))
            @test host(Reactant.@jit structured(f)(rx)) ≈ host(Reactant.@jit f(rx))
        end
        @test agrees(HostBoundary.hidden_user, (x,), (y,))
        # A traced condition behind an Any field must still reach the frontend.
        @test occursin("stablehlo.if", hlo(HostBoundary.hidden_user, x))
        # So must a loop on traced values a host-argument call makes itself.
        drawn = host(Reactant.@jit structured(HostBoundary.rng_user)(R(zeros(Float32, 2))))
        @test all(d -> 0.5f0 <= d < 1, drawn)
        @test occursin("stablehlo.while", hlo(HostBoundary.rng_user, x))

        # The host broadcast loops stay native, even inside a traced caller.
        SR = StructuredReactant
        sig = Tuple{typeof(HostBoundary.tables),Reactant.TracedRArray{Float32,1}}
        code = SR.resolve(sig, Base.get_world_counter()).code
        @test !any(SR.eachblock(code.sci)) do block
            return any(values(block.body)) do entry
                return entry.stmt isa Union{SR.WhileOp,SR.ForOp,SR.LoopOp}
            end
        end
    end

    @testset "integration" begin
        step(x) = sum(x) > 0.0f0 ? x .* 2.0f0 : x ./ 2.0f0
        @test host(Reactant.@jit structured(step)(R(x))) ≈ step(x)
        @test structured(step)(x) == step(x)   # outside compilation it is just `step`

        function annotated(x)
            @trace if sum(x) > 0.0f0
                z = x + x
            else
                z = x - x
            end
            return z
        end
        @test agrees(annotated, (x,), (y,))

        function mutating(x)
            if sum(x) > 0.0f0
                x .= x .* 100.0f0
            end
            return x .+ 1.0f0
        end
        @test agrees(mutating, (copy(x),), (copy(y),))

        # Elementwise control flow: Reactant's broadcast calls the program per element.
        signed_step(s) = s > 0.0f0 ? s + 1.0f0 : s - 1.0f0
        elementwise(x) = structured(signed_step).(x)
        @test host(Reactant.@jit elementwise(R(Float32[1, -2, 3]))) ≈ Float32[2, -3, 4]

        # User callbacks handed to leaves are captured without a wrapper.
        mapped(x) = map(s -> s > 0.0f0 ? s + 1.0f0 : s - 1.0f0, x)
        @test agrees(mapped, (Float32[1, -2, 3],))
        counted_positive(x) = sum(s -> s > 0.0f0 ? 1.0f0 : 0.0f0, x)
        @test agrees(counted_positive, (Float32[1, -2, 3],))

        loss(x) = sum(x) > 0.0f0 ? sum(x .* x) : sum(3.0f0 .* x .* x)
        gradient(x) = Enzyme.gradient(Reverse, loss, x)[1]   # `loss` is wrapped at the leaf
        compiled = Reactant.@compile structured(gradient)(R(x))
        @test host(compiled(R(x))) ≈ 2x
        @test host(compiled(R(y))) ≈ 6y
        # Also inside an annotation, as Lux's training API passes its objective.
        annotated_gradient(x) = Enzyme.gradient(Reverse, Const(loss), x)[1]
        compiled = Reactant.@compile structured(annotated_gradient)(R(x))
        @test host(compiled(R(x))) ≈ 2x
        @test host(compiled(R(y))) ≈ 6y

        function loop_loss(x)
            for i in 1:3
                x = x * 0.5f0
            end
            return sum(x)
        end
        loop_gradient(x) = Enzyme.gradient(Reverse, structured(loop_loss), x)[1]
        @test host(Reactant.@jit loop_gradient(R(x))) ≈ fill(0.125f0, 2)

        # A body that must be cached for the reverse pass: Enzyme finds the loop's
        # induction variable only when its bound is a loop argument.
        function sines(x)
            for i in 1:3
                x = sin.(x)
            end
            return sum(x)
        end
        sines_gradient(x) = Enzyme.gradient(Reverse, structured(sines), x)[1]
        @test host(Reactant.@jit sines_gradient(R(x))) ≈
            Enzyme.gradient(Reverse, sines, x)[1]

        # Second order once aborted the process: native inference of the entry
        # point reached the emitter and typed `slope` on a traced number without
        # Reactant's overlays, compiling its `gradient` under native Enzyme.
        quartic(x) = x * x * x * x
        slope(x) = Enzyme.gradient(Reverse, quartic, x)[1]
        curvature(x) = Enzyme.gradient(Reverse, slope, x)[1]
        @test host(Reactant.@jit structured(curvature)(R(3.1))) ≈ 12 * 3.1^2
    end

    @testset "entry points" begin
        function bump(x, y; scale=1)
            return sum(x) > 0 ? x .* y .* scale : x .- y
        end
        x, y = Float32[1, -2, 3], Float32[2, 2, 2]
        compiled = StructuredReactant.@compile bump(R(x), R(y))
        @test matches(compiled(R(x), R(y)), bump(x, y))
        @test matches(compiled(R(-x), R(y)), bump(-x, y))
        @test matches((StructuredReactant.@jit sync = true bump(R(x), R(y))), bump(x, y))
        @test matches(
            StructuredReactant.@jit(bump(R(x), R(y); scale=2)), bump(x, y; scale=2)
        )
        ir = string(StructuredReactant.@code_hlo optimize = false bump(R(x), R(y)))
        @test occursin("stablehlo.if", ir)
        half(v) = v > 0 ? v / 2 : v
        @test matches(StructuredReactant.@jit(half.(R(x))), half.(x))
        @test matches(
            StructuredReactant.compile(bump, (R(x), R(y)))(R(x), R(y)), bump(x, y)
        )
        @test occursin(
            "stablehlo.if",
            string(StructuredReactant.code_hlo(bump, (R(x), R(y)); optimize=false)),
        )
        # An explicit import shadows Reactant's exported macros without ambiguity.
        m = Module()
        Core.eval(m, :(using Reactant; using StructuredReactant: @jit))
        Core.eval(m, :(pick(x) = sum(x) > 0 ? x : -x))
        @test matches(Core.eval(m, :(@jit pick($(R(-x))))), -(-x))
    end

    @testset "regressions" begin
        x = Float32[1, -2, 3]

        # Regions must agree on what they produce: shapes, and array versus
        # scalar. Reactant's region builders reject the first two at compile
        # time; the loop check is the frontend's.
        branch_shapes(x, y) = sum(x) > 0.0f0 ? x : y
        @test_throws Exception Reactant.@compile structured(branch_shapes)(
            R(x), R(Float32[1, 2])
        )
        branch_kind(x) = sum(x) > 0.0f0 ? x : sum(x)
        @test_throws Exception Reactant.@compile structured(branch_kind)(R(x))
        function changing_shape(x, b)
            while sum(x) > 1.0f0
                x = x * b
            end
            return x
        end
        err = try
            Reactant.@compile structured(changing_shape)(
                R(ones(Float32, 2, 3)), R(ones(Float32, 3, 2))
            )
        catch e
            e
        end
        @test err isa FrontendError && occursin("shape", err.message)

        # An unsigned comparison on a signed counter is never silently signed: on a
        # traced counter it is rejected; on a host counter in a rolled segment (an
        # induction value) it is decided on the bit patterns, or the loop is rolled
        # as a general loop, its counter traced, and rejected. (`i` must not be
        # assigned elsewhere: Julia would box it.)
        function unsigned_host(x)
            i = -40
            while i < 0
                x = Core.Intrinsics.ult_int(i, 0) ? x .* 0.25f0 : x .* 0.5f0
                i += 1
            end
            return x
        end
        function unsigned_traced(x, i)
            while i < 0
                x = Core.Intrinsics.ule_int(i, 0) ? x .* 0.25f0 : x .* 0.5f0
                i += 1
            end
            return x
        end
        unsigned_refused(err) = err isa FrontendError && occursin("unsigned", err.message)
        compiled_host = try
            Reactant.@compile structured(unsigned_host)(R(x))
        catch e
            e
        end
        @test unsigned_refused(compiled_host) ||
            matches(compiled_host(R(x)), unsigned_host(x))
        err = try
            Reactant.@compile structured(unsigned_traced)(R(x), R(-2))
        catch e
            e
        end
        @test unsigned_refused(err)
        function unsigned_counter(x)
            i = UInt32(0)
            while i < UInt32(3)
                x = Core.Intrinsics.ult_int(i, UInt32(2)) ? x .* 2.0f0 : x .* 3.0f0
                i += UInt32(1)
            end
            return x
        end
        @test agrees(unsigned_counter, (x,))

        # Inference sees Reactant's overlay table: an overlaid method is the leaf.
        overlaid(x) = x .+ x
        Base.Experimental.@overlay Reactant.REACTANT_METHOD_TABLE overlaid(
            x::Reactant.TracedRArray
        ) = x .* 2.0f0
        ir = unoptimized(overlaid, x)
        @test occursin("stablehlo.multiply", ir) && !occursin("stablehlo.add", ir)

        # A short-circuit right-hand side is emitted inside its guard's region:
        # the division sits deeper than the `if` in `main`.
        guarded(x) = (s=sum(x); s > 0.0f0 && sum(x ./ s) > 0.5f0) ? x : -x
        @test agrees(guarded, (x,), (-x,), (Float32[0.1, 0.1, 0.1],))
        lines = split(unoptimized(guarded, x), '\n')
        indent(l) = length(l) - length(lstrip(l))
        main = findfirst(l -> occursin("func.func @main", l), lines)
        if_line = findnext(l -> occursin("stablehlo.if", l), lines, main)
        divides(l) = occursin("stablehlo.divide", l) || occursin("/_broadcast_scalar", l)
        div_line = findnext(divides, lines, main)
        @test if_line !== nothing && div_line !== nothing && if_line < div_line
        depth = indent(lines[if_line])
        region_end = findnext(
            l -> !isempty(strip(l)) && indent(l) <= depth, lines, if_line + 1
        )
        @test indent(lines[div_line]) > depth && div_line < region_end

        # Array wrappers captured by a rolled loop: the builders are not asked
        # to promote numbers, so a wrapper's shape metadata stays as it is and
        # Reactant rebuilds the wrapper around the re-traced parent. Reads,
        # writes that must reach the parent, and a lazy adjoint as a carry.
        function read_chunks(q)
            q3 = reshape(q, 2, 4, 2)
            acc = zeros(Float32, 2, 4)
            for c in 1:2
                acc = acc .+ q3[:, :, c]
            end
            return acc
        end
        grid = reshape(Float32.(1:16), 4, 4)
        @test agrees(read_chunks, (grid,))
        function write_through!(y, x)
            y3 = reshape(y, 2, 4, 2)
            s = sum(x)
            for c in 1:3
                y3 .= y3 .+ s
                s = s + 1
            end
            return s
        end
        y = R(grid)
        Reactant.@jit structured(write_through!)(y, R(x))
        @test host(y) == grid .+ (3 * sum(x) + 3)
        function adjoint_carry(k, v)
            kt = k'
            S = zeros(Float32, 2, 2)
            for c in 1:2
                S = S .+ v * kt
            end
            return S
        end
        @test agrees(adjoint_carry, (Float32[1 2; 3 4], Float32[1 0; 0 1]))

        # `a:b` inlined to a `UnitRange` is rebuilt through Reactant's `:` once
        # the counter it is built from is traced.
        function range_from_counter(x)
            total = sum(x)
            for c in 1:3
                r = (2c - 1):(2c)
                total = total + last(r) - first(r)
            end
            return total
        end
        @test agrees(range_from_counter, (x,))
    end

    @testset "declared types" begin
        x = [0.4, 0.7, 1.3]

        # A variable or a return value with a declared host type holds the traced
        # value that stands in for it.
        function typed_scalar(u)
            local s::Float64 = @allowscalar u[1]
            local t::AbstractFloat = @allowscalar u[2]
            return s * s + t
        end
        @test agrees(typed_scalar, (x,))

        function typed_array(u, m)
            local a::AbstractVector{Float64} = u
            local b::AbstractMatrix{Float64} = m
            return sum(b * a)
        end
        @test agrees(typed_array, (x, [1.0 2.0 3.0; 4.0 5.0 6.0]))

        typed_return(u)::Float64 = @allowscalar u[1] * u[3]
        @test agrees(typed_return, (x,))

        # An integer widens to a declared floating-point type, as in Julia.
        function widened(u, n)
            local c::Float64 = n
            return c * sum(u)
        end
        @test agrees(widened, (x, 3))

        # Declared types in a loop with a branch on a traced value, and the
        # reverse gradient through both.
        function typed_in_loop(u)
            local acc::Float64 = 0.0
            for i in 1:3
                local v::Float64 = @allowscalar u[i]
                if v > 0.5
                    acc += log(v)
                else
                    acc -= v * v
                end
            end
            return acc
        end
        @test agrees(typed_in_loop, (x,), ([0.9, 0.1, 0.6],))
        typed_gradient(u) = Enzyme.gradient(Enzyme.Reverse, typed_in_loop, u)[1]
        @test matches(
            Reactant.@jit(structured(typed_gradient)(R(x))), [-0.8, 1 / 0.7, 1 / 1.3]
        )

        # A traced array does not meet a concrete host array type, and a conversion
        # that Julia checks against the value is refused.
        concrete_array(u) = (local a::Vector{Float64} = u; sum(a))
        @test_throws Exception Reactant.@compile structured(concrete_array)(R(x))
        typed_as_integer(u) = (local k::Int = @allowscalar u[1]; k + 1)
        err = try
            Reactant.@compile structured(typed_as_integer)(R(x))
            nothing
        catch e
            e
        end
        @test occursin("depends on the value", sprint(showerror, err))
    end

    @testset "loops the host controls" begin
        # Scalar indexing is allowed around the compilation, not inside the loops.
        scalars_agree(f, cases...) = @allowscalar agrees(f, cases...)
        whiles(f, args...) = @allowscalar length(
            collect(eachmatch(r"stablehlo\.while", unoptimized(f, args...)))
        )
        cells = collect(range(0.1, 1.0; length=40))
        matrix = reshape(collect(range(0.1, 1.0; length=60)), 12, 5)

        # A store per cell carries nothing from one iteration to the next. The host
        # runs the first iteration, and the rest is one counted loop.
        function store_cells(u)
            out = similar(u)
            for i in eachindex(u)
                out[i] = exp(u[i]) + 1
            end
            return out
        end
        @test scalars_agree(store_cells, (cells,))
        @test whiles(store_cells, cells) == 1
        # Without the feature every iteration is a copy of the body, as before.
        StructuredReactant.ROLL_HOST_LOOPS[] = false
        try
            @test scalars_agree(store_cells, (cells,))
            @test whiles(store_cells, cells) == 0
        finally
            StructuredReactant.ROLL_HOST_LOOPS[] = true
        end
        # A short loop stays unrolled.
        @test whiles(store_cells, cells[1:4]) == 0

        # The loop index as a `CartesianIndex`, which cannot hold a traced integer:
        # the shape of a generated per-cell loop over one axis.
        function store_at_indices(u)
            out = similar(u)
            for index in Base.Generator(CartesianIndex, only(axes(u)))
                out[index] = 2 * u[index]
            end
            return out
        end
        @test scalars_agree(store_at_indices, (cells,))
        @test whiles(store_at_indices, cells) == 1

        # A value kept from one cell to the next, with the index it was computed at.
        function store_kept(u, shift)
            local kept
            out = similar(u)
            previous = nothing
            first = true
            for index in Base.Generator(CartesianIndex, only(axes(u)))
                if first || index != previous
                    kept = u[index] + shift
                end
                out[index] = kept
                previous = index
                first = false
            end
            return out
        end
        @test scalars_agree(store_kept, (cells, 0.5))
        @test whiles(store_kept, cells, 0.5) == 1

        # One iteration takes another path: a loop before it and one after it.
        function store_but_one(u)
            out = similar(u)
            for i in eachindex(u)
                if i == 20
                    out[i] = 0.0
                else
                    out[i] = 2 * u[i]
                end
            end
            return out
        end
        @test scalars_agree(store_but_one, (cells,))
        @test whiles(store_but_one, cells) == 2

        # `@simd` iterates with a `while` and reads the range at a checked position;
        # the host decides the check for all iterations.
        function simd_total(u)
            total = 0.0
            @simd for linear in only(axes(u))
                total += u[CartesianIndex(linear)]^2
            end
            return total
        end
        @test scalars_agree(simd_total, (cells,))
        @test whiles(simd_total, cells) == 1
        simd_gradient(u) = Enzyme.gradient(Reverse, simd_total, u)[1]
        @test host(@allowscalar Reactant.@jit structured(simd_gradient)(R(cells))) ≈
            2 .* cells
        store_total(u) = sum(store_cells(u))
        store_gradient(u) = Enzyme.gradient(Reverse, store_total, u)[1]
        @test host(@allowscalar Reactant.@jit structured(store_gradient)(R(cells))) ≈
            exp.(cells)

        # A `while` over a host counter.
        function store_while(u)
            out = similar(u)
            i = 1
            while i <= length(u)
                out[i] = 3 * u[i]
                i += 1
            end
            return out
        end
        @test scalars_agree(store_while, (cells,))
        @test whiles(store_while, cells) == 1

        # A host range read at the loop index stays arithmetic on the index.
        function scaled_by_range(u)
            out = similar(u)
            weights = 3:(length(u) + 2)
            for i in eachindex(u)
                out[i] = weights[i] * u[i]
            end
            return out
        end
        @test scalars_agree(scaled_by_range, (cells,))
        @test whiles(scaled_by_range, cells) == 1

        # Each cell reads the one before it.
        function running(u)
            out = similar(u)
            out[1] = u[1]
            for i in 2:length(u)
                out[i] = 0.5 * out[i - 1] + u[i]
            end
            return out
        end
        @test scalars_agree(running, (cells,))
        @test whiles(running, cells) == 1

        # Nested loops and a matrix cell by cell.
        function store_nested(m)
            out = similar(m)
            for j in axes(m, 2), i in axes(m, 1)
                out[i, j] = j * m[i, j]
            end
            return out
        end
        @test scalars_agree(store_nested, (matrix,))
        function store_grid(m)
            out = similar(m)
            for index in CartesianIndices(m)
                out[index] = exp(m[index])
            end
            return out
        end
        @test scalars_agree(store_grid, (matrix,))
        # The cells are walked by their position, in one loop for all columns.
        @test whiles(store_grid, matrix) == 1

        # A traced loop index in a `CartesianIndex`, in a loop rolled for its carry.
        function total_at_indices(u)
            total = zero(eltype(u))
            for i in eachindex(u)
                total += u[CartesianIndex(i)]
            end
            return total
        end
        @test scalars_agree(total_at_indices, (cells,))

        # A while loop whose carry is traced from the start, with an index it steps
        # that a dynamic call turns into a `CartesianIndex` (as RK's plates do, their
        # code inferred without argument types): a segment keeps the index a host
        # integer, which no traced number can stand in for there.
        function while_cartesian(u)
            total = sum(u) * 0.0
            j = 0
            n = Base.inferencebarrier(length(u))
            while j < n
                j += 1
                index = Base.inferencebarrier(CartesianIndex)(j)
                total += @allowscalar u[index]
            end
            return total
        end
        @test scalars_agree(while_cartesian, (cells,))
        @test whiles(while_cartesian, cells) == 1

        # A host array of traced numbers written at the loop index through a call
        # (as RK's plates do, their code inferred without argument types) is carried
        # by the loop, and the positions written are written back after it.
        function weights_into(u)
            w = Vector{eltype(u)}(undef, length(u))
            store! = Base.inferencebarrier(setindex!)
            for i in eachindex(u)
                store!(w, exp(-0.25f0 * @allowscalar(u[i])), i)
            end
            return sum(w)
        end
        @test scalars_agree(weights_into, (cells,))
        @test whiles(weights_into, cells) == 1
        # Read back inside the loop: what an iteration wrote, the next one reads.
        function running_into(u)
            w = Vector{eltype(u)}(undef, length(u))
            store!, load = Base.inferencebarrier(setindex!), Base.inferencebarrier(getindex)
            store!(w, @allowscalar(u[1]), 1)
            for i in 2:length(u)
                store!(w, load(w, i - 1) + @allowscalar(u[i]), i)
            end
            return w[end] + w[2]
        end
        @test scalars_agree(running_into, (cells,))
        @test whiles(running_into, cells) == 1
        # Written by inlined code, it is not carried: the loop stays unrolled.
        function weights_inlined(u)
            w = Vector{eltype(u)}(undef, length(u))
            for i in eachindex(u)
                w[i] = exp(-0.25f0 * @allowscalar(u[i]))
            end
            return sum(w)
        end
        @test scalars_agree(weights_inlined, (cells,))
        # An array made inside the loop is not carried: its contents before the loop
        # would be values of the loop's own region. The loop stays unrolled, and its
        # module stays valid.
        function fresh_each_iteration(u)
            out = Vector{eltype(u)}(undef, length(u))
            store!, load = Base.inferencebarrier(setindex!), Base.inferencebarrier(getindex)
            for i in eachindex(u)
                w = Vector{eltype(u)}(undef, length(u))
                store!(w, @allowscalar(u[i]), 1)
                store!(w, exp(-0.25f0 * @allowscalar(u[i])), i)
                store!(out, load(w, i), i)
            end
            return sum(out)
        end
        @test scalars_agree(fresh_each_iteration, (cells,))
        @test whiles(fresh_each_iteration, cells) == 0

        # A host array of numbers read at the loop index is read as a constant
        # there, in a loop rolled for its stores or for its carry.
        function scaled_by_table(u, table)
            out = similar(u)
            for i in eachindex(u)
                out[i] = table[i] * u[i]
            end
            return out
        end
        table = collect(1.0:40.0)
        scaled(u) = scaled_by_table(u, table)
        @test scalars_agree(scaled, (cells,))
        @test whiles(scaled, cells) == 1
        grid = reshape(collect(1.0:80.0), 40, 2)
        function weighted_total(u)
            total = zero(eltype(u))
            for i in eachindex(u)
                total += grid[i, 2] * u[CartesianIndex(i)] + table[end - i + 1]
            end
            return total
        end
        @test scalars_agree(weighted_total, (cells,))
        @test whiles(weighted_total, cells) == 1

        # A host array written at the loop index cannot be rolled: the loop stays
        # unrolled, and the program is the same as without the attempt.
        function staged_total(u)
            staged = Vector{Any}(undef, length(u))
            for i in eachindex(u)
                staged[i] = 2 * u[i]
            end
            return sum(staged)
        end
        @test scalars_agree(staged_total, (cells,))
        @test whiles(staged_total, cells) == 0

        # The unrolling warning says why the loop was not rolled.
        threshold = StructuredReactant.UNROLL_WARNING[]
        StructuredReactant.UNROLL_WARNING[] = 16
        try
            @test_logs (:warn, r"not rolled because") match_mode = :any @allowscalar(
                Reactant.@compile structured(staged_total)(R(cells))
            )
        finally
            StructuredReactant.UNROLL_WARNING[] = threshold
        end
    end

    @testset "callable objects" begin
        # Enzyme differentiates a callable object through the frontend, so its
        # branch and typed local need no `@trace`.
        squares_gradient(u) = Enzyme.gradient(Enzyme.Reverse, PiecewiseSquares(), u)[1]
        @test matches(Reactant.@jit(structured(squares_gradient)(R([0.9, 0.2]))), [1.8, -1.0])
    end

    @testset "redefinition" begin
        @eval redefined(x) = x .+ 1.0f0
        @eval uses_redefined(x) = sum(x) > 0.0f0 ? redefined(x) : x
        before = Reactant.@compile structured(uses_redefined)(R(x))
        @eval redefined(x) = x .+ 2.0f0
        after = Base.invokelatest(() -> Reactant.@compile structured(uses_redefined)(R(x)))
        @test host(before(R(x))) ≈ x .+ 1.0f0
        @test host(after(R(x))) ≈ x .+ 2.0f0
    end

    @testset "non-constant globals" begin
        try
            before = Reactant.@compile structured(PreparedGlobals.apply)(R(x))
            PreparedGlobals.set_gain!(3.0f0)
            after = Reactant.@compile structured(PreparedGlobals.apply)(R(x))
            @test host(before(R(x))) ≈ x
            @test host(after(R(x))) ≈ x .* 3.0f0
        finally
            PreparedGlobals.set_gain!(1.0f0)
        end
    end

    @testset "diagnostics" begin
        function assigned_inside(x)
            local z
            while sum(x) > 1.0f0
                z = x .* 0.5f0
                x = z
            end
            return z
        end
        @test_throws FrontendError Reactant.@compile structured(assigned_inside)(R(x))

        recursive(x) = sum(x) > 0.0f0 ? recursive(x .* 0.5f0) : x
        @test_throws FrontendError Reactant.@compile structured(recursive)(R(x))

        checked(x) = sum(x) > 0.0f0 ? x : error("negative")
        @test_throws FrontendError Reactant.@compile structured(checked)(R(x))

        function traced_index(x)
            t = (1.0f0, 2.0f0)
            for i in 1:2
                x = x .* t[i]
            end
            return x
        end
        @test_throws Exception Reactant.@compile structured(traced_index)(R(x))

        err = try
            Reactant.@compile structured(checked)(R(x))
        catch e
            e
        end
        @test occursin("checked", sprint(showerror, err))
    end
end

include("cache.jl")
