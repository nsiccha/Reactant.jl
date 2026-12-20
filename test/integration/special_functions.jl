using SpecialFunctions, Reactant, Enzyme

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"

macro ≈(a, b)
    return quote
        isapprox($a, $b; atol=1e-14)
    end
end

@testset "gamma" begin
    @test SpecialFunctions.gamma(0.5) ≈ @jit(SpecialFunctions.gamma(ConcreteRNumber(0.5))) atol =
        1e-5 rtol = 1e-3
    @test SpecialFunctions.gamma(Int32(2)) ≈
        @jit(SpecialFunctions.gamma(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol = 1e-3
end

@testset "loggamma" begin
    @test SpecialFunctions.loggamma(0.5) ≈
        @jit(SpecialFunctions.loggamma(ConcreteRNumber(0.5))) atol = 1e-5 rtol = 1e-3
    @test SpecialFunctions.loggamma(Int32(2)) ≈
        @jit(SpecialFunctions.loggamma(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol = 1e-3
end

@testset "digamma" begin
    @test SpecialFunctions.digamma(0.5) ≈
        @jit(SpecialFunctions.digamma(ConcreteRNumber(0.5)))
    @test SpecialFunctions.digamma(Int32(2)) ≈
        @jit(SpecialFunctions.digamma(ConcreteRNumber(Int32(2))))
end

# A scalar argument, here in a traced loop, evaluates `loggamma` and `digamma` by range:
# a lazy branch picks SpecialFunctions' approximation for that range. A broadcast keeps
# `chlo.lgamma` and `chlo.digamma`.
function scalar_loop(f::F, x) where {F}
    y = similar(x)
    Reactant.@allowscalar @trace for i in 1:length(x)
        y[i] = f(x[i])
    end
    return y
end
function scalar_sum(f::F, x) where {F}
    s = zero(eltype(x))
    Reactant.@allowscalar @trace for i in 1:length(x)
        s = s + f(x[i])
    end
    return s
end
loggamma_loop(x) = scalar_loop(SpecialFunctions.loggamma, x)
digamma_loop(x) = scalar_loop(SpecialFunctions.digamma, x)
loggamma_loop_gradient(x) =
    Enzyme.gradient(Enzyme.Reverse, v -> scalar_sum(SpecialFunctions.loggamma, v), x)[1]
digamma_loop_gradient(x) =
    Enzyme.gradient(Enzyme.Reverse, v -> scalar_sum(SpecialFunctions.digamma, v), x)[1]
loggamma_derivative(x) = Enzyme.gradient(Enzyme.Reverse, SpecialFunctions.loggamma, x)[1]
loggamma_second_derivative(x) =
    Enzyme.autodiff(Enzyme.Forward, loggamma_derivative, Duplicated(x, one(x)))[1]

# |a - b| in units of eps * max(|b|, 1): ULPs from |b| = 1 on, the absolute error below,
# where a zero of the function makes the relative error meaningless.
function gamma_error(a, b)
    (isequal(a, b) || a == b) && return 0.0
    return abs(a - b) / (eps(typeof(b)) * max(abs(b), 1))
end

# Each range and its boundaries, poles, tiny and huge arguments, and arguments of a
# beta-binomial likelihood (a shape plus a count in the hundreds). Not subnormals:
# XLA on CPU flushes them to zero.
function gamma_test_points(::Type{T}) where {T}
    points = T[0, -0.0, 1, 2, 3, 8, -1, -2, -10, -171, 0.5, -0.5, -2.5, -5.0085, -100.3,
        1.4616321449683622, T(Inf), T(NaN), floatmin(T), -floatmin(T), 1e-20, -1e-20, 1e30]
    for c in T[0.7315998077392578, 0.2316399812698364, 1.7315998077392578,
        1.2316399812698364, 1, 2, 8]
        append!(points, (prevfloat(c), c, nextfloat(c)))
    end
    append!(points, range(T(1e-3), T(8); length=401))
    append!(points, exp.(range(log(T(8)), log(T(1e7)); length=101)))
    append!(points, range(T(-8.05), T(-0.01); length=161), T(0.37) .+ T.(64:37:900))
    T === Float64 && append!(points, [0x1p-71, -0x1p-71, 0x1p58, prevfloat(0x1p58), -0x1p53])
    return points
end

@testset "loggamma and digamma of a scalar ($T)" for T in (Float64, Float32)
    x = gamma_test_points(T)
    xr = Reactant.to_rarray(x)
    @test maximum(gamma_error.(Array(@jit(loggamma_loop(xr))),
        first.(SpecialFunctions.logabsgamma.(x)))) <= 8
    @test maximum(gamma_error.(Array(@jit(digamma_loop(xr))),
        SpecialFunctions.digamma.(x))) <= 16
    for (f, op) in ((loggamma_loop, "chlo.lgamma"), (digamma_loop, "chlo.digamma"))
        hlo = repr(@code_hlo optimize = false f(xr))
        @test contains(hlo, "stablehlo.if")
        @test !contains(hlo, op)
    end
    @test @jit(SpecialFunctions.loggamma(ConcreteRNumber(T(-3)))) == Inf
    @test @jit(SpecialFunctions.loggamma(ConcreteRNumber(T(-Inf)))) == Inf
end

@testset "loggamma and digamma of a broadcast keep the chlo ops" begin
    xr = Reactant.to_rarray([0.5, 2.5, 10.0])
    for (f, op) in ((SpecialFunctions.loggamma, "chlo.lgamma"),
        (SpecialFunctions.digamma, "chlo.digamma"))
        hlo = repr(@code_hlo optimize = false f.(xr))
        @test contains(hlo, op)
        @test !contains(hlo, "stablehlo.if")
    end
end

@testset "derivatives of a scalar loggamma and digamma" begin
    x = filter(gamma_test_points(Float64)) do v
        isfinite(v) && abs(v) > 1e-200 && abs(v) < 1e6 && !(v <= 0 && isinteger(v))
    end
    xr = Reactant.to_rarray(x)
    @test maximum(gamma_error.(Array(@jit(loggamma_loop_gradient(xr))),
        SpecialFunctions.digamma.(x))) <= 24
    @test maximum(gamma_error.(Array(@jit(digamma_loop_gradient(xr))),
        SpecialFunctions.trigamma.(x))) <= 8
    for v in (0.3, 1.7, 5.5, 50.0, -2.5)
        d = @jit Enzyme.autodiff(Enzyme.Forward, SpecialFunctions.loggamma,
            Duplicated(ConcreteRNumber(v), ConcreteRNumber(1.0)))
        @test only(d) ≈ SpecialFunctions.digamma(v) rtol = 1e-14
        # Differentiated once, the derivative is digamma itself; twice, Enzyme
        # differentiates the branches.
        @test @jit(loggamma_derivative(ConcreteRNumber(v))) ≈ SpecialFunctions.digamma(v) rtol =
            1e-14
        @test @jit(loggamma_second_derivative(ConcreteRNumber(v))) ≈
            SpecialFunctions.trigamma(v) rtol = 1e-13
    end
end

@testset "trigamma" begin
    @test SpecialFunctions.trigamma(0.5) ≈
        @jit(SpecialFunctions.trigamma(ConcreteRNumber(0.5)))
    @test SpecialFunctions.trigamma(Int32(2)) ≈
        @jit(SpecialFunctions.trigamma(ConcreteRNumber(Int32(2))))
end

# `chlo.polygamma` takes the order and the argument in one element type, so the result
# has the argument's float type whatever the type of the order.
polygamma_order_2(x) = SpecialFunctions.polygamma(2, x)
polygamma_broadcast_order_2(x) = SpecialFunctions.polygamma.(2, x)
@testset "trigamma and polygamma in $T" for T in (Float16, Float32, Float64)
    x = T[0.5, 2, 3.5]
    n = [1, 2, 3]
    xr = Reactant.to_rarray(x)
    rtol = 32 * eps(T)

    @test @jit(SpecialFunctions.trigamma(ConcreteRNumber(x[1]))) isa ConcreteRNumber{T}
    for (res, expected) in (
        (@jit(SpecialFunctions.trigamma.(xr)), SpecialFunctions.trigamma.(x)),
        (@jit(polygamma_broadcast_order_2(xr)), SpecialFunctions.polygamma.(2, x)),
        (
            @jit(SpecialFunctions.polygamma.(Reactant.to_rarray(n), xr)),
            SpecialFunctions.polygamma.(n, x),
        ),
        (
            @jit(SpecialFunctions.polygamma.(Reactant.to_rarray(T.(n)), xr)),
            SpecialFunctions.polygamma.(n, x),
        ),
    )
        @test eltype(res) === T
        @test Array(res) ≈ expected rtol = rtol
    end
    for res in (
        @jit(polygamma_order_2(ConcreteRNumber(x[2]))),
        @jit(SpecialFunctions.polygamma(ConcreteRNumber(2), ConcreteRNumber(x[2]))),
    )
        @test res isa ConcreteRNumber{T}
        @test res ≈ SpecialFunctions.polygamma(2, x[2]) rtol = rtol
    end
end

@testset "beta" begin
    @test SpecialFunctions.beta(0.5, 0.6) ≈
        @jit(SpecialFunctions.beta(ConcreteRNumber(0.5), ConcreteRNumber(0.6)))
    @test SpecialFunctions.beta(Int32(2), Int32(4)) ≈
        @jit(SpecialFunctions.beta(ConcreteRNumber(Int32(2)), ConcreteRNumber(Int32(4))))
end

@testset "logbeta" begin
    @test SpecialFunctions.logbeta(0.5, 0.6) ≈
        @jit(SpecialFunctions.logbeta(ConcreteRNumber(0.5), ConcreteRNumber(0.6)))
    @test SpecialFunctions.logbeta(Int32(2), Int32(4)) ≈ @jit(
        SpecialFunctions.logbeta(ConcreteRNumber(Int32(2)), ConcreteRNumber(Int32(4)))
    )
    # Arguments whose gamma values overflow, as a beta-binomial likelihood has.
    for (a, b) in ((0.5, 1.0e5), (50.0, 200.0), (1.0e3, 1.0e3), (400.0, 0.001))
        @test SpecialFunctions.logbeta(a, b) ≈
            @jit(SpecialFunctions.logbeta(ConcreteRNumber(a), ConcreteRNumber(b)))
    end
end

@testset "erf" begin
    @test SpecialFunctions.erf(0.5) ≈ @jit(SpecialFunctions.erf(ConcreteRNumber(0.5)))
    @test SpecialFunctions.erf(Int32(2)) ≈
        @jit(SpecialFunctions.erf(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol = 1e-3
end

@testset "erf with 2 arguments" begin
    @test SpecialFunctions.erf(0.5, 0.6) ≈
        @jit(SpecialFunctions.erf(ConcreteRNumber(0.5), ConcreteRNumber(0.6)))
    @test SpecialFunctions.erf(Int32(2), Int32(4)) ≈
        @jit(SpecialFunctions.erf(ConcreteRNumber(Int32(2)), ConcreteRNumber(Int32(4)))) atol =
        1e-5 rtol = 1e-3
end

@testset "erfinv" begin
    @test SpecialFunctions.erfinv(0.5) ≈ @jit(SpecialFunctions.erfinv(ConcreteRNumber(0.5)))
    @test SpecialFunctions.erfinv(Int32(0)) ≈
        @jit(SpecialFunctions.erfinv(ConcreteRNumber(Int32(0)))) atol = 1e-5 rtol = 1e-3
end

@testset "erfc" begin
    @test SpecialFunctions.erfc(0.5) ≈ @jit(SpecialFunctions.erfc(ConcreteRNumber(0.5)))
    @test SpecialFunctions.erfc(Int32(2)) ≈
        @jit(SpecialFunctions.erfc(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol = 1e-3
end

@testset "erfcinv" begin
    @test SpecialFunctions.erfcinv(0.5) ≈
        @jit(SpecialFunctions.erfcinv(ConcreteRNumber(0.5)))
    @test SpecialFunctions.erfcinv(Int32(1)) ≈
        @jit(SpecialFunctions.erfcinv(ConcreteRNumber(Int32(1)))) atol = 1e-5 rtol = 1e-3
end

@testset "logerf" begin
    @test SpecialFunctions.logerf(0.5, 0.6) ≈
        @jit(SpecialFunctions.logerf(ConcreteRNumber(0.5), ConcreteRNumber(0.6)))
    @test SpecialFunctions.logerf(Int32(2), Int32(4)) ≈ @jit(
        SpecialFunctions.logerf(ConcreteRNumber(Int32(2)), ConcreteRNumber(Int32(4)))
    ) atol = 1e-5 rtol = 1e-3
end

@testset "erfcx" begin
    @test SpecialFunctions.erfcx(0.5) ≈ @jit(SpecialFunctions.erfcx(ConcreteRNumber(0.5)))
    @test SpecialFunctions.erfcx(Int32(2)) ≈
        @jit(SpecialFunctions.erfcx(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol = 1e-3
end

@testset "logerfc" begin
    @test SpecialFunctions.logerfc(0.5) ≈
        @jit(SpecialFunctions.logerfc(ConcreteRNumber(0.5)))
    @test SpecialFunctions.logerfc(Int32(2)) ≈
        @jit(SpecialFunctions.logerfc(ConcreteRNumber(Int32(2))))
end

@testset "logerfcx" begin
    @test SpecialFunctions.logerfcx(0.5) ≈
        @jit(SpecialFunctions.logerfcx(ConcreteRNumber(0.5)))
    @test SpecialFunctions.logerfcx(Int32(2)) ≈
        @jit(SpecialFunctions.logerfcx(ConcreteRNumber(Int32(2)))) atol = 1e-5 rtol = 1e-3
end

@testset "loggamma1p" begin
    @test SpecialFunctions.loggamma1p(0.5) ≈
        @jit SpecialFunctions.loggamma1p(ConcreteRNumber(0.5))
end

@testset "loggammadiv" begin
    @test SpecialFunctions.loggammadiv(Int32(150), Int32(20)) ≈
        @jit SpecialFunctions.loggammadiv(
        ConcreteRNumber(Int32(150)), ConcreteRNumber(Int32(20))
    )
    @test SpecialFunctions.loggammadiv(2.5, 500.0) ≈
        @jit SpecialFunctions.loggammadiv(ConcreteRNumber(2.5), ConcreteRNumber(500.0))
end

@testset "zeta" begin
    s = Reactant.to_rarray([1.0, 2.0, 50.0])
    z = Reactant.to_rarray([1e-8, 0.001, 2.0])
    @test SpecialFunctions.zeta.(Array(s), Array(z)) ≈ @jit SpecialFunctions.zeta.(s, z)
end

zeta_order_2(x) = SpecialFunctions.zeta.(2, x)
@testset "zeta argument promotion" begin
    for T in (Float16, Float32, Float64)
        x = T[0.5, 1.5, 3.5]
        xr = Reactant.to_rarray(x)
        n = Int32[2, 3, 4]
        nr = Reactant.to_rarray(n)
        for (res, expected) in (
            (@jit(zeta_order_2(xr)), SpecialFunctions.zeta.(2, x)),
            (@jit(SpecialFunctions.zeta.(nr, xr)), SpecialFunctions.zeta.(n, x)),
        )
            @test eltype(res) == T
            @test Array(res) ≈ expected rtol = 32 * eps(T)
        end
    end
    for (s, z) in ((2, 3), (2.5f0, 1.5), (2.5, 1.5f0))
        res = @jit SpecialFunctions.zeta(ConcreteRNumber(s), ConcreteRNumber(z))
        expected = SpecialFunctions.zeta(s, z)
        @test res isa ConcreteRNumber{typeof(expected)}
        @test res ≈ expected
    end
end

# These tests require execution, rather than only generating Bessel op names.
_besselix_values(n, x) = SpecialFunctions.besselix.(n, x)
function _besselix_gradient(x, n)
    return only(
        Enzyme.gradient(Enzyme.Reverse, y -> sum(SpecialFunctions.besselix.(n, y)), x)
    )
end

@testset "integer-order besselix" begin
    for T in (Float32, Float64)
        orders = repeat([-50, -3, -1, 0, 1, 2, 3, 8, 20, 50, 100], 14)
        arguments = repeat(
            T[
                0,
                1e-12,
                0.1,
                1.5625,
                16,
                32,
                prevfloat(T(64)),
                64,
                nextfloat(T(64)),
                100,
                1000,
                1e5,
                -0.1,
                -100,
            ];
            inner=11,
        )
        rn, rx = Reactant.to_rarray(orders), Reactant.to_rarray(arguments)
        compiled = @compile _besselix_values(rn, rx)
        reference = SpecialFunctions.besselix.(orders, arguments)
        actual = Array(compiled(rn, rx))
        tolerance = T === Float64 ? 5e-12 : 8e-5
        @test all(isapprox.(actual, reference; rtol=tolerance, atol=100floatmin(T)))
        @test eltype(actual) === T
        # Reuse the executable after changing every order and argument.
        rn2 = Reactant.to_rarray(-orders)
        rx2 = Reactant.to_rarray(-arguments)
        @test all(
            isapprox.(
                Array(compiled(rn2, rx2)),
                SpecialFunctions.besselix.(-orders, -arguments);
                rtol=tolerance,
                atol=100floatmin(T),
            ),
        )
        @test T(@jit SpecialFunctions.besselix(3, ConcreteRNumber(T(1.5625)))) ≈
            T(SpecialFunctions.besselix(3, T(1.5625))) rtol = tolerance
    end
    @test Float64(@jit SpecialFunctions.besselix(typemin(Int64), ConcreteRNumber(1.0))) == 0
    @test Float64(@jit SpecialFunctions.besselix(typemax(UInt64), ConcreteRNumber(1.0))) ==
        0
end

@testset "integer-order besselix reverse mode" begin
    for T in (Float32, Float64)
        orders = [0, 1, 2, 3, 8, 20, 50, 100, 0, 1, -3, 4, 2, 1000]
        arguments = T[0, 0, 0, 1.5625, 64, 65, 100, 1000, 1e6, -0.1, -65, -1e6, 1e5, 1e5]
        rn, rx = Reactant.to_rarray(orders), Reactant.to_rarray(arguments)
        compiled = @compile _besselix_gradient(rx, rn)
        reference =
            (
                SpecialFunctions.besselix.(orders .- 1, arguments) .+
                SpecialFunctions.besselix.(orders .+ 1, arguments)
            ) ./ 2 .- sign.(arguments) .* SpecialFunctions.besselix.(orders, arguments)
        actual = Array(compiled(rx, rn))
        @test all(isfinite, actual)
        @test all(
            isapprox.(
                actual,
                reference;
                rtol=(T === Float64 ? 5e-8 : 2e-3),
                atol=(T === Float64 ? 1e-15 : 3e-12),
            ),
        )
        @test actual[1:3] == T[0, 0.5, 0]
    end
end

function _besselix_periodic_weights(rho, orders)
    a = inv(sum(rho)^2)
    return sqrt.(2 .* SpecialFunctions.besselix.(orders, a))
end
function _besselix_periodic_gradient(rho, orders)
    return only(
        Enzyme.gradient(
            Enzyme.Reverse, r -> sum(_besselix_periodic_weights(r, orders)), rho
        ),
    )
end

@testset "periodic Bessel weights and retained loops" begin
    structures = Dict{String,Int}[]
    for k in (3, 5)
        orders = vcat(1:k, 1:k)
        rn, rr = Reactant.to_rarray(orders), Reactant.to_rarray([0.8])
        hlo = repr(@code_hlo optimize = false _besselix_periodic_weights(rr, rn))
        structure = Dict{String,Int}()
        for m in eachmatch(r"stablehlo\.[a-z_]+", hlo)
            structure[m.match] = get(structure, m.match, 0) + 1
        end
        push!(structures, structure)
        @test get(structure, "stablehlo.while", 0) > 0
        @test get(structure, "stablehlo.if", 0) > 0
        primal = @compile _besselix_periodic_weights(rr, rn)
        reverse = @compile _besselix_periodic_gradient(rr, rn)
        for rho in (0.8, 0.1, 0.05, 10.0)
            arg = Reactant.to_rarray([rho])
            a = inv(rho^2)
            scaled = SpecialFunctions.besselix.(orders, a)
            weights = sqrt.(2 .* scaled)
            partials =
                (
                    SpecialFunctions.besselix.(orders .- 1, a) .+
                    SpecialFunctions.besselix.(orders .+ 1, a)
                ) ./ 2 .- scaled
            reference_gradient = -2 / rho^3 * sum(partials ./ weights)
            @test Array(primal(arg, rn)) ≈ weights rtol = 5e-12
            @test only(Array(reverse(arg, rn))) ≈ reference_gradient rtol = 2e-9 atol =
                1e-12
        end
    end
    @test structures[1] == structures[2]
end

@testset "besselix with an integer order held as a floating-point number" begin
    for T in (Float32, Float64)
        tolerance = T === Float32 ? 2.0f-5 : 2e-12
        for order in (0.0, 1.0, 2.0, 4.0f0, 8.0), argument in T[0.1, 1.5625, 16, 100]
            @test T(@jit SpecialFunctions.besselix(order, ConcreteRNumber(argument))) ≈
                T(SpecialFunctions.besselix(order, argument)) rtol = tolerance
        end
    end
    @test_throws ArgumentError @jit SpecialFunctions.besselix(1.5, ConcreteRNumber(1.0))
end
