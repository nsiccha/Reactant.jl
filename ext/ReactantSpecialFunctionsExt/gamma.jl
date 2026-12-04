# `loggamma` and `digamma` of a scalar traced argument, by range.
#
# XLA lowers `chlo.lgamma` to a Lanczos sum with eight divisions plus the reflection
# formula, all evaluated for every argument, and `chlo.digamma` likewise. For one scalar
# that is about four times the cost of the native function. A scalar argument (a loop
# body, a rolled plate) therefore picks its range with a lazy branch and evaluates only
# that range's approximation, as SpecialFunctions does: its port of openlibm's
# `e_lgamma_r.c` and `e_lgammaf_r.c` for `loggamma`, and its `_digamma`. The formulas,
# constants and order of operations below are those of SpecialFunctions 2, except in the
# reflection for x <= 0: there one sine and one tangent of the exact distance to the
# nearest integer stand in for `sinpi` and `tanpi`.
#
# A body that `enzyme.batch` applies to every element (a broadcast) keeps `chlo.lgamma`
# and `chlo.digamma`: a branch on a batched predicate becomes a loop over the elements,
# and a select would evaluate every range.

const _LGAMMA_COEFFICIENTS = (
    Float64 => (;
        f_hi=0.7315998077392578,
        f_lo=0.2316399812698364,
        a1=(
            7.72156649015328655494e-02,
            6.73523010531292681824e-02,
            7.38555086081402883957e-03,
            1.19270763183362067845e-03,
            2.20862790713908385557e-04,
            2.52144565451257326939e-05,
        ),
        a2=(
            3.22467033424113591611e-01,
            2.05808084325167332806e-02,
            2.89051383673415629091e-03,
            5.10069792153511336608e-04,
            1.08011567247583939954e-04,
            4.48640949618915160150e-05,
        ),
        tc=0.46163214496836225,
        t1=(
            4.83836122723810047042e-01,
            -3.27885410759859649565e-02,
            6.10053870246291332635e-03,
            -1.40346469989232843813e-03,
            3.15632070903625950361e-04,
        ),
        t2=(
            -1.47587722994593911752e-01,
            1.79706750811820387126e-02,
            -3.68452016781138256760e-03,
            8.81081882437654011382e-04,
            -3.12754168375120860518e-04,
        ),
        t3=(
            6.46249402391333854778e-02,
            -1.03142241298341437450e-02,
            2.25964780900612472250e-03,
            -5.38595305356740546715e-04,
            3.35529192635519073543e-04,
        ),
        tt=-3.63867699703950536541e-18,
        tf=1.21486290535849611461e-1,
        u=(
            -7.72156649015328655494e-02,
            6.32827064025093366517e-01,
            1.45492250137234768737,
            9.77717527963372745603e-01,
            2.28963728064692451092e-01,
            1.33810918536787660377e-02,
        ),
        v=(
            1.0,
            2.45597793713041134822,
            2.12848976379893395361,
            7.69285150456672783825e-01,
            1.04222645593369134254e-01,
            3.21709242282423911810e-03,
        ),
        s=(
            -7.72156649015328655494e-2,
            2.14982415960608852501e-1,
            3.25778796408930981787e-1,
            1.46350472652464452805e-1,
            2.66422703033638609560e-2,
            1.84028451407337715652e-3,
            3.19475326584100867617e-5,
        ),
        r=(
            1.0,
            1.39200533467621045958,
            7.21935547567138069525e-1,
            1.71933865632803078993e-1,
            1.86459191715652901344e-2,
            7.77942496381893596434e-4,
            7.32668430744625636189e-6,
        ),
        w=(
            8.33333333333329678849e-2,
            -2.77777777728775536470e-3,
            7.93650558643019558500e-4,
            -5.95187557450339963135e-4,
            8.36339918996282139126e-4,
            -1.63092934096575273989e-3,
        ),
        w0=4.18938533204672725052e-1,
        tiny=0x1p-70,
    ),
    Float32 => (;
        f_hi=0.7315998f0,
        f_lo=0.23163998f0,
        a1=(7.7215664089f-2, 6.7352302372f-2, 7.3855509982f-3, 1.1927076848f-3, 2.2086278477f-4, 2.5214456400f-5),
        a2=(3.2246702909f-1, 2.0580807701f-2, 2.8905137442f-3, 5.1006977446f-4, 1.0801156895f-4, 4.4864096708f-5),
        tc=0.46163213f0,
        t1=(4.8383611441f-1, -3.2788541168f-2, 6.1005386524f-3, -1.4034647029f-3, 3.1563205994f-4),
        t2=(-1.4758771658f-1, 1.7970675603f-2, -3.6845202558f-3, 8.8108185446f-4, -3.1275415677f-4),
        t3=(6.4624942839f-2, -1.0314224288f-2, 2.2596477065f-3, -5.3859531181f-4, 3.3552918467f-4),
        tt=6.6971006518f-9,
        tf=1.2148628384f-1,
        u=(-7.7215664089f-2, 6.3282704353f-1, 1.4549225569f0, 9.7771751881f-1, 2.2896373272f-1, 1.3381091878f-2),
        v=(1.0f0, 2.4559779167f0, 2.1284897327f0, 7.6928514242f-1, 1.0422264785f-1, 3.2170924824f-3),
        s=(-7.7215664089f-2, 2.1498242021f-1, 3.2577878237f-1, 1.4635047317f-1, 2.6642270386f-2, 1.8402845599f-3, 3.1947532989f-5),
        r=(1.0f0, 1.3920053244f0, 7.2193557024f-1, 1.7193385959f-1, 1.8645919859f-2, 7.7794247773f-4, 7.3266842264f-6),
        w=(8.3333335817f-2, -2.7777778450f-3, 7.9365057172f-4, -5.9518753551f-4, 8.3633989561f-4, -1.6309292987f-3),
        w0=4.1893854737f-1,
        tiny=0x1p-21,
    ),
)

_lgamma_coefficients(::Type{Float64}) = last(_LGAMMA_COEFFICIENTS[1])
_lgamma_coefficients(::Type{Float32}) = last(_LGAMMA_COEFFICIENTS[2])

const _LazyGammaFloat = Union{Float32,Float64}

# The functions that branch assert their result type: `@trace if` infers as an abstract
# traced number, and a broadcast whose element type does not infer traces its function
# once more on the first element to find it.

# 0 < x < 2. Inside the reflection also x == 0 or NaN; the caller replaces that result.
# x in [1, 2) reduces to lgamma(1 + f) around 1, x in (0, 1) adds -log(x), and the
# fraction f picks one of three approximations.
function _loggamma_below_2(x::TracedRNumber{T}) where {T<:_LazyGammaFloat}
    C = _lgamma_coefficients(T)
    i = floor(x)
    f = x - i
    r = ifelse(i == 1, zero(T), -log(x))
    c = ifelse(i == 1, one(T), zero(T))
    Reactant.@trace if f >= C.f_hi
        result = _loggamma_near_2(x, r, c)
    elseif f >= C.f_lo
        result = _loggamma_near_minimum(x, r, c)
    else
        result = _loggamma_near_1(x, r, c)
    end
    return result::TracedRNumber{T}
end

# f >= 0.7316: around 2, in y = 1 + c - x.
function _loggamma_near_2(x::TracedRNumber{T}, r, c) where {T}
    C = _lgamma_coefficients(T)
    y = one(T) + c - x
    z = y * y
    p1 = evalpoly(z, C.a1)
    p2 = z * evalpoly(z, C.a2)
    p = muladd(p1, y, p2)
    return r + muladd(y, T(-0.5), p)
end

# 0.2316 <= f < 0.7316: around the minimum of lgamma at 1.4616.
function _loggamma_near_minimum(x::TracedRNumber{T}, r, c) where {T}
    C = _lgamma_coefficients(T)
    y = x - C.tc - c
    z = y * y
    w = z * y
    p1 = evalpoly(w, C.t1)
    p2 = evalpoly(w, C.t2)
    p3 = evalpoly(w, C.t3)
    p = muladd(z, p1, -muladd(w, -muladd(p3, y, p2), C.tt))
    return r + (p - C.tf)
end

# f < 0.2316: around 1, in y = x - c.
function _loggamma_near_1(x::TracedRNumber{T}, r, c) where {T}
    C = _lgamma_coefficients(T)
    y = x - c
    p1 = y * evalpoly(y, C.u)
    p2 = evalpoly(y, C.v)
    return r + muladd(y, T(-0.5), p1 / p2)
end

# 2 <= x < 8: lgamma(x) = log((x - 1) (x - 2) ⋯ (2 + y)) + lgamma(2 + y), y = x - floor(x).
function _loggamma_2_to_8(x::TracedRNumber{T}) where {T<:_LazyGammaFloat}
    C = _lgamma_coefficients(T)
    y = x - floor(x)
    # SpecialFunctions multiplies x - k into z while x - k >= 2, for k = 1, 2, …
    z = one(T)
    for k in 1:5
        u = x - k
        z = z * ifelse(u >= 2, u, one(T))
    end
    p = y * evalpoly(y, C.s)
    q = evalpoly(y, C.r)
    return log(z) + muladd(T(0.5), y, p / q)
end

# x >= 8, including +Inf: the Stirling series in 1/x, and x (log(x) - 1) from 2^58 on.
function _loggamma_from_8(x::TracedRNumber{T}) where {T<:_LazyGammaFloat}
    C = _lgamma_coefficients(T)
    z = one(T) / x
    y = z * z
    w = muladd(z, evalpoly(y, C.w), C.w0)
    t = log(x)
    series = muladd(x - T(0.5), t - one(T), w)
    huge = ifelse(isinf(x), x, muladd(x, t, -x))
    return ifelse(x < T(0x1p58), series, huge)
end

# lgamma of |x|: x >= 0, +Inf or NaN. The value at 0 and at NaN is replaced by the caller.
function _loggamma_positive(x::TracedRNumber{T}) where {T<:_LazyGammaFloat}
    Reactant.@trace if x >= T(8)
        result = _loggamma_from_8(x)
    elseif x >= T(2)
        result = _loggamma_2_to_8(x)
    else
        result = _loggamma_below_2(x)
    end
    return result::TracedRNumber{T}
end

# x <= 0, -Inf or NaN, given lg = lgamma(-x): log(π / |x sinpi(x)|) - lgamma(-x).
function _loggamma_reflection(x::TracedRNumber{T}, lg) where {T<:_LazyGammaFloat}
    C = _lgamma_coefficients(T)
    ax = -x
    # |sinpi(x)| is sin(π d), with d the distance from x to the nearest integer: exact,
    # and in [0, 1/2], so one sine and no quadrant. log(|x|) is shared with tiny |x|.
    t = sin(T(π) * abs(x - round(x)))
    la = log(ax)
    result = T(SpecialFunctions.logπ) - (log(t) + la) - lg
    # Poles at 0 and the negative integers, then -log(|x|) for a tiny |x|.
    result = ifelse(iszero(t), T(Inf), result)
    result = ifelse(ax < T(C.tiny), -la, result)
    return ifelse(isfinite(x), result, x * x)
end

# log(abs(gamma(x))), as `SpecialFunctions.logabsgamma(x)[1]`. `loggamma` of a host
# number throws where gamma(x) < 0; a traced one returns log(abs(gamma(x))) there, as
# `chlo.lgamma` does. One range chain on |x|, then the reflection for x <= 0: five
# `stablehlo.if` per call site. Each `@trace if` adds to the first trace's compile time.
function _loggamma_lazy(x::TracedRNumber{T}) where {T<:_LazyGammaFloat}
    lg = _loggamma_positive(abs(x))
    Reactant.@trace if x > zero(T)
        result = lg
    else
        result = _loggamma_reflection(x, lg)
    end
    return result::TracedRNumber{T}
end

# Differentiated once (autodiff depth 1), the value is the lazy loggamma and the derivative
# the lazy digamma, as native Enzyme differentiates SpecialFunctions' `_logabsgamma` (a
# known op with derivative `digamma`): ignore(lg(x)) + ignore(ψ(x)) (x - ignore(x)) has
# the value lg(x) and the derivative ψ(x), and Enzyme does not differentiate the branches.
# In a reverse loop of scalar loggamma that is about 4 times faster than differentiating
# them. Its second derivative would be 0, so code differentiated twice (depth 2 or more,
# as in a Hessian) differentiates the branches, which holds to any order.
function _loggamma(x::TracedRNumber{T}) where {T<:_LazyGammaFloat}
    Reactant.TracedUtils.within_batched_body() && return @opcall lgamma(x)
    Reactant.AUTODIFF_DEPTH[] == 1 || return _loggamma_lazy(x)
    value = @opcall ignore_derivatives(_loggamma_lazy(x))
    slope = @opcall ignore_derivatives(_digamma_value(x))
    linear = slope * (x - @opcall(ignore_derivatives(x)))
    return value + ifelse(isfinite(x) & isfinite(slope), linear, zero(T))
end
_loggamma(x::TracedRNumber) = @opcall lgamma(x)

# The coefficients of SpecialFunctions' `_digamma`: Float64(bernoulli[2:9] .// (2*(1:8))).
const _DIGAMMA_SERIES = (
    0.08333333333333333,
    -0.008333333333333333,
    0.003968253968253968,
    -0.004166666666666667,
    0.007575757575757576,
    -0.021092796092796094,
    0.08333333333333333,
    -0.4432598039215686,
)

# ψ + digamma(z) for z >= 8 from the asymptotic series.
function _digamma_from_8(z::TracedRNumber{T}, ψ) where {T<:Float64}
    t = inv(z)
    ψ = ψ + (log(z) - T(0.5) * t)
    t = t * t
    return ψ - t * evalpoly(t, _DIGAMMA_SERIES)
end

# ψ + digamma(z) for 0 < z < 8: shift z to z + n >= 8 with the recurrence,
# n = 8 - floor(z), subtracting 1/(z + ν) for ν = 1, …, n - 1 and then 1/z.
function _digamma_below_8(z::TracedRNumber{T}, ψ) where {T<:Float64}
    n = T(8) - floor(z)
    for ν in 1:7
        ψ = ψ - ifelse(ν <= n - 1, inv(z + ν), zero(T))
    end
    ψ = ψ - inv(z)
    return _digamma_from_8(z + n, ψ)
end

function _digamma_lazy(x::TracedRNumber{T}) where {T<:Float64}
    Reactant.@trace if x >= T(8)
        result = _digamma_from_8(x, zero(T))
    elseif x > zero(T)
        result = _digamma_below_8(x, zero(T))
    else
        result = _digamma_reflection(x)
    end
    return result::TracedRNumber{T}
end

# x <= 0 or NaN: digamma(x) = digamma(1 - x) - π / tanpi(x), with tanpi(x) = tan(π e)
# for e = x - round(x) in [-1/2, 1/2], which is exact. At a half-integer tan(π e) stays
# finite, so the derivative there is π², where differentiating an infinite tanpi gives 0.
# At the poles (integer x) e is the signed zero of Base's tanpi: negative for a negative
# even x, so digamma(-2.0) is +Inf as in SpecialFunctions.
function _digamma_reflection(x::TracedRNumber{T}) where {T<:Float64}
    k = round(x)
    e = x - k
    odd = 2 * floor(k / 2) != k
    e = ifelse(iszero(e), ifelse(signbit(x) ⊻ odd, T(-0.0), T(0.0)), e)
    ψ = -T(π) / tan(T(π) * e)
    z = one(T) - x
    Reactant.@trace if z >= T(8)
        result = _digamma_from_8(z, ψ)
    else
        result = _digamma_below_8(z, ψ)
    end
    return result::TracedRNumber{T}
end

# SpecialFunctions computes a Float32 digamma in Float64.
_digamma_value(x::TracedRNumber{Float64}) = _digamma_lazy(x)
_digamma_value(x::TracedRNumber{Float32}) = Float32(_digamma_lazy(Float64(x)))

function _digamma(x::TracedRNumber{<:_LazyGammaFloat})
    Reactant.TracedUtils.within_batched_body() && return @opcall digamma(x)
    return _digamma_value(x)
end
_digamma(x::TracedRNumber) = @opcall digamma(x)

SpecialFunctions.loggamma(x::TracedRNumber{<:ReactantFloatInt}) = _loggamma(float(x))
SpecialFunctions.digamma(x::TracedRNumber{<:ReactantFloatInt}) = _digamma(float(x))
