module ReactantSpecialFunctionsExt

using SpecialFunctions: SpecialFunctions
using Reactant: Ops, Reactant, TracedRNumber, ReactantFloat, ReactantInt, ReactantFloatInt
using Reactant.Ops: @opcall

for fn in [:erf, :erfc, (:erfinv, :erf_inv)]
    (fns, fno) = fn isa Tuple ? fn : (fn, fn)
    @eval(function SpecialFunctions.$fns(x::TracedRNumber{<:ReactantFloatInt})
        return @opcall $fno(float(x))
    end)
end

# `loggamma` and `digamma`
include("ReactantSpecialFunctionsExt/gamma.jl")

function SpecialFunctions.gamma(x::TracedRNumber{<:ReactantFloat})
    return exp(SpecialFunctions.loggamma(x))
end

function SpecialFunctions.gamma(n::TracedRNumber{<:ReactantInt})
    return round(SpecialFunctions.gamma(float(n)))
end

function SpecialFunctions.loggamma1p(x::TracedRNumber{<:ReactantFloat})
    return SpecialFunctions.loggamma(one(x) + x)
end

function SpecialFunctions.logfactorial(x::TracedRNumber{<:ReactantInt})
    return SpecialFunctions.loggamma(one(x) + x)
end

# SpecialFunctions.invdigamma

function SpecialFunctions.trigamma(x::TracedRNumber{<:ReactantFloatInt})
    return @opcall polygamma(1, float(x))
end

function SpecialFunctions.polygamma(
    n::TracedRNumber{<:ReactantInt}, x::TracedRNumber{<:ReactantFloatInt}
)
    return @opcall polygamma(n, float(x))
end

function SpecialFunctions.polygamma(n::Integer, x::TracedRNumber{<:ReactantFloatInt})
    return @opcall polygamma(n, float(x))
end

function SpecialFunctions.polygamma(
    n::TracedRNumber{<:ReactantFloat}, x::TracedRNumber{<:ReactantFloatInt}
)
    fx = float(x)
    T = promote_type(Reactant.unwrapped_eltype(n), Reactant.unwrapped_eltype(fx))
    return @opcall polygamma(
        Reactant.promote_to(TracedRNumber{T}, n), Reactant.promote_to(TracedRNumber{T}, fx)
    )
end

# SpecialFunctions.gamma_inc

# SpecialFunctions.gamma_inc_inv

# From log-gamma values: a gamma value overflows past an argument of about 171,
# and the ratio of two infinities is NaN.
function SpecialFunctions.loggammadiv(
    a::TracedRNumber{T}, b::TracedRNumber{T}
) where {T<:ReactantFloat}
    return SpecialFunctions.loggamma(b) - SpecialFunctions.loggamma(a + b)
end

#SpecialFunctions.gamma ...

function SpecialFunctions.beta(
    x::TracedRNumber{T}, y::TracedRNumber{T}
) where {T<:ReactantFloatInt}
    return SpecialFunctions.gamma(x) * SpecialFunctions.gamma(y) /
           SpecialFunctions.gamma(x + y)
end

# `log(abs(beta(x, y)))`, from log-gamma values (`lgamma` is the logarithm of the
# absolute value), as `loggammadiv` is.
function SpecialFunctions.logbeta(
    x::TracedRNumber{T}, y::TracedRNumber{T}
) where {T<:ReactantFloatInt}
    return SpecialFunctions.loggamma(x) + SpecialFunctions.loggamma(y) -
           SpecialFunctions.loggamma(x + y)
end

#TODO(#2262): sign function
#SpecialFunctions.logabsbeta
#SpecialFunctions.logabsbinomial

#SpecialFunctions.beta...

#utilities...

function SpecialFunctions.erf(
    x::TracedRNumber{T}, y::TracedRNumber{T}
) where {T<:ReactantFloatInt}
    return SpecialFunctions.erf(y) - SpecialFunctions.erf(x)
end

function SpecialFunctions.erfcinv(x::TracedRNumber{T}) where {T<:ReactantFloatInt}
    return SpecialFunctions.erfinv(one(x) - x)
end

function SpecialFunctions.logerf(
    x::TracedRNumber{T}, y::TracedRNumber{T}
) where {T<:ReactantFloatInt}
    return log(SpecialFunctions.erf(x, y))
end

function SpecialFunctions.erfcx(x::TracedRNumber{<:ReactantFloatInt})
    return exp(float(x^2)) * SpecialFunctions.erfc(x)
end

function SpecialFunctions.logerfc(x::TracedRNumber{<:ReactantFloatInt})
    return log(SpecialFunctions.erfc(x))
end

function SpecialFunctions.logerfcx(x::TracedRNumber{<:ReactantFloatInt})
    return log(SpecialFunctions.erfcx(x))
end

#Unsupported complex
#SpecialFunctions.erfi

#SpecialFunctions.dawson
#SpecialFunctions.faddeeva

#Airy and Related Functions

include("ReactantSpecialFunctionsExt/bessel.jl")

#Elliptic Integrals

# SpecialFunctions.zeta promotes the arguments together and applies float
# before calling _zeta. CHLO requires both operands to have that same type.
function SpecialFunctions._zeta(
    s::TracedRNumber{T}, z::TracedRNumber{T}
) where {T<:ReactantFloat}
    return @opcall zeta(s, z)
end

end # module ReactantSpecialFunctionsExt
