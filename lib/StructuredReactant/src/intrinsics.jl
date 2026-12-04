# Intrinsics reach the emitter on traced operands only through values that became
# traced after inference (loop carries, traced branches); map them to `Base`.

function emit_intrinsic(fr::Frame, f::Core.IntrinsicFunction, args::Vector{Any})
    # A traced enum, typed as a host one by inference, is its base integer.
    for (i, a) in enumerate(args)
        a isa TracedEnum && (args[i] = getfield(a, :value))
    end
    if any(a -> a isa Induction, args)
        value = induction_intrinsic(f, args)
        value === nothing || return something(value)
        args = Any[reify(a) for a in args]
    end
    if f === Core.Intrinsics.bitcast && args[2] isa TracedRNumber
        args[2] isa TracedRNumber{args[1]} && return args[2]
        return Ops.bitcast_convert(args[1], args[2])   # `reinterpret` of a traced number
    end
    any(a -> a isa TracedRNumber, args) || return f(args...)
    op = get(TRACED_INTRINSICS, f, nothing)
    op === nothing && unsupported(fr, "the `$(f)` intrinsic on traced operands")
    return op(args...)
end

traced(op) = (args...) -> Reactant.call_with_reactant(op, args...)
convert_traced(::Type{T}, x) where {T} = Ops.convert(TracedRNumber{T}, x)
bitwise_not(x) = Reactant.unwrapped_eltype(x) === Bool ? traced(!)(x) : traced(~)(x)

function unsigned_only(op)
    return function (args...)
        tuple_all(x -> Reactant.unwrapped_eltype(x) <: Unsigned, args) || throw(
            FrontendError("unsigned `$(op)` on signed traced integers is not supported")
        )
        return Reactant.call_with_reactant(op, args...)
    end
end

const TRACED_INTRINSICS = Dict{Core.IntrinsicFunction,Any}()

let I = Core.Intrinsics
    for (name, op) in (
        :add_int => traced(+),
        :sub_int => traced(-),
        :mul_int => traced(*),
        :neg_int => traced(-),
        :sdiv_int => traced(div),
        :srem_int => traced(rem),
        :udiv_int => unsigned_only(div),
        :urem_int => unsigned_only(rem),
        :add_float => traced(+),
        :sub_float => traced(-),
        :mul_float => traced(*),
        :div_float => traced(/),
        :neg_float => traced(-),
        :add_float_fast => traced(+),
        :sub_float_fast => traced(-),
        :mul_float_fast => traced(*),
        :div_float_fast => traced(/),
        :neg_float_fast => traced(-),
        :fma_float => traced(fma),
        :muladd_float => traced(muladd),
        :eq_int => traced(==),
        :ne_int => traced(!=),
        :slt_int => traced(<),
        :sle_int => traced(<=),
        :ult_int => unsigned_only(<),
        :ule_int => unsigned_only(<=),
        :eq_float => traced(==),
        :ne_float => traced(!=),
        :lt_float => traced(<),
        :le_float => traced(<=),
        :eq_float_fast => traced(==),
        :ne_float_fast => traced(!=),
        :lt_float_fast => traced(<),
        :le_float_fast => traced(<=),
        :and_int => traced(&),
        :or_int => traced(|),
        :xor_int => traced(xor),
        :not_int => bitwise_not,
        :shl_int => traced(<<),
        :lshr_int => traced(>>>),
        :ashr_int => traced(>>),
        :abs_float => traced(abs),
        :copysign_float => traced(copysign),
        :flipsign_int => traced(flipsign),
        :sqrt_llvm => traced(sqrt),
        :sqrt_llvm_fast => traced(sqrt),
        :floor_llvm => traced(floor),
        :ceil_llvm => traced(ceil),
        :trunc_llvm => traced(trunc),
        :rint_llvm => traced(round),
        :sitofp => convert_traced,
        :uitofp => convert_traced,
        :fptosi => convert_traced,
        :fptoui => convert_traced,
        :fpext => convert_traced,
        :fptrunc => convert_traced,
        :sext_int => convert_traced,
        :zext_int => convert_traced,
        :trunc_int => convert_traced,
    )
        isdefined(I, name) || continue
        TRACED_INTRINSICS[getfield(I, name)] = op
    end
end

# Induction values: integer arithmetic stays `offset + step * k`, and a comparison
# is decided for the iterations of the segment at once. One that changes within
# them is decided as in the first iteration, and the segment ends before the
# change. Anything else is computed on the traced number.

const HostWord = Union{Int64,UInt64}

# `offset + step * k` as `(step, offset)`; a host integer has step zero.
affine(x::Induction) = (Int128(x.step), Int128(x.offset))
affine(x::HostWord) = (Int128(0), Int128(reinterpret(Int64, x)))
affine(@nospecialize(x)) = nothing

function affine_difference(@nospecialize(a), @nospecialize(b))
    a isa Induction && b isa Induction && a.segment !== b.segment && return nothing
    x, y = affine(a), affine(b)
    (x === nothing || y === nothing) && return nothing
    return (x[1] - y[1], x[2] - y[2])
end

# The value `offset + step * k` of the type and segment of `like`; a host integer
# when it does not depend on `k`. `nothing` when it leaves the 64-bit range.
function induction(like::Induction, step::Int128, offset::Int128)
    fits(v) = typemin(Int64) <= v <= typemax(Int64)
    fits(step) && fits(offset) || return nothing
    if step == 0
        word = Int64(offset)
        return Some(like.type === Int64 ? word : reinterpret(UInt64, word))
    end
    # Julia's arithmetic wraps: keep the segment to iterations that do not.
    last = step > 0 ? (typemax(Int64) - offset) ÷ step : (offset - typemin(Int64)) ÷ -step
    restrict!(like.segment, last + 1)
    return Some(Induction(like.counter, Int64(step), Int64(offset), like.type, like.segment))
end

function restrict!(segment::Segment, iterations::Integer)
    iterations < segment.limit && (segment.limit = max(Int(iterations), 0))
    return segment
end

# Whether `offset + step * k` is negative at `k = 0`; the segment ends before the
# first `k` at which that changes.
function holds_negative!(segment::Segment, step::Int128, offset::Int128)
    now = offset < 0
    if now && step > 0
        restrict!(segment, cld(-offset, step))
    elseif !now && step < 0
        restrict!(segment, fld(offset, -step) + 1)
    end
    return now
end

# The same for being zero.
function holds_zero!(segment::Segment, step::Int128, offset::Int128)
    now = offset == 0
    step == 0 && return now
    if now
        restrict!(segment, 1)
    else
        k, r = fldmod(-offset, step)
        r == 0 && k >= 1 && restrict!(segment, k)
    end
    return now
end

# `a < b` on the bit patterns as unsigned integers.
function holds_below!(segment::Segment, a::NTuple{2,Int128}, b::NTuple{2,Int128})
    negative_a = holds_negative!(segment, a...)
    negative_b = holds_negative!(segment, b...)
    negative_a == negative_b || return negative_b
    return holds_negative!(segment, a[1] - b[1], a[2] - b[2])
end

function induction_intrinsic(f::Core.IntrinsicFunction, args::Vector{Any})
    I = Core.Intrinsics
    if f === I.bitcast
        length(args) == 2 || return nothing
        T, x = args[1], args[2]
        x isa Induction && (T === Int64 || T === UInt64) || return nothing
        return Some(Induction(x.counter, x.step, x.offset, T, x.segment))
    elseif f === I.neg_int
        x = args[1]
        return induction(x, -Int128(x.step), -Int128(x.offset))
    end
    length(args) == 2 || return nothing
    a, b = affine(args[1]), affine(args[2])
    (a === nothing || b === nothing) && return nothing
    like = args[1] isa Induction ? args[1] : args[2]
    if args[1] isa Induction && args[2] isa Induction
        args[1].segment === args[2].segment || return nothing
    end
    segment = like.segment
    if f === I.add_int
        return induction(like, a[1] + b[1], a[2] + b[2])
    elseif f === I.sub_int
        return induction(like, a[1] - b[1], a[2] - b[2])
    elseif f === I.mul_int
        a[1] == 0 && return induction(like, a[2] * b[1], a[2] * b[2])
        b[1] == 0 && return induction(like, a[1] * b[2], a[2] * b[2])
        return nothing
    elseif f === I.eq_int
        return Some(holds_zero!(segment, a[1] - b[1], a[2] - b[2]))
    elseif f === I.ne_int
        return Some(!holds_zero!(segment, a[1] - b[1], a[2] - b[2]))
    elseif f === I.slt_int
        return Some(holds_negative!(segment, a[1] - b[1], a[2] - b[2]))
    elseif f === I.sle_int
        return Some(!holds_negative!(segment, b[1] - a[1], b[2] - a[2]))
    elseif f === I.ult_int
        return Some(holds_below!(segment, a, b))
    elseif f === I.ule_int
        return Some(!holds_below!(segment, b, a))
    end
    return nothing
end
