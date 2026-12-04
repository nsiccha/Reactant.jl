# Rolling a loop that the host controls.
#
# A loop whose carried values are host values runs at emission. When its body emits
# operations (a store per cell, a read at the loop index), that leaves one copy of
# the body per iteration in the program. Such a loop is rolled in segments instead:
# a run of iterations that all take the same path through the body becomes one
# counted `stablehlo.while`, and the host carries on after it.
#
# The body is emitted once for the whole segment. A host integer that advances by a
# fixed step enters it as an `Induction` value, so the host still decides the
# comparisons the loop is controlled by (the exit test, a bounds check) for all
# iterations at once, and each decision bounds how many iterations the segment has.
# What an iteration leaves in each carry is compared with the plan it was emitted
# under. A plan that does not hold is corrected and the body emitted again; when
# none holds, the loop stays unrolled, as before.

"Whether loops that the host controls are rolled when their body emits operations."
const ROLL_HOST_LOOPS = Ref(true)

"""
A loop that the host controls is rolled once this many of its iterations have
emitted operations, or, when the number of iterations is known beforehand, when
at least this many are left. Shorter loops stay unrolled.
"""
const ROLL_AFTER = Ref(8)

const MAX_SEGMENT_FAILURES = 2
const MAX_REFINEMENTS = 4

# Why the loop at a statement was last left unrolled, for the unrolling warning.
const NOT_ROLLED = IdDict{Any,String}()
# The error that last ended an attempt to roll a loop, and its backtrace.
const LAST_FAILURE = Ref{Any}(nothing)

mutable struct Attempts
    emitting::Int    # emitting host iterations since the last segment
    failures::Int
    hold::Bool       # a segment was rolled and no attempt has failed since
end
Attempts() = Attempts(0, 0, false)

# Whether the host iteration that began at `emissions` emitted operations.
function emitted!(a::Attempts, emissions::Int)
    EMISSIONS[] == emissions && return false
    a.emitting += 1
    return true
end

# `rolls`: the loop would be rolled anyway, or is known to be long enough.
function wanted(a::Attempts, rolls::Bool)
    return ROLL_HOST_LOOPS[] &&
           a.failures < MAX_SEGMENT_FAILURES &&
           (rolls || a.hold || a.emitting >= ROLL_AFTER[])
end

# Carries traced from the start: one host iteration first, so that a segment, in
# which an integer the loop steps stays a host value (an induction value), is
# tried before the general loop, in which every carry is traced.
function segment_first(attempts::Attempts, @nospecialize(previous))
    return previous === nothing && ROLL_HOST_LOOPS[] && attempts.failures < MAX_SEGMENT_FAILURES
end

failed!(a::Attempts) = (a.failures += 1; a.hold = false; a)
rolled!(a::Attempts) = (a.hold = true; a)

# What a carry is in iteration `k` of a segment.
struct Fixed       # the same host value
    value::Any
end
struct Stepped     # the host integer `offset + step * k`
    step::Int
    offset::Int
    type::DataType
end
struct Threaded    # a traced value the loop carries
    carry::Any
end
struct Pending     # a host number that turned out to change: threaded from the next emission on
    value::Any
end
struct Composite   # an immutable value, planned field by field
    type::Any
    standin::Bool
    parts::Vector{Any}
end

struct Unknown end

struct NotRolled <: Exception
    reason::String
end
struct Refined <: Exception end

function plan(fr::Frame, @nospecialize(previous), @nospecialize(current))
    # An unassigned slot is a traced type too: it stays unassigned.
    current isa Union{MissingTracedValue,Induction} && return Fixed(current)
    current isa TracedType && return Threaded(carry(fr, current))
    if current isa HostWord
        typeof(previous) === typeof(current) && previous != current || return Fixed(current)
        step = reinterpret(Int64, current) - reinterpret(Int64, previous)
        return Stepped(step, reinterpret(Int64, current), typeof(current))
    elseif current isa Standin
        known = previous isa Standin && previous.type === current.type
        parts = Any[
            plan(fr, known ? previous.fields[i] : Unknown(), current.fields[i]) for
            i in eachindex(current.fields)
        ]
        return Composite(current.type, true, parts)
    end
    T = typeof(current)
    if composite(current)
        known = typeof(previous) === T
        parts = Any[
            plan(fr, known ? getfield(previous, i) : Unknown(), getfield(current, i)) for
            i in 1:nfields(current)
        ]
        all(p -> p isa Fixed, parts) && return Fixed(current)
        return Composite(T, false, parts)
    end
    ismutable(current) &&
        has_traced(current) &&
        throw(NotRolled("it carries a mutable value of type $(T) that holds traced values"))
    return Fixed(current)
end

# An immutable value with fields, all of them assigned.
function composite(@nospecialize(x))
    x isa Union{Tuple,NamedTuple} && return true
    x isa Union{Number,AbstractString,Symbol,Type,Module} && return false
    T = typeof(x)
    isstructtype(T) && !ismutabletype(T) && fieldcount(T) > 0 || return false
    for i in 1:fieldcount(T)
        isdefined(x, i) || return false
    end
    return true
end

# The traced carries of the plans, in the order `carried` takes them.
function threads!(list::Vector{Any}, plans::Vector{Any})
    for plan in plans
        if plan isa Threaded
            push!(list, plan.carry)
        elseif plan isa Composite
            threads!(list, plan.parts)
        end
    end
    return list
end

# Outside the loop's regions: the carry of a number that is threaded from now on.
function thread_pending!(fr::Frame, plans::Vector{Any})
    for i in eachindex(plans)
        p = plans[i]
        if p isa Pending
            plans[i] = Threaded(carry(fr, p.value))
        elseif p isa Composite
            thread_pending!(fr, p.parts)
        end
    end
    return plans
end

# A host array of traced numbers that a segment reads or writes at a position
# that steps with the loop, as RK's plates write each cell's value into an output
# vector. The loop carries the array's contents as one traced vector, which each
# iteration reads and writes, and the positions the segment writes are written
# back into the host array once it is rolled. The first such access registers the
# array and emits the segment again (`Refined`). Another use of the array in the
# segment, which would see the host elements of before the loop, is not rolled.
mutable struct Stored
    const store::Any         # the host array, or (Julia 1.11 and later) its memory
    const type::DataType     # the number type of its traced elements
    initial::Any             # its contents as a traced vector, before the loop
    inside::Any              # the vector the iteration being emitted reads and writes
    const writes::Vector{NTuple{2,Int}}   # (step, offset) of each position written
end
Stored(store, T::DataType) = Stored(store, T, nothing, nothing, NTuple{2,Int}[])

struct Storage
    records::Vector{Stored}
    index::IdDict{Any,Stored}   # a store => its record
    # The host arrays of traced numbers the loop's captures reach: only these are
    # carried, since an array made in the loop has no contents before it.
    hosts::Base.IdSet{Any}
    # The loop's traced captures, and Reactant's copy of each host array among
    # them that the iteration being emitted sees => that array (see `copied!`).
    captured::Tuple
    copies::IdDict{Any,Any}
end
function Storage(@nospecialize(captured::Tuple), hosts::Base.IdSet{Any})
    return Storage(Stored[], IdDict{Any,Stored}(), hosts, captured, IdDict{Any,Any}())
end

# The host arrays of traced numbers that `x` is or contains.
function host_arrays!(hosts::Base.IdSet{Any}, seen::Base.IdSet{Any}, @nospecialize(x))
    x isa TracedType && return hosts
    x isa Union{Type,Module,Symbol,AbstractString,Core.MethodInstance,Method} &&
        return hosts
    T = typeof(x)
    isprimitivetype(T) && return hosts
    if x isa Array
        eltype(x) <: TracedRNumber && return push!(hosts, x)
        isbitstype(eltype(x)) && return hosts
        x in seen && return hosts
        push!(seen, x)
        for i in eachindex(x)
            isassigned(x, i) && host_arrays!(hosts, seen, x[i])
        end
        return hosts
    end
    if ismutabletype(T)
        x in seen && return hosts
        push!(seen, x)
    end
    for i in 1:fieldcount(T)
        isdefined(x, i) && host_arrays!(hosts, seen, getfield(x, i))
    end
    return hosts
end

# Reactant builds a loop region from copies of its operands: a host array of
# traced numbers among them is a new array of new numbers, the region's
# arguments. Each such copy in `inside`, the operands as the region received
# them, => the array in `outside` it was made from; on Julia 1.11 and later
# also the copy's memory => the array's, which inlined code indexes.
function copied!(
    copies::IdDict{Any,Any}, seen::Base.IdSet{Any}, @nospecialize(outside), @nospecialize(inside)
)
    outside === inside && return copies
    outside isa TracedType && return copies
    if outside isa Tuple && inside isa Tuple
        for (o, i) in zip(outside, inside)
            copied!(copies, seen, o, i)
        end
        return copies
    end
    outside isa Array && inside isa Array && size(outside) == size(inside) ||
        typeof(outside) === typeof(inside) || return copies
    if outside isa Array
        if eltype(outside) <: TracedRNumber
            copies[inside] = outside
            copied, original = first(host_store(inside)), first(host_store(outside))
            copied === inside || (copies[copied] = original)
            return copies
        end
        outside in seen && return copies
        push!(seen, outside)
        for i in eachindex(outside)
            isassigned(outside, i) && isassigned(inside, i) &&
                copied!(copies, seen, outside[i], inside[i])
        end
        return copies
    end
    T = typeof(outside)
    isprimitivetype(T) && return copies
    if ismutabletype(T)
        outside in seen && return copies
        push!(seen, outside)
    end
    for i in 1:fieldcount(T)
        isdefined(outside, i) && isdefined(inside, i) &&
            copied!(copies, seen, getfield(outside, i), getfield(inside, i))
    end
    return copies
end

# The store's contents as a traced vector (an unassigned element as zero), once,
# outside the loop.
function stored_initial!(record::Stored)
    record.initial === nothing || return record.initial
    T = record.type
    store = record.store
    zero_cell = Reactant.promote_to(TracedRNumber{T}, zero(T))
    cells = [
        Reactant.broadcast_to_size(isassigned(store, i) ? store[i] : zero_cell, (1,)) for
        i in eachindex(store)
    ]
    record.initial = Ops.concatenate(cells, 1)
    return record.initial
end

function stored_carry(record::Stored)
    initial = stored_initial!(record)
    return TracedRArray{record.type,1}((), initial.mlir_data, size(initial))
end

# After a rolled segment of `iterations` iterations: each position it wrote takes
# the element the loop left there.
function write_back!(record::Stored, final::TracedRArray, iterations::Int)
    store = record.store
    for (step, offset) in unique(record.writes)
        for k in 0:(step == 0 ? 0 : iterations - 1)
            position = offset + step * k
            checkbounds(Bool, store, position) || continue
            store[position] = Reactant.@allowscalar final[position]
        end
    end
    return nothing
end

struct SegmentState
    frame::Frame
    op::Union{WhileOp,ForOp,LoopOp}
    keys::Vector{Any}
    plans::Vector{Any}
    segment::Segment
    induction::Union{Nothing,Stepped}   # the induction variable of a counted loop
    storage::Storage
end

const CURRENT_SEGMENT = ScopedValues.ScopedValue{Union{Nothing,SegmentState}}(nothing)

struct SegmentCondition end
struct SegmentBody end

function Reactant.call_with_reactant(::SegmentCondition, carries, invariants)
    return traced(<)(carries[1], invariants[end])
end
function Reactant.call_with_reactant(::SegmentBody, carries, invariants)
    return emit_segment(CURRENT_SEGMENT[]::SegmentState, carries, invariants)
end

mutable struct Check
    const frame::Frame
    const segment::Segment
    const counter::TracedRNumber{Int}
    const threads::Vector{Any}
    const locals::IdDict{Any,Any}   # a `Threaded` plan => its carry inside the region
    const updates::Vector{Tuple{TracedType,Reactant.MLIR.IR.Value}}
    position::Int
    refined::Bool
end

# The value of a carry in the iteration being emitted.
function carried(ctx::Check, @nospecialize(plan))
    plan isa Fixed && return plan.value
    plan isa Stepped &&
        return Induction(ctx.counter, plan.step, plan.offset, plan.type, ctx.segment)
    if plan isa Threaded
        value = ctx.threads[ctx.position += 1]
        ctx.locals[plan] = value
        return value
    end
    plan isa Composite || error("unexpected carry plan $(typeof(plan))")
    parts = Any[carried(ctx, p) for p in plan.parts]
    plan.standin && return Standin(plan.type, parts)
    return assemble(ctx.frame, plan.type, parts)
end

function assemble(fr::Frame, @nospecialize(T), parts::Vector{Any})
    T <: Tuple && return Tuple(parts)
    T <: NamedTuple && return NamedTuple{fieldnames(T)}(Tuple(parts))
    return construct(fr, T, parts)
end

function emit_segment(state::SegmentState, carries, invariants)
    op = state.op
    fr = fork(state.frame; exits=false)
    bind!(fr, state.keys, invariants)
    empty!(state.storage.copies)
    copied!(state.storage.copies, Base.IdSet{Any}(), state.storage.captured, invariants)
    counter = carries[1]
    threads = length(threads!(Any[], state.plans))
    for (j, record) in enumerate(state.storage.records)
        record.inside = carries[1 + threads + j]
        empty!(record.writes)
    end
    ctx = Check(
        fr,
        state.segment,
        counter,
        Any[carries[i] for i in 2:(1 + threads)],
        IdDict{Any,Any}(),
        Tuple{TracedType,Reactant.MLIR.IR.Value}[],
        0,
        false,
    )
    values = Tuple(Any[carried(ctx, p) for p in state.plans])
    next = if op isa LoopOp
        outcome = iteration_of_general_loop(fr, op.body, values)
        outcome[1] === false || throw(NotRolled(undecided(outcome[1])))
        Base.tail(outcome)
    elseif op isa ForOp
        iv = state.induction::Stepped
        bind!(fr, op.iv_arg, Induction(counter, iv.step, iv.offset, iv.type, state.segment))
        bind!(fr, op.body.args, values)
        outcome = emit_block(fr, op.body)
        outcome isa Yielded || unsupported(fr, "a loop body that does not continue")
        outcome.values
    else
        bind!(fr, op.before.args, values)
        outcome = emit_block(fr, op.before)
        outcome isa Conditioned || unsupported(fr, "a loop condition that does not yield")
        outcome.condition === true || throw(NotRolled(undecided(outcome.condition)))
        bind!(fr, op.after.args, outcome.values)
        outcome = emit_block(fr, op.after)
        outcome isa Yielded || unsupported(fr, "a loop body that does not continue")
        outcome.values
    end
    nfields(next) == length(state.plans) ||
        unsupported(fr, "a loop that changes how many values it carries")
    for i in eachindex(state.plans)
        better = check!(ctx, state.plans[i], getfield(next, i))
        better === nothing && continue
        state.plans[i] = better
        ctx.refined = true
    end
    ctx.refined && throw(Refined())
    push!(ctx.updates, (counter, traced(+)(counter, 1).mlir_data))
    for (c, data) in ctx.updates
        Reactant.TracedUtils.set_mlir_data!(c, data)
    end
    return nothing
end

function undecided(@nospecialize(condition))
    condition isa Bool && return "it ends in the iteration it would be rolled from"
    return "whether it continues depends on a traced value"
end

# Compare what an iteration leaves in a carry with its plan: `nothing` when the
# plan holds, otherwise the plan to emit the body under instead.
function check!(ctx::Check, plan::Fixed, @nospecialize(next))
    value = plan.value
    value isa MissingTracedValue && next isa MissingTracedValue && return nothing
    next === value && return nothing
    if value isa HostWord
        word = reinterpret(Int64, value)
        if next isa Induction && next.segment === ctx.segment && next.type === typeof(value)
            next.offset - next.step == word && return Stepped(next.step, word, typeof(value))
        elseif typeof(next) === typeof(value)
            return Stepped(reinterpret(Int64, next) - word, word, typeof(value))
        end
    end
    value isa Number && next isa Union{Number,Induction} && return Pending(value)
    if composite(value)
        parts = parts_of(next, typeof(value))
        if parts !== nothing
            plans = Any[Fixed(getfield(value, i)) for i in 1:nfields(value)]
            refined = false
            for i in eachindex(plans)
                better = check!(ctx, plans[i], parts[i])
                better === nothing && continue
                plans[i] = better
                refined = true
            end
            return refined ? Composite(typeof(value), false, plans) : nothing
        end
    end
    throw(
        NotRolled(
            "a value of type $(typeof(value)) that it carries becomes one of type " *
            "$(hosttype(next))",
        ),
    )
end

function check!(ctx::Check, plan::Stepped, @nospecialize(next))
    if next isa Induction && next.segment === ctx.segment && next.type === plan.type
        next.step == plan.step && next.offset - next.step == plan.offset && return nothing
        next.offset - next.step == plan.offset &&
            return Stepped(next.step, plan.offset, plan.type)
        if next.step == plan.step
            # The body adds a constant, which is then the step.
            added = next.offset - plan.offset
            added == 0 && return Fixed(word(plan.offset, plan.type))
            return Stepped(added, plan.offset, plan.type)
        end
    end
    next isa Union{Number,Induction} || throw(
        NotRolled("an integer that it carries becomes a value of type $(hosttype(next))")
    )
    return Pending(word(plan.offset, plan.type))
end

word(bits::Int64, T::DataType) = T === Int64 ? bits : reinterpret(UInt64, bits)

function check!(ctx::Check, plan::Threaded, @nospecialize(next))
    collect_updates!(ctx.updates, ctx.frame, ctx.locals[plan], reify(next))
    return nothing
end

function check!(ctx::Check, plan::Composite, @nospecialize(next))
    parts = parts_of(next, plan.type)
    parts === nothing && throw(
        NotRolled(
            "a value of type $(plan.type) that it carries becomes one of type " *
            "$(hosttype(next))",
        ),
    )
    for i in eachindex(plan.parts)
        better = check!(ctx, plan.parts[i], parts[i])
        better === nothing && continue
        plan.parts[i] = better
        ctx.refined = true
    end
    return nothing
end

# The fields of `x` when it is a value of type `T` or stands in for one.
function parts_of(@nospecialize(x), @nospecialize(T))
    x isa Standin && return x.type === T ? x.fields : nothing
    if T <: Tuple
        x isa Tuple && nfields(x) == fieldcount(T) || return nothing
    elseif T <: NamedTuple
        x isa NamedTuple && fieldnames(typeof(x)) == fieldnames(T) || return nothing
    else
        typeof(x) === T || return nothing
    end
    return Any[getfield(x, i) for i in 1:nfields(x)]
end

# A carry after `iterations` iterations of the segment.
function settled(fr::Frame, @nospecialize(plan), iterations::Int)
    plan isa Fixed && return plan.value
    plan isa Stepped && return word(plan.offset + plan.step * iterations, plan.type)
    plan isa Threaded && return plan.carry
    plan isa Composite || error("unexpected carry plan $(typeof(plan))")
    parts = Any[settled(fr, p, iterations) for p in plan.parts]
    return assemble(fr, plan.type, parts)
end

# Roll the iterations that follow `current`, the carries the last host iteration
# left, which began with `previous`. Returns the carries after the segment and
# its number of iterations, or `nothing` when the loop is not rolled from here.
function roll_segment(
    fr::Frame,
    op::Union{WhileOp,ForOp,LoopOp},
    @nospecialize(previous::Tuple),
    @nospecialize(current::Tuple),
    limit::Int=typemax(Int),
    induction::Union{Nothing,Stepped}=nothing,
)
    nfields(previous) == nfields(current) || return nothing
    site = (fr.code, fr.pc)
    plans = try
        Any[plan(fr, getfield(previous, i), getfield(current, i)) for i in 1:nfields(current)]
    catch err
        err isa Union{NotRolled,FrontendError} || rethrow()
        NOT_ROLLED[site] = err isa NotRolled ? err.reason : err.message
        return nothing
    end
    free = captures(op, op isa ForOp ? Any[op.step] : Any[], nothing)
    keys, invariants = traced_captures(fr, free)
    push!(keys, Bound())
    functions = module_functions()
    hosts, seen = Base.IdSet{Any}(), Base.IdSet{Any}()
    foreach(key -> host_arrays!(hosts, seen, operand(fr, key)), free)
    storage = Storage(invariants, hosts)
    for _ in 1:MAX_REFINEMENTS
        thread_pending!(fr, plans)
        segment = Segment(limit)
        # The iteration count is known once the body is emitted.
        count = Ops.constant(0)
        bound = Reactant.MLIR.IR.op_owner(count.mlir_data)
        stored = Any[stored_carry(record) for record in storage.records]
        carries = (Ops.constant(0), threads!(Any[], plans)..., stored...)
        state = SegmentState(fr, op, keys, plans, segment, induction, storage)
        try
            ScopedValues.@with CURRENT_SEGMENT => state begin
                Ops.while_loop(
                    SegmentCondition(),
                    SegmentBody(),
                    carries,
                    (invariants..., count);
                    track_numbers=Union{},
                )
            end
        catch err
            err isa InterruptException && rethrow()
            discard_functions!(functions)
            err isa Refined && continue
            NOT_ROLLED[site] = err isa NotRolled ? err.reason : sprint(showerror, err)
            LAST_FAILURE[] = (err, catch_backtrace())
            return nothing
        end
        iterations = segment.limit
        iterations == typemax(Int) &&
            throw(FrontendError("a loop that never ends ($(describe(fr))) is not supported"))
        set_constant!(bound, iterations)
        for (record, final) in zip(storage.records, stored)
            write_back!(record, final, iterations)
        end
        delete!(NOT_ROLLED, site)
        return Tuple(Any[settled(fr, p, iterations) for p in plans]), iterations
    end
    NOT_ROLLED[site] = "its carried values did not settle into a pattern"
    return nothing
end

# The functions of the module being built: the region builders add one per
# region and take it out again, except when emitting the region fails.
function module_functions()
    n = 0
    for _ in Reactant.MLIR.IR.body(Reactant.MLIR.IR.current_module())
        n += 1
    end
    return n
end

function discard_functions!(kept::Int)
    functions = Reactant.MLIR.IR.Operation[]
    for f in Reactant.MLIR.IR.body(Reactant.MLIR.IR.current_module())
        push!(functions, f)
    end
    for f in @view functions[(kept + 1):end]
        Reactant.MLIR.IR.rmfromparent!(f)
    end
    return nothing
end

function set_constant!(op::Reactant.MLIR.IR.Operation, value::Int)
    type = Reactant.MLIR.IR.TensorType(Int[], Reactant.MLIR.IR.Type(Int))
    attribute = Reactant.MLIR.API.mlirDenseElementsAttrSplatGet(
        type, Ops._fill_element_attr(value)
    )
    Reactant.MLIR.IR.setattr!(op, "value", attribute)
    return op
end

# Region values are traced field by field.
function Reactant.make_tracer(seen, s::Standin, @nospecialize(path), mode; kwargs...)
    types = mode == Reactant.TracedToTypes
    fields = types ? path : Reactant.append_path(path, 2)
    return Standin(
        s.type,
        Any[
            Reactant.make_tracer(
                seen, v, types ? path : Reactant.append_path(fields, i), mode; kwargs...
            ) for (i, v) in enumerate(s.fields)
        ],
    )
end
function Reactant.make_tracer(seen, x::Induction, @nospecialize(path), mode; kwargs...)
    subpath = mode == Reactant.TracedToTypes ? path : Reactant.append_path(path, 1)
    counter = Reactant.make_tracer(seen, x.counter, subpath, mode; kwargs...)
    return Induction(counter, x.step, x.offset, x.type, x.segment)
end
