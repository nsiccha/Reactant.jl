# The emitter: an interpreter over structured IR. Control flow is in regions.jl.

# The iterator state of a `TracedUnitRange`, whose `iterate` cannot decide
# termination on the host; the `=== nothing` test becomes a traced comparison.
struct Iteration{I,S}
    i::I
    stop::S
end

# A traced range crosses a region as its endpoints; Reactant's tracer does not
# handle the range type.
struct RangeCapture{S,T}
    start::S
    stop::T
    length::Int
end

# An immutable value whose fields no longer fit its type: a `CartesianIndex` whose
# coordinates became traced integers, say. It is made where `:new` would make the
# value, read through `getfield`, and dispatched on as `type`.
struct Standin
    type::DataType
    fields::Vector{Any}
end

# The iterations `0:limit-1` of a loop segment being rolled all take the path
# being emitted; a decision that holds for fewer of them lowers the limit.
mutable struct Segment
    limit::Int
end

# The integer `offset + step * k` in iteration `k` of a rolled segment, `k` being
# the segment's traced counter. The host adds to it and decides its comparisons
# with host integers for every iteration at once; anywhere else it is the traced
# number it describes (`reify`).
struct Induction
    counter::TracedRNumber{Int}
    step::Int
    offset::Int
    type::DataType   # the integer type it stands for: Int64 or UInt64
    segment::Segment
end

# Where the iteration of a host `CartesianIndices` over several axes is: the
# linear position of the current cell. `iterate` returns it for the pair of cell
# and state, and it is `nothing` once the position is past the last cell.
struct Walk
    cells::Any
    position::Any   # a host integer, an induction value or a traced integer
end

const Symbolic = Union{Induction,Standin}

# A host array of numbers read at a traced position, the loop index of a rolled
# loop, is read as a constant there: inside the loop the array is not written
# there, so its contents are those the loop began with. Writing it at a traced
# position is not supported, nor reading another array there. On Julia 1.11 and
# later the position is a reference into the array's memory (`memoryrefnew`),
# read by `memoryrefget`.
struct HostElement
    memory::Any        # the host `Memory`
    position::Any      # one-based, a traced integer
    induction::Bool    # the position is an induction value's: the loop may stay unrolled
end

constant_elements(@nospecialize(a)) = a isa AbstractArray && eltype(a) <: Reactant.ReactantPrimitive

# The element of host array `a` at the traced `indices`: one linear index or one per dimension.
function read_constant(a::AbstractArray{T}, indices::Vector{Any}) where {T}
    data = length(indices) == 1 ? collect(vec(a)) : a
    values = Reactant.promote_to(TracedRArray{T,ndims(data)}, data)
    return Reactant.@allowscalar values[indices...]
end

# Whether `x` is a stand-in or an induction value, or a tuple holding one.
function symbolic(@nospecialize(x))
    x isa Symbolic && return true
    return x isa Union{Tuple,NamedTuple} && tuple_any(symbolic, x)
end

holds_standin(@nospecialize(x)) =
    x isa Standin || (x isa Union{Tuple,NamedTuple} && tuple_any(holds_standin, x))

# The type inference saw where `x` is now a stand-in: methods are looked up by it.
function hosttype(@nospecialize(x))
    x isa Symbolic && return x.type
    if x isa Tuple && tuple_any(symbolic, x)
        return Tuple{Any[hosttype(getfield(x, i)) for i in 1:nfields(x)]...}
    elseif x isa NamedTuple && tuple_any(symbolic, x)
        return NamedTuple{fieldnames(typeof(x)),hosttype(Tuple(x))}
    end
    return Core.Typeof(x)
end

# The traced number an induction value describes; tuples and stand-ins are
# searched. Never the counter itself, which the loop updates in place.
function reify(x::Induction)
    k = x.counter
    value = if x.step == 1
        TracedRNumber{Int}((), k.mlir_data)
    else
        Reactant.call_with_reactant(*, k, x.step)
    end
    x.offset == 0 || (value = Reactant.call_with_reactant(+, value, x.offset))
    x.type === Int || (value = Ops.convert(TracedRNumber{x.type}, value))
    return value
end
reify(x::Standin) = Standin(x.type, Any[reify(v) for v in x.fields])
function reify(@nospecialize(x))
    x isa Tuple && tuple_any(symbolic, x) && return tuple_map(reify, x)
    x isa NamedTuple && tuple_any(symbolic, x) &&
        return NamedTuple{fieldnames(typeof(x))}(tuple_map(reify, x))
    return x
end

function standin_field(fr, x::Standin, @nospecialize(field))
    i = field isa Symbol ? Base.fieldindex(x.type, field, false) : field
    i isa Int && 1 <= i <= length(x.fields) ||
        unsupported(fr, "field `$(field)` of a value of type $(x.type)")
    return x.fields[i]
end

# Emission state of one method activation; regions fork it.
mutable struct Frame
    const code::Code
    const arguments::Vector{Any}   # Argument(n) => arguments[n]; arguments[1] is the callee
    const ssa::Vector{Any}         # SSAValue(id) => ssa[id]
    const blockargs::Vector{Any}   # BlockArgument(id) => blockargs[id]
    const parent::Union{Nothing,Frame}
    pc::Int                        # SSA index being emitted, for diagnostics
    exits::Bool                    # in a general loop body: continue/break yield (done, values...)
end

function Frame(
    code::Code, @nospecialize(f), args::Vector{Any}, parent::Union{Nothing,Frame}
)
    sci = code.sci
    return Frame(
        code,
        pack_arguments(code.method, f, args),
        Vector{Any}(undef, sci.max_ssa_idx),
        Vector{Any}(undef, sci.max_arg_idx),
        parent,
        0,
        false,
    )
end

function fork(fr::Frame; exits::Bool=fr.exits)
    return Frame(
        fr.code,
        copy(fr.arguments),
        copy(fr.ssa),
        copy(fr.blockargs),
        fr.parent,
        fr.pc,
        exits,
    )
end

# Makes `dest` a fresh fork of `source` again, for the next host loop iteration.
function reset_frame!(dest::Frame, source::Frame; exits::Bool=source.exits)
    copyto!(dest.arguments, source.arguments)
    copyto!(dest.ssa, source.ssa)
    copyto!(dest.blockargs, source.blockargs)
    dest.pc = source.pc
    dest.exits = exits
    return dest
end

# A vararg method receives its trailing arguments as one tuple.
function pack_arguments(method::Method, @nospecialize(f), args::Vector{Any})
    method.isva || return Any[f, args...]
    fixed = Int(method.nargs) - 2
    return Any[f, args[1:fixed]..., Tuple(@view args[(fixed + 1):end])]
end

@inline function operand(fr::Frame, x::PreparedOperand)
    kind = x.kind
    kind === SSA && return fr.ssa[x.index]
    kind === ARGUMENT && return fr.arguments[x.index]
    kind === BLOCK_ARGUMENT && return fr.blockargs[x.index]
    if kind === GLOBAL
        ref = x.value::GlobalRef
        return getglobal(ref.mod, ref.name)
    elseif kind === UNDEFINED
        return operand(fr, x.value::Undef)
    elseif kind === STATIC_PARAMETER
        return fr.code.sparams[x.index]
    end
    return x.value
end

operand(::Frame, @nospecialize(x)) = x
operand(fr::Frame, x::Core.SSAValue) = fr.ssa[x.id]
operand(fr::Frame, x::Core.Argument) = fr.arguments[x.n]
operand(fr::Frame, x::BlockArgument) = fr.blockargs[x.id]
operand(fr::Frame, x::Core.PiNode) = operand(fr, x.val)
operand(fr::Frame, x::QuoteNode) = x.value isa Undef ? operand(fr, x.value) : x.value
operand(::Frame, x::GlobalRef) = getglobal(x.mod, x.name)
# An `undef` operand is never read on its path; a number is materialized so that
# a slot undefined in both branches of a traced `if` needs no filling.
function operand(::Frame, u::Undef)
    T = u.type
    T isa DataType && T <: Number && return zero(T)
    return MissingTracedValue()
end

operands(fr::Frame, xs) = Any[operand(fr, x) for x in xs]

# `any`, `all` and `map` that do not specialize on the tuple's type, which the
# Base functions do, once per tuple type of the program.
function tuple_any(f, @nospecialize(t::Union{Tuple,NamedTuple}))
    for i in 1:nfields(t)
        f(getfield(t, i)) && return true
    end
    return false
end
function tuple_all(f, @nospecialize(t::Union{Tuple,NamedTuple}))
    for i in 1:nfields(t)
        f(getfield(t, i)) || return false
    end
    return true
end
function tuple_map(f, @nospecialize(t::Union{Tuple,NamedTuple}))
    values = Vector{Any}(undef, nfields(t))
    for i in 1:nfields(t)
        values[i] = f(getfield(t, i))
    end
    return Tuple(values)
end

bind!(fr::Frame, x::Core.SSAValue, @nospecialize(v)) = (fr.ssa[x.id] = v)
bind!(fr::Frame, x::Core.Argument, @nospecialize(v)) = (fr.arguments[x.n] = v)
bind!(fr::Frame, x::BlockArgument, @nospecialize(v)) = (fr.blockargs[x.id] = v)

function bind!(fr::Frame, keys::Vector, @nospecialize(values::Tuple))
    length(keys) == nfields(values) || unsupported(
        fr, "a region receiving $(nfields(values)) values for $(length(keys)) arguments"
    )
    for i in eachindex(keys)
        bind!(fr, keys[i], uncapture(getfield(values, i)))
    end
    return fr
end

uncapture(@nospecialize(v)) = v
function uncapture(v::RangeCapture)
    T = typeof(v.start)
    return Reactant.TracedUnitRange{T}(v.start, convert(T, v.stop), v.length)
end

unsupported(::Frame, what) = throw(FrontendError(string(what, " is not supported")))

# Whether `x` is or contains a traced value.
function has_traced(@nospecialize(x), seen::Base.IdSet{Any}=Base.IdSet{Any}())
    x isa TracedType && return true
    x isa Union{Type,Module,Symbol,AbstractString,Core.MethodInstance,Method} &&
        return false
    T = typeof(x)
    isprimitivetype(T) && return false
    if x isa Array   # other array types (wrappers, ranges) are searched by field
        isbitstype(eltype(x)) && return false
        for i in eachindex(x)
            isassigned(x, i) && has_traced(x[i], seen) && return true
        end
        return false
    end
    if ismutabletype(T)
        x in seen && return false
        push!(seen, x)
    end
    for i in 1:fieldcount(T)
        isdefined(x, i) && has_traced(getfield(x, i), seen) && return true
    end
    return false
end

has_traced(::Induction, ::Base.IdSet{Any}=Base.IdSet{Any}()) = true

function describe(fr::Frame)
    method = fr.code.method
    location = try
        scopes = IRStructurizer.source_location(fr.code.sci, fr.pc)
        isempty(scopes) ? "" : string(" at ", last(scopes).file, ":", last(scopes).line)
    catch
        ""
    end
    return string(method.name, " in ", method.module, location)
end

# How a block ends. Regions must yield; the function body must return.
struct Returned
    value::Any
end
struct Yielded
    values::Tuple
end
struct Conditioned
    condition::Any
    values::Tuple
end

# The rest of a block after an `if` containing a `return`: regions cannot return
# from the function, so the rest is emitted inside each branch that yields.
struct Continuation
    block::Block
    position::Int
    next::Union{Nothing,Continuation}
end

function resume(k::Continuation, fr::Frame, yielded::Tuple)
    fr.ssa[k.block.body.ssa_idxes[k.position]] = yielded
    return emit_block(fr, k.block, k.position + 1, k.next)
end

function emit_block(
    fr::Frame, block::Block, from::Int=1, k::Union{Nothing,Continuation}=nothing
)
    body = block.body
    prepared = fr.code.blocks[block]
    for position in from:length(body.ssa_idxes)
        idx = body.ssa_idxes[position]
        stmt = body.stmts[position]
        fr.pc = idx
        if stmt isa IfOp && (has_return(fr, stmt) || (fr.exits && exits_loop(fr, stmt)))
            return emit_if(fr, stmt, Continuation(block, position, k))
        end
        fr.ssa[idx] = emit_stmt(fr, prepared.statements[position], stmt)
    end
    return emit_terminator(fr, prepared.terminator, k)
end

function emit_terminator(fr::Frame, t::PreparedTerminator, k::Union{Nothing,Continuation})
    kind = t.kind
    if kind === RETURN
        return Returned(operand(fr, t.value))
    elseif kind === YIELD || kind === CONTINUE
        values = operands(fr, t.operands)
        kind === CONTINUE && fr.exits && return Yielded((false, values...))
        yielded = Tuple(values)
        return k === nothing ? Yielded(yielded) : resume(k, fr, yielded)
    elseif kind === BREAK
        fr.exits || unsupported(fr, "`break` outside a general loop")
        return Yielded((true, operands(fr, t.operands)...))
    elseif kind === CONDITION
        return Conditioned(operand(fr, t.value), Tuple(operands(fr, t.operands)))
    elseif kind === UNREACHABLE
        unsupported(fr, "code after a call that always throws")
    end
    return unsupported(fr, "a block without a terminator")
end

# Memoized in the `Code`: a block is emitted once per call and unrolled iteration.
has_return(fr::Frame, op::ControlFlowOp) = has_return(fr.code.returns, op)
function has_return(memo::IdDict{Any,Bool}, op::ControlFlowOp)
    return get!(memo, op) do
        return any(b -> has_return(memo, b), blocks(op))
    end
end
function has_return(memo::IdDict{Any,Bool}, block::Block)
    block.terminator isa Core.ReturnNode && return true
    return any(values(block.body)) do e
        return e.stmt isa ControlFlowOp && has_return(memo, e.stmt)
    end
end

# Does a branch end the enclosing loop's iteration (`continue`/`break`) on some path?
exits_loop(fr::Frame, op::IfOp) = exits_loop(fr.code.exits, op)
function exits_loop(memo::IdDict{Any,Bool}, op::IfOp)
    return get!(memo, op) do
        return any(b -> exits_loop(memo, b), blocks(op))
    end
end
function exits_loop(memo::IdDict{Any,Bool}, block::Block)
    block.terminator isa Union{BreakOp,ContinueOp} && return true
    return any(values(block.body)) do e
        return e.stmt isa IfOp && exits_loop(memo, e.stmt)
    end
end

emit_stmt(fr::Frame, @nospecialize(stmt)) = operand(fr, stmt)
emit_stmt(::Frame, ::Nothing) = nothing
emit_stmt(fr::Frame, op::IfOp) = emit_if(fr, op, nothing).values
emit_stmt(fr::Frame, op::Union{WhileOp,ForOp,LoopOp}) = emit_loop(fr, op)
emit_stmt(fr::Frame, ::Core.PhiNode) = unsupported(fr, "unstructured control flow")
function emit_stmt(fr::Frame, ::Union{Core.GotoNode,Core.GotoIfNot})
    return unsupported(fr, "unstructured control flow")
end
function emit_stmt(fr::Frame, ::Union{Core.PhiCNode,Core.UpsilonNode,ENTER_NODE})
    return unsupported(fr, "`try`/`catch`")
end
function emit_stmt(fr::Frame, ::Core.ReturnNode)
    return unsupported(fr, "code after a call that always throws")
end

const SILENT_EXPRESSIONS = (
    :meta,
    :inbounds,
    :loopinfo,
    :code_coverage_effect,
    :gc_preserve_begin,
    :gc_preserve_end,
    :aliasscope,
    :popaliasscope,
)

function emit_stmt(fr::Frame, p::PreparedStatement, @nospecialize(stmt))
    kind = p.kind
    kind === VALUE && return operand(fr, p.value)
    kind === CALL &&
        return emit_call(fr, operand(fr, p.value), operands(fr, p.operands), p.traced)
    kind === NEW && return construct(fr, operand(fr, p.value), operands(fr, p.operands))
    return emit_stmt(fr, stmt)
end

function emit_stmt(fr::Frame, ex::Expr)
    head = ex.head
    if head === :splatnew
        fields = Any[operand(fr, ex.args[2])...]
        return construct(fr, operand(fr, ex.args[1]), fields)
    elseif head === :static_parameter
        return fr.code.sparams[ex.args[1]::Int]
    elseif head === :boundscheck
        return true
    elseif head === :throw_undef_if_not
        defined = operand(fr, ex.args[2])
        defined === true && return nothing
        defined === false && throw(UndefVarError(ex.args[1]::Symbol))
        unsupported(
            fr, "reading `$(ex.args[1])`, which may be unassigned on the traced path"
        )
    elseif head in SILENT_EXPRESSIONS
        return nothing
    end
    return unsupported(fr, "the `$(head)` expression")
end

# A field that became traced after inference no longer matches the type `:new`
# was given, so the object is rebuilt through its constructor.
function construct(fr::Frame, @nospecialize(T), fields::Vector{Any})
    T isa DataType || unsupported(fr, "constructing a value of type $(T)")
    T === Walk && return Walk(fields[1], fields[2])
    held = any(symbolic, fields)
    if !held && (fields_match(T, fields) || !any(has_traced, fields))
        return ccall(
            :jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, fields, length(fields)
        )
    end
    T <: NamedTuple && return NamedTuple{fieldnames(T)}(Tuple(fields))
    # `a:b` inlined to a `UnitRange`; with traced endpoints it is Reactant's range.
    T <: UnitRange &&
        return Reactant.call_with_reactant(:, reify(fields[1]), reify(fields[2]))
    wrapper = T.name.wrapper
    closure = isempty(methods(wrapper))   # a closure type has no constructor
    if ismutabletype(T) || closure
        # These hold the traced number an induction value describes.
        held && (fields = Any[reify(v) for v in fields])
        if !any(holds_standin, fields) && fields_match(T, fields)
            return ccall(
                :jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, fields, length(fields)
            )
        end
    end
    if !ismutabletype(T) && (any(symbolic, fields) || !admits(T, fields))
        return Standin(T, fields)
    end
    if closure
        R = reparameterize(T, fields)
        return ccall(
            :jl_new_structv, Any, (Any, Ptr{Any}, UInt32), R, fields, length(fields)
        )
    end
    return wrapper(fields...)
end

# Whether some parameterization of `T` holds `fields`, so that its constructor can
# rebuild the value. A `CartesianIndex` of traced integers has none.
function admits(T::DataType, fields::Vector{Any})
    wrapper = T.name.wrapper
    body = Base.unwrap_unionall(wrapper)
    for i in eachindex(fields)
        fields[i] isa fieldtype(T, i) && continue
        declared = fieldtype(body, i)
        declared isa TypeVar && continue
        Base.has_free_typevars(declared) || return false
        Core.Typeof(fields[i]) <: Base.rewrap_unionall(declared, wrapper) || return false
    end
    return true
end

# A loop: on Julia 1.12 a closure over `T` has the type `Type{T}` in it, so `all`
# would be compiled once per struct type.
function fields_match(@nospecialize(T::DataType), fields::Vector{Any})
    for i in eachindex(fields)
        fields[i] isa fieldtype(T, i) || return false
    end
    return true
end

function reparameterize(T::DataType, fields::Vector{Any})
    body = Base.unwrap_unionall(T.name.wrapper)
    params = Any[T.parameters...]
    for i in 1:fieldcount(body)
        ft = fieldtype(body, i)
        ft isa TypeVar || continue
        j = findfirst(p -> p === ft, body.parameters)
        j === nothing || (params[j] = Core.Typeof(fields[i]))
    end
    return T.name.wrapper{params...}
end

# Builtins are handled here. Calls without traced arguments run through Reactant,
# since a host helper can still depend on its overlays or `within_compile()`,
# unless inferred to return a traced value: such a callee makes traced values from
# host ones (Reactant's `rand` on a host RNG) and may branch on them.
function emit_call(fr::Frame, @nospecialize(f), args::Vector{Any}, traced::Bool=false)
    if f isa Core.IntrinsicFunction   # intrinsics are builtins too; test them first
        return emit_intrinsic(fr, f, args)
    elseif f isa Core.Builtin
        return emit_builtin(fr, f, args, traced)
    elseif f === Base.iterate && walks(args)
        return walk(args)
    elseif traced || has_traced(f) || any(has_traced, args)
        return emit_method(f, args, fr)
    end
    return Reactant.call_with_reactant(f, args...)
end

# Counting leaf calls tells emitting loop iterations from host ones.
const EMISSIONS = Ref(0)

function leaf(@nospecialize(f), args::Vector{Any})
    passes_stored(f, args)
    EMISSIONS[] += 1
    # `Any[...]`: `map` would type its result by the arguments, compiling for each.
    operands = Any[leaf_argument(f, a) for a in args]
    for i in eachindex(operands)
        operands[i] = structure_callback(operands[i], differentiated(f, operands, i))
    end
    return Reactant.call_with_reactant(f, operands...)
end

# A leaf takes the traced number an induction value describes. A stand-in cannot
# be handed to one: `emit_method` emits such a call from the leaf's own code.
function leaf_argument(@nospecialize(f), @nospecialize(x))
    x isa Induction && return reify(x)
    symbolic(x) || return x
    holds_standin(x) && throw(
        FrontendError(
            "passing a value of type $(hosttype(x)) with traced fields to `$(f)` " *
            "is not supported",
        ),
    )
    return reify(x)
end

# Dispatch on the runtime argument types: a leaf is called through Reactant with
# user callbacks among its arguments wrapped; any other method is emitted.
function emit_method(
    @nospecialize(f), @nospecialize(args::Tuple), parent::Union{Nothing,Frame}
)
    return emit_method(f, Any[args...], parent)
end
function emit_method(@nospecialize(f), args::Vector{Any}, parent::Union{Nothing,Frame})
    f === Base.iterate && iterates_traced_range(args) && return traced_iterate(args...)
    access = stored_call(f, args)
    access === nothing || return something(access)
    Reactant.should_rewrite_call(hosttype(f)) || return leaf(f, args)
    sig = Tuple{hosttype(f),Any[hosttype(a) for a in args]...}
    # The trace's world, unchanged by method definitions while it yields.
    world = task_world()
    resolution = resolve(sig, world)
    resolution === nothing && return f(args...)   # no method: Julia raises the MethodError
    code = resolution.code
    if code === nothing
        any(holds_standin, args) || return leaf(f, args)
        spread = spread_indices(f, args)
        spread === nothing || return leaf(f, spread)
        # A leaf cannot take a stand-in: the call is emitted from the leaf's own
        # code, down to the calls that take the stand-in's fields.
        resolution = resolve(sig, world, false)
        code = resolution === nothing ? nothing : resolution.code
        code === nothing && return leaf(f, args)
    end

    fr = Frame(code, f, args, parent)
    ancestor = parent
    while ancestor !== nothing
        ancestor.code === code && throw(
            FrontendError("recursion on traced values is not supported", [describe(fr)])
        )
        ancestor = ancestor.parent
    end
    outcome = try
        emit_block(fr, code.sci.entry)
    catch err
        err isa FrontendError && push!(err.context, describe(fr))
        rethrow()
    end
    outcome isa Returned || unsupported(fr, "a function body that does not return")
    return outcome.value
end

# A segment's host arrays of traced numbers (see `Stored`): an index or
# `setindex!` call on one reads or writes the vector the loop carries for it; a
# position that steps with the loop registers it. `nothing` for any other call.
function stored_call(@nospecialize(f), args::Vector{Any})
    first = f === Base.getindex ? 2 : f === Base.setindex! ? 3 : return nothing
    length(args) >= first || return nothing
    array = args[1]
    array isa Array && eltype(array) <: TracedRNumber || return nothing
    state = CURRENT_SEGMENT[]
    state === nothing && return nothing
    # The region sees Reactant's copy of a captured host array; an array made in
    # the loop, or a copy an inner region made, is not carried.
    array = get(state.storage.copies, array, array)
    array in state.storage.hosts || return nothing
    store, base = host_store(array)
    record = get(state.storage.index, store, nothing)
    position = linear_position(array, args[first:end], state.segment)
    if record === nothing
        position isa Induction || return nothing   # the host array as it is
        record = Stored(store, Reactant.unwrapped_eltype(eltype(array)))
        push!(state.storage.records, record)
        state.storage.index[store] = record
        throw(Refined())
    end
    position === nothing && throw(
        NotRolled("it reads or writes a host array it carries at a position not stepping with it")
    )
    position = shifted(position, base)
    vector = record.inside
    index = position isa Induction ? reify(position) : position
    if f === Base.getindex
        return Some(Reactant.@allowscalar vector[index])
    end
    push!(record.writes, position isa Induction ? (position.step, position.offset) : (0, position))
    value = args[2] isa Induction ? reify(args[2]) : args[2]
    Reactant.@allowscalar vector[index] = value
    return Some(args[1])
end

# The linear position the indices of `array` name: a host integer, an induction
# value of `segment`, or `nothing`.
function linear_position(array::Array, indices::Vector{Any}, segment)
    coordinates = Any[]
    for i in indices
        if i isa Standin && i.type <: CartesianIndex
            append!(coordinates, i.fields[1])
        elseif i isa CartesianIndex
            append!(coordinates, Tuple(i))
        else
            push!(coordinates, i)
        end
    end
    length(coordinates) == 1 || length(coordinates) == ndims(array) || return nothing
    step, offset, counter = 0, 1, nothing
    stride = 1
    for (j, c) in enumerate(coordinates)
        if c isa Induction
            c.segment === segment && c.type === Int || return nothing
            counter = c.counter
            step += stride * c.step
            offset += stride * (c.offset - 1)
        elseif c isa Int
            offset += stride * (c - 1)
        else
            return nothing
        end
        j < length(coordinates) && (stride *= size(array, j))
    end
    counter === nothing && return offset
    return Induction(counter, step, offset, Int, segment)
end

shifted(position::Int, base::Int) = position + base
function shifted(position::Induction, base::Int)
    return Induction(position.counter, position.step, position.offset + base, position.type, position.segment)
end

# A host array the segment carries, handed to another call, would be read as it
# was before the loop.
function passes_stored(@nospecialize(f), args::Vector{Any})
    state = CURRENT_SEGMENT[]
    (state === nothing || isempty(state.storage.records)) && return nothing
    for a in args
        a isa Array || continue
        a = get(state.storage.copies, a, a)
        haskey(state.storage.index, Base.first(host_store(a))) &&
            throw(NotRolled("it passes a host array it carries to `$(f)`"))
    end
    return nothing
end

# Inlined code reading or writing a carried host array, which only the calls of
# `stored_call` are rolled for.
function stored_builtin(@nospecialize(f), args::Vector{Any})
    state = CURRENT_SEGMENT[]
    (state === nothing || isempty(state.storage.records)) && return nothing
    target = stored_access_target(f, args)
    target === nothing && return nothing
    store = get(state.storage.copies, Base.first(target), Base.first(target))
    haskey(state.storage.index, store) &&
        throw(NotRolled("its inlined code reads or writes a host array it carries"))
    return nothing
end

# Indexing an array at a `CartesianIndex` is indexing at its coordinates, which
# Reactant takes as traced integers.
function spread_indices(@nospecialize(f), args::Vector{Any})
    first = f === Base.getindex ? 2 : f === Base.setindex! ? 3 : return nothing
    length(args) >= first && args[1] isa AbstractArray || return nothing
    spread = Any[]
    for (i, a) in enumerate(args)
        if i >= first && a isa Standin && a.type <: CartesianIndex
            for coordinate in a.fields[1]
                push!(spread, reify(coordinate))
            end
        elseif holds_standin(a)
            return nothing
        else
            push!(spread, a)
        end
    end
    return spread
end

# The argument Enzyme differentiates: the one after the mode, as in
# `Enzyme.gradient(Reverse, f, x)` and `Enzyme.autodiff(mode, f, ...)`.
function differentiated(@nospecialize(f), args::Vector{Any}, i::Int)
    i > 1 && args[i - 1] isa Reactant.EnzymeCore.Mode || return false
    root = Base.moduleroot(parentmodule(typeof(f)))
    return root === Reactant.Enzyme || root === Reactant.EnzymeCore
end

# An object with a call method of its own, such as a prepared kernel, which is a
# struct and not a `Function`. Types are constructors.
function callable_object(@nospecialize(x))
    x isa Type && return false
    isstructtype(typeof(x)) || return false
    return !isempty(methods(x))
end

# Leaves compare Base functions by identity (`op === Base.add_sum`). A function
# given to a leaf is structured; a callable object only where Enzyme
# differentiates it, since elsewhere a leaf may take it as data and read its fields.
function structure_callback(@nospecialize(x), called::Bool=false)
    # `Enzyme.autodiff(mode, Const(loss), ...)`, as Lux's training API writes it.
    x isa Reactant.EnzymeCore.Const &&
        return Reactant.EnzymeCore.Const(structure_callback(x.val, called))
    x isa Function || (called && callable_object(x)) || return x
    x isa Program && return x
    root = Base.moduleroot(parentmodule(typeof(x)))
    (root in LEAF_ROOTS || isstdlib(root)) && return x
    return structured(x)
end

function emit_builtin(fr::Frame, @nospecialize(f), args::Vector{Any}, traced::Bool=false)
    stored_builtin(f, args)
    if any(a -> a isa Symbolic, args) || (f === Core.:(===) && any(symbolic, args))
        return emit_symbolic_builtin(fr, f, args, traced)
    end
    if f === Core._apply_iterate
        flat = Any[]
        for i in 3:length(args)
            splat!(fr, flat, args[i])
        end
        return emit_call(fr, args[2], flat, traced)
    elseif f === Core.ifelse && args[1] isa TracedRNumber{Bool}
        return Reactant.call_with_reactant(Base.ifelse, args...)
    elseif f === Core.getfield && length(args) >= 2 && args[1] isa Iteration
        return iteration_field(fr, args[1], args[2])
    elseif f === Core.getfield && length(args) >= 2 && args[1] isa Walk
        return walk_field(fr, args[1], args[2])
    elseif f === Core.:(===) && length(args) == 2 && any(a -> a isa Walk, args)
        w, other = args[1] isa Walk ? (args[1], args[2]) : (args[2], args[1])
        return other === nothing && walk_done(w)
    elseif f === Core.isa && length(args) == 2 && args[1] isa Walk
        done = walk_done(args[1])
        args[2] === Nothing && return done
        done isa Bool && return !done
        return Reactant.call_with_reactant(!, done)
    elseif f === Core.:(===) && length(args) == 2 && any(a -> a isa Iteration, args)
        return iteration_done(fr, args[1], args[2])
    elseif f === Core.typeassert &&
        length(args) == 2 &&
        Reactant.traced_meets_declared_type(Core.Typeof(args[1]), args[2])
        # A traced number stands in for its element type, and an array of traced
        # numbers for an abstract array of it.
        return args[1]
    elseif f === Core.:(===) && length(args) == 2 && any(a -> a isa TracedRNumber, args)
        all(a -> a isa Number, args) && return identical(fr, args[1], args[2])
    elseif f === Core.:(===) && length(args) == 2 && any(a -> a isa TracedEnum, args)
        # Inference saw a host enum, whose `==` inlines to `===`.
        return Reactant.call_with_reactant(==, args[1], args[2])
    elseif f === Core.getfield && length(args) >= 2 && args[2] isa TracedRNumber
        unsupported(fr, "indexing a tuple or struct with a traced integer")
    elseif host_array_access(f) && at_traced_index(f, args)
        element = host_element(f, args, false)
        element === nothing && unsupported(
            fr, "writing a host array, or reading one that holds no numbers, at a traced index"
        )
        return element
    elseif any(a -> a isa HostElement, args)
        return emit_host_element(fr, f, args)
    end
    return f(args...)
end

function at_traced_index(@nospecialize(f), args::Vector{Any})
    return any(i -> args[i] isa Union{Induction,TracedRNumber}, index_arguments(f, args))
end

# A host array read at a traced position (see `HostElement`), or `nothing`.
function host_element(@nospecialize(f), args::Vector{Any}, induction::Bool)
    reference = memory_reference(args[1])
    if reference !== nothing
        # The reference `i - 1` past `ref`, in `memoryrefnew(ref, i, boundscheck)`.
        memory, offset = reference
        constant_elements(memory) || return nothing
        position = if offset == 1
            args[2]
        else
            Reactant.call_with_reactant(+, args[2], offset - 1)
        end
        return HostElement(memory, position, induction)
    elseif reads_host_array(f)
        constant_elements(args[2]) || return nothing
        return read_constant(args[2], args[3:end])
    end
    return nothing
end

function emit_host_element(fr::Frame, @nospecialize(f), args::Vector{Any})
    element = args[1]
    if reads_memory(f) && element isa HostElement
        return read_constant(element.memory, Any[element.position])
    elseif writes_memory(f) && element isa HostElement && element.induction
        throw(NotRolled("it writes a host array at the loop index"))
    end
    return unsupported(fr, "the `$(f)` builtin on a host array element at a traced index")
end

# A builtin on a stand-in or an induction value: what Julia would answer for the
# value it stands for. Other builtins take the traced number.
function emit_symbolic_builtin(
    fr::Frame, @nospecialize(f), args::Vector{Any}, traced::Bool
)
    x = args[1]
    if f === Core.tuple
        return Core.tuple(args...)
    elseif f === Core.getfield && x isa Standin && length(args) >= 2 && !(args[2] isa Symbolic)
        return standin_field(fr, x, args[2])
    elseif f === Core.ifelse && x isa Bool && length(args) == 3
        return x ? args[2] : args[3]
    elseif f === Core.typeassert && length(args) == 2 && x isa Symbolic
        hosttype(x) <: args[2] && return x
    elseif f === Core.isa && length(args) == 2 && x isa Symbolic
        return hosttype(x) <: args[2]
    elseif f === Core.typeof && length(args) == 1
        return hosttype(x)
    elseif f === Core.nfields && length(args) == 1 && x isa Standin
        return length(x.fields)
    elseif f === Core.isdefined && x isa Standin && length(args) >= 2
        field = args[2]
        return field isa Symbol ? hasfield(x.type, field) : 1 <= field <= length(x.fields)
    elseif f === Core.:(===) && length(args) == 2
        return same(fr, args[1], args[2])
    elseif host_array_access(f) && any(a -> a isa Induction, args)
        element = if at_traced_index(f, args)
            host_element(f, Any[a isa Induction ? reify(a) : a for a in args], true)
        end
        element === nothing &&
            throw(NotRolled("it reads or writes a host array at the loop index"))
        return element
    end
    any(a -> a isa Standin, args) && unsupported(
        fr,
        "the `$(f)` builtin on a value of type " *
        "$(hosttype(args[findfirst(a -> a isa Standin, args)])) with traced fields",
    )
    return emit_builtin(fr, f, Any[a isa Induction ? reify(a) : a for a in args], traced)
end

# `===` where a side is a stand-in or an induction value.
function same(fr::Frame, @nospecialize(a), @nospecialize(b))
    if a isa Induction || b isa Induction
        hosttype(a) === hosttype(b) || return false
        difference = affine_difference(a, b)
        if difference === nothing
            a, b = reify(a), reify(b)
            return a isa Number && b isa Number ? identical(fr, a, b) : a === b
        end
        segment = a isa Induction ? a.segment : b.segment
        return holds_zero!(segment, difference...)
    elseif a isa Standin || b isa Standin
        T = hosttype(a)
        T === hosttype(b) || return false
        result = true
        for i in 1:fieldcount(T)
            r = same(fr, part(a, i), part(b, i))
            r === false && return false
            r === true && continue
            result = result === true ? r : Reactant.call_with_reactant(&, result, r)
        end
        return result
    elseif a isa Tuple && b isa Tuple && (symbolic(a) || symbolic(b))
        nfields(a) == nfields(b) || return false
        result = true
        for i in 1:nfields(a)
            r = same(fr, getfield(a, i), getfield(b, i))
            r === false && return false
            r === true && continue
            result = result === true ? r : Reactant.call_with_reactant(&, result, r)
        end
        return result
    elseif a isa TracedRNumber || b isa TracedRNumber
        return a isa Number && b isa Number ? identical(fr, a, b) : false
    end
    return a === b
end

part(x::Standin, i::Int) = x.fields[i]
part(@nospecialize(x), i::Int) = getfield(x, i)

# `iterate` on a host `CartesianIndices` over several axes, as a walk.
function walks(args::Vector{Any})
    1 <= length(args) <= 2 || return false
    cells = args[1]
    cells isa CartesianIndices && ndims(cells) >= 2 || return false
    return length(args) == 1 || args[2] isa Walk
end

walk(args::Vector{Any}) = length(args) == 1 ? Walk(args[1], 1) : advanced(args[2])

function advanced(w::Walk)
    position = w.position
    position isa Int && return Walk(w.cells, position + 1)
    if position isa Induction
        next = induction_intrinsic(Core.Intrinsics.add_int, Any[position, 1])
        next === nothing || return Walk(w.cells, something(next))
        position = reify(position)
    end
    return Walk(w.cells, Reactant.call_with_reactant(+, position, 1))
end

# Whether the walk is past the last cell.
function walk_done(w::Walk)
    position, cells = w.position, length(w.cells)
    position isa Int && return position > cells
    if position isa Induction
        past = induction_intrinsic(Core.Intrinsics.slt_int, Any[cells, position])
        past === nothing || return something(past)
        position = reify(position)
    end
    return Reactant.call_with_reactant(>, position, cells)
end

function walk_field(fr::Frame, w::Walk, @nospecialize(field))
    field == 1 && return walk_cell(w)   # the cell
    field == 2 && return w              # the state
    return unsupported(fr, "field $(field) of the iteration of a `CartesianIndices`")
end

# The cell at the walk's position; off the host, its coordinates are computed
# from the traced position.
function walk_cell(w::Walk)
    position = w.position
    position isa Int && return w.cells[position]
    rest = Reactant.call_with_reactant(-, reify(position), 1)
    coordinates = Any[]
    for axis in w.cells.indices
        along = Reactant.call_with_reactant(rem, rest, length(axis))
        rest = Reactant.call_with_reactant(div, rest, length(axis))
        step(axis) == 1 || (along = Reactant.call_with_reactant(*, along, step(axis)))
        push!(coordinates, Reactant.call_with_reactant(+, along, first(axis)))
    end
    return Standin(CartesianIndex{length(coordinates)}, Any[Tuple(coordinates)])
end

# Structurization synthesizes `===` on integer discriminators, which turn traced
# through a traced `if`: `==` within one integer type, `false` across types.
function identical(fr::Frame, a::Number, b::Number)
    element(x) = x isa TracedRNumber ? Reactant.unwrapped_eltype(x) : typeof(x)
    element(a) === element(b) || return false
    element(a) <: Integer && return Reactant.call_with_reactant(==, a, b)
    return unsupported(fr, "`===` on traced floating-point values")
end

function splat!(::Frame, flat, x::Union{Tuple,NamedTuple,AbstractArray,Core.SimpleVector})
    return append!(flat, x)
end
splat!(fr::Frame, flat, ::TracedRArray) = unsupported(fr, "splatting a traced array")
function splat!(::Frame, flat, x)
    for v in x
        push!(flat, v)
    end
    return flat
end
