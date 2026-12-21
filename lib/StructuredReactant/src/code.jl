# The structured IR and prepared operands of one inferred MethodInstance.
struct Code
    sci::StructuredIRCode
    method::Method
    sparams::Core.SimpleVector
    blocks::IdDict{Block,PreparedBlock}
    # Memoized per control-flow op: does it return, does it leave the loop.
    returns::IdDict{Any,Bool}
    exits::IdDict{Any,Bool}
end
function Code(sci, method, sparams)
    return Code(sci, method, sparams, prepare(sci), IdDict{Any,Bool}(), IdDict{Any,Bool}())
end

# Attached to the CodeInstance, so it is invalidated with the inferred source.
mutable struct PreparedCode
    code::Union{Nothing,Code}
end
PreparedCode() = PreparedCode(nothing)

# Inferred code and the structured IR built from it, one per CodeInstance.
# From Julia 1.11 on, CompilerCaching keeps both in the native cache under the
# interpreter's owner token, so they are invalidated with the method. Julia 1.10
# has no owner tokens: the interpreter keeps its own code cache, as Reactant's
# interpreter does there (GPUCompiler's `CodeCache`, which the invalidation
# callbacks of each method instance update), and the structured IR sits next to it.
@static if isdefined(CC, :cache_owner)
    CC.cache_owner(::Interpreter) = CacheOwner()
    code_view(interp::Interpreter) = CompilerCaching.CacheView{PreparedCode}(CC.cache_owner(interp), interp.world)
    cached_instance(interp::Interpreter, mi::Core.MethodInstance) = get(code_view(interp), mi, nothing)
    infer_instance!(interp::Interpreter, mi::Core.MethodInstance) = CompilerCaching.typeinf!(interp, mi)
    prepared_results(interp::Interpreter, ci::Core.CodeInstance) = CompilerCaching.results(code_view(interp), ci)
    inferred_source(ci::Core.CodeInstance) = CompilerCaching.get_source(ci)
else
    const GPUCompiler = Reactant.Enzyme.GPUCompiler
    const CODE_CACHE = GPUCompiler.CodeCache()
    const PREPARED = IdDict{Core.CodeInstance,PreparedCode}()

    # Julia 1.10 calls the invalidation callbacks of a redefined method's own
    # instances only. A method behind a Reactant leaf is cached by Reactant's
    # interpreter alone, whose callback clips Reactant's entries, the leaf's among
    # them, but not this cache's callers of the leaf. So each instance inferred
    # here records the leaves' CodeInstances its calls were typed with and the
    # instances it calls (`record_leaf!`, `record_callee!`), and a CodeInstance
    # looked up here is checked against that record, once per world: a stale one is
    # clipped to the world before, and inferred again.
    struct CheckedCache
        cache::GPUCompiler.CodeCache
    end
    const CHECKED_CACHE = CheckedCache(CODE_CACHE)
    const DEPENDENCIES = IdDict{Core.MethodInstance,Vector{Any}}()
    const CHECKED_IN = IdDict{Core.CodeInstance,UInt}()   # the last world a check held in

    CC.code_cache(interp::Interpreter) = CC.WorldView(CHECKED_CACHE, interp.world)
    function CC.get(wvc::CC.WorldView{CheckedCache}, mi::Core.MethodInstance, default)
        ci = CC.get(CC.WorldView(wvc.cache.cache, wvc.worlds), mi, nothing)
        ci === nothing && return default
        world = wvc.worlds.min_world
        holds(ci, mi, world) && return ci
        # GPUCompiler 2.30+ caps Julia 1.10 cache entries below typemax(UInt).
        # Clip stale callers too, or the next lookup can return the same entry
        # after inference refreshes the dependencies for this MethodInstance.
        ci.max_world = min(ci.max_world, world - 1)
        return default
    end
    function CC.haskey(wvc::CC.WorldView{CheckedCache}, mi::Core.MethodInstance)
        return CC.get(wvc, mi, nothing) !== nothing
    end
    function CC.getindex(wvc::CC.WorldView{CheckedCache}, mi::Core.MethodInstance)
        ci = CC.get(wvc, mi, nothing)
        ci === nothing && throw(KeyError(mi))
        return ci::Core.CodeInstance
    end
    function CC.setindex!(
        wvc::CC.WorldView{CheckedCache}, ci::Core.CodeInstance, mi::Core.MethodInstance
    )
        return CC.setindex!(wvc.cache.cache, ci, mi)
    end

    # Whether what `ci` of `mi` was inferred from still holds in `world`: each leaf's
    # CodeInstance is valid there, and so is each callee's here, checked in turn.
    function holds(
        ci::Core.CodeInstance,
        mi::Core.MethodInstance,
        world::UInt,
        seen::Base.IdSet{Core.MethodInstance}=Base.IdSet{Core.MethodInstance}(),
    )
        get(CHECKED_IN, ci, UInt(0)) == world && return true
        mi in seen && return true
        push!(seen, mi)
        for dependency in get(DEPENDENCIES, mi, ())
            if dependency isa Core.CodeInstance
                dependency.min_world <= world <= dependency.max_world || return false
            else
                callee = CC.get(CC.WorldView(CODE_CACHE, world), dependency, nothing)
                callee === nothing || holds(callee, dependency, world, seen) || return false
            end
        end
        CHECKED_IN[ci] = world
        return true
    end
    function cached_instance(interp::Interpreter, mi::Core.MethodInstance)
        return CC.get(CC.code_cache(interp), mi, nothing)
    end
    function infer_instance!(interp::Interpreter, mi::Core.MethodInstance)
        src = CC.typeinf_ext_toplevel(interp, mi)
        ci = cached_instance(interp, mi)
        # A constant result is cached without its source; keep the source with it.
        if ci !== nothing && ci.inferred === nothing && src isa Core.CodeInfo
            @atomic ci.inferred = src
        end
        return ci
    end
    prepared_results(::Interpreter, ci::Core.CodeInstance) = get!(PreparedCode, PREPARED, ci)
    function inferred_source(ci::Core.CodeInstance)
        src = ci.inferred
        src isa Core.CodeInfo && return src
        src isa Union{String,Vector{UInt8}} && return Base._uncompressed_ir(ci, src)
        return nothing
    end
end

# What a signature dispatches to in one world: a new overload can select another
# method without invalidating the old one. The prepared code outlives it on `ci`.
struct Resolution
    code::Union{Nothing,Code}   # `nothing` marks a leaf
    world::UInt
    ci::Union{Nothing,Core.CodeInstance}
end

# An `IdDict`: storing into a `Dict{Type}` compiles once per signature.
const RESOLUTIONS = IdDict{Any,Resolution}()
const RESOLUTIONS_LOCK = ReentrantLock()
# Leaves resolved to their own code, for calls that hand them a stand-in.
const LEAF_RESOLUTIONS = IdDict{Any,Resolution}()

function covers(r::Resolution, world::UInt)
    return r.world == world &&
           (r.ci === nothing || r.ci.min_world <= world <= r.ci.max_world)
end

# What `sig` dispatches to in `world`: `nothing` without a method, a leaf, or
# the method's structured IR; cached until a method definition invalidates it.
# Without `leaves`, a leaf resolves to its structured IR too.
function resolve(@nospecialize(sig::Type), world::UInt, leaves::Bool=true)
    # Not `lock(f, l)`: Julia 1.12 types a closure by the exact type of what it
    # captures, `Type{sig}` here, and would compile `lock` once per signature.
    lock(RESOLUTIONS_LOCK)
    try
        return Base.invoke_in_world(
            COMPILER_WORLD[], resolve_locked, sig, world, leaves
        )::Union{Nothing,Resolution}
    finally
        unlock(RESOLUTIONS_LOCK)
    end
end

function resolve_locked(@nospecialize(sig::Type), world::UInt, leaves::Bool=true)
    resolutions = leaves ? RESOLUTIONS : LEAF_RESOLUTIONS
    cached = get(resolutions, sig, nothing)
    cached !== nothing && covers(cached, world) && return cached

    interp = Interpreter(world)
    match, _ = CC.findsup(sig, CC.method_table(interp))
    match === nothing && return nothing

    resolution = if leaves && isleaf(match.method, sig)
        Resolution(nothing, world, nothing)
    else
        ci, code = prepared_code(interp, match, specialization(interp, match, sig), sig)
        Resolution(code, world, ci)
    end
    resolutions[sig] = resolution
    return resolution
end

# The CodeInstance of `mi` and its structured IR, built once per CodeInstance.
function prepared_code(
    interp::Interpreter,
    match::Core.MethodMatch,
    mi::Core.MethodInstance,
    @nospecialize(sig)
)
    ci = cached_instance(interp, mi)
    ci === nothing && (ci = infer_instance!(interp, mi))
    ci === nothing && throw(FrontendError("inference of $(sig) failed"))
    prepared = prepared_results(interp, ci)
    prepared.code === nothing || return ci, prepared.code

    src = inferred_source(ci)
    if src === nothing   # cached without its source: infer again
        ci = infer_instance!(interp, mi)
        src = ci === nothing ? nothing : inferred_source(ci)
        src === nothing && throw(FrontendError("inferred source of $(sig) unavailable"))
        prepared = prepared_results(interp, ci)
    end
    prepared.code = structure(CC.inflate_ir(src, mi), match.method, mi, interp.world)
    return ci, prepared.code
end

# `ir` is a copy (`inflate_ir` makes one): inference and other resolutions still
# use the cached source. Cleanup reads globals in the traced program's `world`.
function structure(ir::CC.IRCode, method::Method, mi::Core.MethodInstance, world::UInt)
    ir = strip_exception_handling!(ir, world)
    ir = drop_union_split_fallbacks!(ir)
    # Julia 1.10 also leaves `while true` as a branch on the literal `true`.
    ir = decide_literal_branches!(ir, world)
    ir = quote_loop_entries!(ir)
    sci = try
        StructuredIRCode(ir)
    catch err
        message = sprint(showerror, err)
        throw(
            FrontendError(
                "the control flow of $(method) could not be structured: " * message
            ),
        )
    end
    return Code(sci, method, mi.sparam_vals)
end

# IRStructurizer 0.7 takes a loop variable that enters the loop as `nothing`, or
# unassigned, for one without an entry value, and rejects the loop. Quoted, the
# `nothing` is a value like any other, and the unassigned entry an `Undef`. Julia
# leaves an unassigned entry out of the phi, or lists it without a value.
function quote_loop_entries!(ir::CC.IRCode)
    for (b, block) in enumerate(ir.cfg.blocks)
        any(>=(b), block.preds) || continue   # a loop header has a back edge
        for i in block.stmts
            phi = stmt_at(ir, i)
            phi isa Core.PhiNode || continue
            edges, values = copy(phi.edges), copy(phi.values)
            unassigned = QuoteNode(Undef(CC.widenconst(ir.stmts[i][:type])))
            changed = false
            for k in eachindex(edges)
                edges[k] < b || continue
                if !isassigned(values, k)
                    values[k] = unassigned
                elseif values[k] === nothing
                    values[k] = QuoteNode(nothing)
                else
                    continue
                end
                changed = true
            end
            for pred in block.preds
                (pred < b && !(pred in edges)) || continue
                push!(edges, Int32(pred))
                push!(values, unassigned)
                changed = true
            end
            changed && setstmt!(ir, i, Core.PhiNode(edges, values))
        end
    end
    return ir
end

# Traced Bool arguments are admitted as host Bools, as leaf results are; the
# concrete signature stays the cache key.
function specialization(interp::Interpreter, match::Core.MethodMatch, @nospecialize(sig))
    widened = Tuple{map(widen_traced_bool, sig.parameters)...}
    widened === sig && return CC.specialize_method(match)
    rematch, _ = CC.findsup(widened, CC.method_table(interp))
    rematch !== nothing &&
        rematch.method === match.method &&
        return CC.specialize_method(rematch)
    return CC.specialize_method(match)
end

function widen_traced_bool(@nospecialize(T))
    return T === TracedRNumber{Bool} ? Union{Bool,TracedRNumber{Bool}} : T
end

# Handlers are dropped: nothing throws in the compiled program, and an exception
# while tracing aborts the compile. The normal path keeps its `finally` copy.
function strip_exception_handling!(ir::CC.IRCode, world::UInt)
    found = false
    for i in 1:length(ir.stmts)
        stmt = stmt_at(ir, i)
        if is_enter(stmt)
            found = true
            CC.kill_edge!(ir, CC.block_for_inst(ir.cfg, i), enter_catch_dest(stmt))
            setstmt!(ir, i, nothing)
        elseif stmt isa Core.UpsilonNode ||
            (stmt isa Expr && stmt.head in (:leave, :pop_exception))
            setstmt!(ir, i, nothing)
        end
    end
    found || return ir
    return fold_trivial_phis!(decide_literal_branches!(CC.compact!(ir, true), world))
end

# A branch on a literal: Julia 1.11 lowers `finally` to one body dispatching on a
# state value, and with the handler gone the rethrow branch compares two literals;
# Julia 1.10 leaves the condition of `while true` as the literal `true`. Left
# undecided, the dead arm would become an exit carried out of an enclosing loop.
function decide_literal_branches!(ir::CC.IRCode, world::UInt)
    decided = false
    for (b, block) in enumerate(ir.cfg.blocks)
        i = last(block.stmts)
        t = stmt_at(ir, i)
        t isa Core.GotoIfNot || continue
        taken = literal_condition(ir, t.cond, world)
        taken === nothing && continue
        if taken
            setstmt!(ir, i, nothing)
            CC.kill_edge!(ir, b, t.dest)
        else
            setstmt!(ir, i, Core.GotoNode(t.dest))
            CC.kill_edge!(ir, b, b + 1)
        end
        decided = true
    end
    return decided ? CC.compact!(ir, true) : ir
end

function literal_condition(ir::CC.IRCode, @nospecialize(cond), world::UInt)
    cond isa Bool && return cond
    cond isa Core.SSAValue || return nothing
    stmt = stmt_at(ir, cond.id)
    is_call(stmt, ===, 2, world) || return nothing
    a, b = literal(stmt.args[2]), literal(stmt.args[3])
    (a === nothing || b === nothing) && return nothing
    return a[] === b[]
end

# A literal operand, boxed so that `nothing` itself can be one.
function literal(@nospecialize(x))
    x isa QuoteNode && (x = x.value)
    x isa Union{Core.SSAValue,Core.Argument,GlobalRef,Expr,Core.PhiNode} && return nothing
    return Ref{Any}(x)
end

# Julia 1.10 ends a union split that covers every case with a block that throws
# `FATAL_TYPE_BOUND_ERROR`, which no execution reaches; later versions leave it out.
# In a traced loop the branch into it would be a traced branch that always throws,
# so it goes to its other arm instead.
@static if isdefined(CC, :FATAL_TYPE_BOUND_ERROR)
    function union_split_fallback(ir::CC.IRCode, b::Int)
        1 <= b <= length(ir.cfg.blocks) || return false
        s = stmt_at(ir, first(ir.cfg.blocks[b].stmts))
        return s isa Expr && s.head === :call && length(s.args) == 2 &&
               s.args[1] == GlobalRef(Core, :throw) && s.args[2] === CC.FATAL_TYPE_BOUND_ERROR
    end
    function drop_union_split_fallbacks!(ir::CC.IRCode)
        dropped = false
        for (b, block) in enumerate(ir.cfg.blocks)
            i = last(block.stmts)
            t = stmt_at(ir, i)
            t isa Core.GotoIfNot || continue
            if union_split_fallback(ir, t.dest)
                setstmt!(ir, i, nothing)
                CC.kill_edge!(ir, b, t.dest)
                dropped = true
            elseif union_split_fallback(ir, b + 1)
                setstmt!(ir, i, Core.GotoNode(t.dest))
                CC.kill_edge!(ir, b, b + 1)
                dropped = true
            end
        end
        return dropped ? CC.compact!(ir, true) : ir
    end
else
    drop_union_split_fallbacks!(ir::CC.IRCode) = ir
end

# Julia 1.11 saves every variable a `try` reads in a slot, which leaves loop phis
# merging a value with itself once the catch edge is gone; such a phi would be a
# loop carry that rolls the loop from its first iteration.
function fold_trivial_phis!(ir::CC.IRCode)
    rename = Dict{Int,Any}()
    function target(@nospecialize(v))
        seen = 0
        while v isa Core.SSAValue && haskey(rename, v.id) && (seen += 1) <= length(rename)
            v = rename[v.id]
        end
        return v
    end
    # A phi turns trivial once the phis it merges with fold: fixed point.
    changed = true
    while changed
        changed = false
        for i in 1:length(ir.stmts)
            haskey(rename, i) && continue
            phi = stmt_at(ir, i)
            phi isa Core.PhiNode || continue
            # Julia 1.10 leaves out the edge of a predecessor on whose path the value
            # is undefined; the one value left need not be defined there.
            preds = ir.cfg.blocks[CC.block_for_inst(ir.cfg, i)].preds
            all(p -> p in phi.edges, preds) || continue
            value = Ref{Any}()
            trivial = all(eachindex(phi.values)) do k
                isassigned(phi.values, k) || return false
                v = target(phi.values[k])
                v === Core.SSAValue(i) && return true
                isassigned(value) || (value[] = v)
                return v === value[]
            end
            trivial && isassigned(value) || continue
            rename[i] = value[]
            changed = true
        end
    end
    isempty(rename) && return ir
    for i in 1:length(ir.stmts)
        setstmt!(ir, i, haskey(rename, i) ? nothing : CC.ssamap(target, stmt_at(ir, i)))
    end
    return ir
end
