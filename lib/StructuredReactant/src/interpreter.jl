# Inference on traced types: a native interpreter over Reactant's overlay table,
# with `within_compile()` constant `true` and leaf calls (Reactant's own methods,
# Base applied to Reactant types) typed by Reactant's interpreter, not inlined.

struct CacheOwner end

struct Interpreter <: CC.AbstractInterpreter
    world::UInt
    inference_params::CC.InferenceParams
    optimization_params::CC.OptimizationParams
    inference_cache::Vector{CC.InferenceResult}
    method_table::CC.CachedMethodTable{CC.OverlayMethodTable}
end

function Interpreter(world::UInt=Base.get_world_counter())
    table = CC.OverlayMethodTable(world, Reactant.REACTANT_METHOD_TABLE)
    return Interpreter(
        world,
        CC.InferenceParams(),
        CC.OptimizationParams(),
        CC.InferenceResult[],
        CC.CachedMethodTable(table),
    )
end

CC.InferenceParams(interp::Interpreter) = interp.inference_params
CC.OptimizationParams(interp::Interpreter) = interp.optimization_params
CC.get_inference_cache(interp::Interpreter) = interp.inference_cache
@static if isdefined(CC, :get_inference_world)
    CC.get_inference_world(interp::Interpreter) = interp.world
else   # Julia 1.10
    CC.get_world_counter(interp::Interpreter) = interp.world
end
CC.method_table(interp::Interpreter) = interp.method_table
CC.lock_mi_inference(::Interpreter, ::Core.MethodInstance) = nothing
CC.unlock_mi_inference(::Interpreter, ::Core.MethodInstance) = nothing
CC.may_discard_trees(::Interpreter) = false

# A leaf is called through `Reactant.call_with_reactant`, never emitted from IR.
function isleaf(method::Method, @nospecialize(sig))
    if isdefined(method, :external_mt)
        method.external_mt === Reactant.REACTANT_METHOD_TABLE && return true
    end
    root = Base.moduleroot(method.module)
    root in LEAF_ROOTS && return true
    reactant_extension(root) && return true
    return isstdlib(root) && involves_reactant(sig)
end

# A package extension of Reactant (`besselix` of a traced number in its
# SpecialFunctions extension) is Reactant's own code, written for its tracer.
reactant_extension(root::Module) = Base.get_extension(Reactant, nameof(root)) === root

const LEAF_ROOTS = Module[Reactant, ReactantCore, Reactant.Enzyme, Reactant.EnzymeCore]

function isstdlib(root::Module)
    (root === Base || root === Core) && return true
    path = pathof(root)
    return path !== nothing && startswith(path, Sys.STDLIB)
end

function involves_reactant(@nospecialize(T))
    T = Base.unwrap_unionall(T)
    if T isa DataType
        Base.moduleroot(T.name.module) === Reactant && return true
        return any(involves_reactant, T.parameters)
    elseif T isa Union
        return involves_reactant(T.a) || involves_reactant(T.b)
    elseif T isa Core.TypeofVararg
        return isdefined(T, :T) && involves_reactant(T.T)
    end
    return false
end

# Leaves, foreign calls, exception handlers and host callees with loops stay out
# of line, where they run natively rather than one interpreted statement at a
# time; small host helpers still inline. Sources stay uncompressed for the policy.
CC.may_compress(::Interpreter) = false

function stays_out_of_line(@nospecialize(src), @nospecialize(info::CC.CallInfo))
    # Julia 1.13 may supply a local optimization state before publishing source.
    src isa CC.OptimizationState && (src = src.src)
    return any_call_match(leaf_match, info) ||
           any_call_match(walk_match, info) ||
           any_call_match(math_match, info) ||
           opaque_to_emitter(src) ||
           (contains_loop(src) && any_call_match(host_match, info))
end

# Iterating a `CartesianIndices` over several axes stays a call. Inlined, it is a
# carry over the axes that takes another path at the end of every column; as a
# call, the emitter walks the cells by their linear position (`Walk`).
function walk_match(match::Core.MethodMatch)
    sig = Base.unwrap_unionall(match.spec_types)
    sig isa DataType && length(sig.parameters) >= 2 || return false
    sig.parameters[1] === typeof(Base.iterate) || return false
    cells = sig.parameters[2]
    cells isa DataType && cells <: CartesianIndices || return false
    axes = cells.parameters[1]
    return axes isa Int && axes >= 2
end

# Julia 1.12 turned `inlining_policy`, which returns the source to inline or
# `nothing`, into `src_inlining_policy`, which returns whether to inline.
@static if isdefined(CC, :src_inlining_policy)
    function CC.src_inlining_policy(
        interp::Interpreter,
        @nospecialize(src),
        @nospecialize(info::CC.CallInfo),
        stmt_flag::UInt32,
    )
        stays_out_of_line(src, info) && return false
        return @invoke CC.src_inlining_policy(
            interp::CC.AbstractInterpreter, src::Any, info::CC.CallInfo, stmt_flag::UInt32
        )
    end
elseif VERSION >= v"1.11-"
    function CC.inlining_policy(
        interp::Interpreter,
        @nospecialize(src),
        @nospecialize(info::CC.CallInfo),
        stmt_flag::UInt32,
    )
        stays_out_of_line(src, info) && return nothing
        return @invoke CC.inlining_policy(
            interp::CC.AbstractInterpreter, src::Any, info::CC.CallInfo, stmt_flag::UInt32
        )
    end
else   # Julia 1.10: an 8-bit flag, and the callee with its argument types
    function CC.inlining_policy(
        interp::Interpreter,
        @nospecialize(src),
        @nospecialize(info::CC.CallInfo),
        stmt_flag::UInt8,
        mi::Core.MethodInstance,
        argtypes::Vector{Any},
    )
        stays_out_of_line(src, info) && return nothing
        return @invoke CC.inlining_policy(
            interp::CC.AbstractInterpreter,
            src::Any,
            info::CC.CallInfo,
            stmt_flag::UInt8,
            mi::Core.MethodInstance,
            argtypes::Vector{Any},
        )
    end
end

function opaque_to_emitter(@nospecialize(src))
    stmts = if src isa Core.CodeInfo
        src.code
    elseif src isa CC.IRCode
        ir_statements(src)
    else
        return false
    end
    return any(stmts) do stmt
        return (stmt isa Expr && stmt.head === :foreigncall) || is_enter(stmt)
    end
end

function contains_loop(@nospecialize(src))
    if src isa Core.CodeInfo
        for (i, stmt) in enumerate(src.code)
            stmt isa Core.GotoNode && stmt.label <= i && return true
            stmt isa Core.GotoIfNot && stmt.dest <= i && return true
        end
    elseif src isa CC.IRCode
        for (i, block) in enumerate(src.cfg.blocks)
            any(succ -> succ <= i, block.succs) && return true
        end
    end
    return false
end

function any_call_match(predicate, info::CC.MethodMatchInfo)
    return any(predicate, info.results.matches)
end
function any_call_match(predicate, info::CC.UnionSplitInfo)
    return any(Base.Fix1(any_call_match, predicate), union_split(info))
end
any_call_match(predicate, info::CC.ConstCallInfo) = any_call_match(predicate, info.call)
any_call_match(predicate, info::CC.ApplyCallInfo) = any_call_match(predicate, info.call)
function any_call_match(predicate, info::CC.UnionSplitApplyCallInfo)
    return any(Base.Fix1(any_call_match, predicate), info.infos)
end
any_call_match(predicate, info::CC.InvokeCallInfo) = predicate(info.match)
any_call_match(predicate, @nospecialize(info::CC.CallInfo)) = false

leaf_match(match::Core.MethodMatch) = isleaf(match.method, match.spec_types)
# Base's floating-point functions (`exp`, `log`, ...) stay calls: inlined on a value
# inference typed as a host float, their bit-level software implementation would
# be emitted where the value is traced at emission (a loop carry, a declared type).
# As calls they dispatch on the value at emission, to Reactant's for a traced one.
math_match(match::Core.MethodMatch) = match.method.module === Base.Math
host_match(match::Core.MethodMatch) = !involves_reactant(match.spec_types)

# Julia 1.12 renamed the field holding a union split's matches.
@static if hasfield(CC.UnionSplitInfo, :split)
    union_split(info::CC.UnionSplitInfo) = info.split
else
    union_split(info::CC.UnionSplitInfo) = info.matches
end

# Type a leaf with Reactant's interpreter and stop there.
function CC.abstract_call_method(
    interp::Interpreter,
    method::Method,
    @nospecialize(sig),
    sparams::Core.SimpleVector,
    hardlimit::Bool,
    si::CC.StmtInfo,
    sv::CC.AbsIntState,
)
    if isleaf(method, sig)
        rt = leaf_return_type(method, sig, sparams, interp.world)
        # A structured callback returns where Reactant's sees it always throw.
        rt === Union{} && (rt = Any)
        # Admitting a host Bool keeps branches on traced Bools alive.
        if TracedRNumber{Bool} in Base.uniontypes(rt)
            rt = Union{rt,Bool}
        end
        mi = CC.specialize_method(method, sig, sparams)
        record_leaf!(sv, mi, interp.world)
        return deferred(leaf_call_result(rt, mi))
    end
    result = @invoke CC.abstract_call_method(
        interp::CC.AbstractInterpreter,
        method::Method,
        sig::Any,
        sparams::Core.SimpleVector,
        hardlimit::Bool,
        si::CC.StmtInfo,
        sv::CC.AbsIntState,
    )
    record_callee!(sv, result)
    return result
end

# What an inferred instance depends on, where Julia does not track it (see
# `CheckedCache`, Julia 1.10). From Julia 1.11 on, the edges of the CodeInstance do.
@static if isdefined(CC, :cache_owner)
    record_leaf!(@nospecialize(sv), mi::Core.MethodInstance, world::UInt) = nothing
    record_callee!(@nospecialize(sv), @nospecialize(result)) = nothing
    forget_dependencies!(mi::Core.MethodInstance, @nospecialize(cache_mode)) = nothing
else
    function record_leaf!(@nospecialize(sv), mi::Core.MethodInstance, world::UInt)
        leaf = CC.get(CC.code_cache(Reactant.ReactantInterpreter(; world)), mi, nothing)
        leaf === nothing && return nothing
        push!(get!(Vector{Any}, DEPENDENCIES, CC.frame_instance(sv)), leaf)
        return nothing
    end
    function record_callee!(@nospecialize(sv), @nospecialize(result))
        result isa CC.MethodCallResult && result.edge isa Core.MethodInstance || return nothing
        push!(get!(Vector{Any}, DEPENDENCIES, CC.frame_instance(sv)), result.edge)
        return nothing
    end
    # A fresh record for each inference of `mi` that is cached.
    function forget_dependencies!(mi::Core.MethodInstance, cache_mode::Symbol)
        cache_mode === :global && (DEPENDENCIES[mi] = Any[])
        return nothing
    end
end

# Julia 1.12 hands inference results around as `Future`s, and reordered the
# fields of `MethodCallResult`. Julia 1.11 added the exception type to it and to
# `CallMeta`. Before 1.12 the caller depends only on the callee named in the
# result, so a leaf names its own MethodInstance: redefining the leaf, or a method
# behind it, then invalidates the caller. Julia 1.12 takes the dependency from the
# call's method match.
@static if isdefined(CC, :Future)
    deferred(x::T) where {T} = CC.Future{T}(x)
    function leaf_call_result(@nospecialize(rt), ::Core.MethodInstance)
        return CC.MethodCallResult(rt, Any, CC.Effects(), nothing, false, false)
    end
elseif VERSION >= v"1.11-"
    deferred(x) = x
    function leaf_call_result(@nospecialize(rt), edge::Core.MethodInstance)
        return CC.MethodCallResult(rt, Any, false, false, edge, CC.Effects())
    end
else
    deferred(x) = x
    function leaf_call_result(@nospecialize(rt), edge::Core.MethodInstance)
        return CC.MethodCallResult(rt, false, false, edge, CC.Effects())
    end
end

@static if hasfield(CC.CallMeta, :exct)
    call_meta(@nospecialize(rt), effects, info) = CC.CallMeta(rt, Union{}, effects, info)
else   # Julia 1.10
    call_meta(@nospecialize(rt), effects, info) = CC.CallMeta(rt, effects, info)
end

# A branch on a value inferred to be a `TracedRNumber{Bool}` alone is inferred to
# always throw (a non-Bool condition), and its arms are dropped. As a leaf's result
# admits a host Bool, so does a frame's argument: union splitting infers a callee
# once per member of a maybe-traced Bool, and resolving a call at emission infers
# it for the traced Bool it is given.
function admit_host_bools!(argtypes::Vector{Any})
    for i in eachindex(argtypes)
        argtypes[i] === TracedRNumber{Bool} && (argtypes[i] = Union{Bool,TracedRNumber{Bool}})
    end
    return argtypes
end
const CACHE_MODE = VERSION >= v"1.11-" ? UInt8 : Symbol
function CC.InferenceState(
    result::CC.InferenceResult, src::Core.CodeInfo, cache_mode::CACHE_MODE, interp::Interpreter
)
    admit_host_bools!(result.argtypes)
    forget_dependencies!(result.linfo, cache_mode)
    return @invoke CC.InferenceState(
        result::CC.InferenceResult,
        src::Core.CodeInfo,
        cache_mode::CACHE_MODE,
        interp::CC.AbstractInterpreter,
    )
end

function maybe_traced_bool(@nospecialize(t))
    types = Base.uniontypes(CC.widenconst(t))
    return TracedRNumber{Bool} in types && Bool in types
end

# The matched method, which may be an overlay: `_return_type` on the signature
# dispatches natively, and would type `Random.default_rng()` as a `TaskLocalRNG`
# that inference then folds into a constant.
function leaf_return_type(
    method::Method, @nospecialize(sig), sparams::Core.SimpleVector, world::UInt
)
    rt = CC.typeinf_type(Reactant.ReactantInterpreter(; world), method, sig, sparams)
    return rt === nothing ? Any : rt
end

function CC.abstract_call_known(
    interp::Interpreter,
    @nospecialize(f),
    arginfo::CC.ArgInfo,
    si::CC.StmtInfo,
    sv::CC.InferenceState,
    max_methods::Int=CC.get_max_methods(interp, f, sv),
)
    if f === ReactantCore.within_compile && length(arginfo.argtypes) == 1
        return deferred(
            call_meta(Core.Const(true), CC.EFFECTS_TOTAL, CC.MethodResultPure())
        )
    end
    # A declared type accepts the traced value that stands in for it. Julia would
    # infer that the assertion always throws, and drop the code after it.
    if f === Core.typeassert && length(arginfo.argtypes) == 3
        value, declared = arginfo.argtypes[2], arginfo.argtypes[3]
        if declared isa Core.Const &&
            Reactant.traced_meets_declared_type(CC.widenconst(value), declared.val)
            return deferred(
                call_meta(value, CC.EFFECTS_TOTAL, CC.NoCallInfo())
            )
        end
    end
    # `c isa Bool` on a value that may be a traced Bool narrows neither side: on
    # the other, `c` would be a `TracedRNumber{Bool}` (see `admit_host_bools!`).
    # RK's lazy branches test their condition so before branching on it.
    if f === Core.isa && length(arginfo.argtypes) == 3 && maybe_traced_bool(arginfo.argtypes[2])
        tested = arginfo.argtypes[3]
        if tested isa Core.Const && tested.val === Bool
            return deferred(call_meta(Bool, CC.EFFECTS_TOTAL, CC.NoCallInfo()))
        end
    end
    return @invoke CC.abstract_call_known(
        interp::CC.AbstractInterpreter,
        f::Any,
        arginfo::CC.ArgInfo,
        si::CC.StmtInfo,
        sv::CC.InferenceState,
        max_methods::Int,
    )
end
