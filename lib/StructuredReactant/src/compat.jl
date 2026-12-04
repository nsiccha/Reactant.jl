# Julia 1.10: the parts of the compiler interface that changed in 1.11.

# `public` is Julia 1.11 syntax.
function declare_public(names::String)
    VERSION >= v"1.11.0-DEV.469" && Core.eval(@__MODULE__, Meta.parse("public " * names))
    return nothing
end

# The world age of the running task: `Base.tls_world_age()` from Julia 1.11 on.
@static if isdefined(Base, :tls_world_age)
    task_world() = Base.tls_world_age()
else
    task_world() = ccall(:jl_get_tls_world_age, UInt, ())
end

# The statement field of an `Instruction`, called `inst` before Julia 1.11.
const STMT = hasfield(CC.InstructionStream, :stmt) ? :stmt : :inst
stmt_at(ir::CC.IRCode, i::Integer) = ir.stmts[i][STMT]
ir_statements(ir::CC.IRCode) = getfield(ir.stmts, STMT)

# On Julia 1.11 `Base.setindex!` has no method for an `Instruction`.
function setstmt!(ir::CC.IRCode, i::Int, @nospecialize(stmt))
    return CC.setindex!(ir.stmts[i], stmt, STMT)
end

# A try's enter: an `EnterNode` from Julia 1.11 on, `Expr(:enter, catch_dest)` before.
@static if isdefined(Core, :EnterNode)
    is_enter(@nospecialize(s)) = s isa Core.EnterNode
    enter_catch_dest(e::Core.EnterNode) = e.catch_dest
else
    is_enter(@nospecialize(s)) = s isa Expr && s.head === :enter
    enter_catch_dest(e::Expr) = e.args[1]::Int
end
const ENTER_NODE = isdefined(Core, :EnterNode) ? Core.EnterNode : Union{}

# The builtin through which inlined code reads or writes a host array, the
# positions among its arguments of the indices, and (Julia 1.11 and later) the
# memory a reference points into with its one-based offset there.
@static if isdefined(Core, :memoryrefnew) || isdefined(Core, :memoryref)
    const MEMORY_REFERENCE = isdefined(Core, :memoryrefnew) ? Core.memoryrefnew : Core.memoryref
    host_array_access(@nospecialize(f)) = f === MEMORY_REFERENCE
    # `memoryrefnew(ref, i, boundscheck)`
    index_arguments(@nospecialize(f), args) = length(args) == 3 ? (2:2) : (1:0)
    function memory_reference(@nospecialize(x))
        x isa Core.GenericMemoryRef || return nothing
        return (x.mem, Core.memoryrefoffset(x))
    end
    reads_host_array(@nospecialize(f)) = false
    # The memory a host array keeps its elements in, and the offset of its first.
    host_store(a::Array) = (a.ref.mem, Core.memoryrefoffset(a.ref) - 1)
    stored_access_target(@nospecialize(f), args) =
        host_array_access(f) && !isempty(args) ? memory_reference(args[1]) : nothing
    reads_memory(@nospecialize(f)) = f === Core.memoryrefget
    writes_memory(@nospecialize(f)) = f === Core.memoryrefset!
else                                        # Julia 1.10: arrays are builtin objects
    host_array_access(@nospecialize(f)) = f === Core.arrayref || f === Core.arrayset
    # `arrayref(boundscheck, a, indices...)`, `arrayset(boundscheck, a, x, indices...)`
    index_arguments(@nospecialize(f), args) = (f === Core.arrayref ? 3 : 4):length(args)
    memory_reference(@nospecialize(x)) = nothing
    reads_host_array(@nospecialize(f)) = f === Core.arrayref
    host_store(a::Array) = (a, 0)
    stored_access_target(@nospecialize(f), args) =
        host_array_access(f) && length(args) >= 2 ? (args[2], 0) : nothing
    reads_memory(@nospecialize(f)) = false
    writes_memory(@nospecialize(f)) = false
end
