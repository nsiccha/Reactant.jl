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

# The builtin through which inlined code reads or writes a host array.
@static if isdefined(Core, :memoryrefnew)
    host_array_access(@nospecialize(f)) = f === Core.memoryrefnew
elseif isdefined(Core, :memoryref)          # Julia 1.11
    host_array_access(@nospecialize(f)) = f === Core.memoryref
else                                        # Julia 1.10: arrays are builtin objects
    host_array_access(@nospecialize(f)) = f === Core.arrayref || f === Core.arrayset
end
