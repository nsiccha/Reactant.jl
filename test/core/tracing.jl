using Reactant, Test
using Reactant:
    traced_type,
    TracedRArray,
    TracedRNumber,
    ConcreteToTraced,
    ArrayToConcrete,
    NoFieldMatchError,
    TracedTypeError,
    ReactantPrimitive

struct Wrapper{A,B}
    a::A
    b::B
end

struct Descent{T}
    eta::T
end

struct RMSProp{Teta,Trho,Teps,C<:Bool}
    eta::Teta
    rho::Trho
    epsilon::Teps
    centred::C
end

struct MockScalarOrAbstractArrayUnion{
    T<:Number,V<:AbstractVecOrMat{T},S<:Union{T,AbstractVector{T}}
}
    x::V
    b::S
end

@testset "Traced Type" begin
    @test !(Vector{Union{}} <: Reactant.AnyTracedRArray)
end

mul(a, b) = a .* b

struct MyFix{N,FT,XT} <: Base.Function
    f::FT
    x::XT
end

@testset "trace_type (mode = ConcreteToTraced)" begin
    @testset "$origty" for (origty, targetty, targettynum) in [
        (Any, Any, Any),
        (Real, Real, Real),
        (Module, Module, Module),
        (DataType, DataType, DataType),
        # (Union{}, Union{}), # fails
        (Nothing, Nothing, Nothing),
        (Symbol, Symbol, Symbol),
        (Char, Char, Char),
        (AbstractString, AbstractString, AbstractString),
        (String, String, String),
        (VersionNumber, VersionNumber, VersionNumber),

        # Numeric types
        (AbstractFloat, AbstractFloat, AbstractFloat),
        (Float16, Float16, TracedRNumber{Float16}),
        (Float32, Float32, TracedRNumber{Float32}),
        (Float64, Float64, TracedRNumber{Float64}),
        (Integer, Integer, Integer),
        (Int8, Int8, TracedRNumber{Int8}),
        (Int16, Int16, TracedRNumber{Int16}),
        (Int32, Int32, TracedRNumber{Int32}),
        (Int64, Int64, TracedRNumber{Int64}),
        (UInt8, UInt8, TracedRNumber{UInt8}),
        (UInt16, UInt16, TracedRNumber{UInt16}),
        (UInt32, UInt32, TracedRNumber{UInt32}),
        (UInt64, UInt64, TracedRNumber{UInt64}),
        (Complex{Float32}, Complex{Float32}, TracedRNumber{Complex{Float32}}),
        (Complex{Float64}, Complex{Float64}, TracedRNumber{Complex{Float64}}),
        (Complex{Int8}, Complex{Int8}, TracedRNumber{Complex{Int8}}),
        (Complex{Int16}, Complex{Int16}, TracedRNumber{Complex{Int16}}),
        (Complex{Int32}, Complex{Int32}, TracedRNumber{Complex{Int32}}),
        (Complex{Int64}, Complex{Int64}, TracedRNumber{Complex{Int64}}),
        (Complex{UInt8}, Complex{UInt8}, TracedRNumber{Complex{UInt8}}),
        (Complex{UInt16}, Complex{UInt16}, TracedRNumber{Complex{UInt16}}),
        (Complex{UInt32}, Complex{UInt32}, TracedRNumber{Complex{UInt32}}),
        (Complex{UInt64}, Complex{UInt64}, TracedRNumber{Complex{UInt64}}),

        # RArray types
        (ConcreteRArray{Float64,0}, TracedRArray{Float64,0}, TracedRArray{Float64,0}),
        (ConcreteRArray{Float64,1}, TracedRArray{Float64,1}, TracedRArray{Float64,1}),
        (ConcreteRArray{Float64,2}, TracedRArray{Float64,2}, TracedRArray{Float64,2}),
        (ConcreteRArray{Float64,3}, TracedRArray{Float64,3}, TracedRArray{Float64,3}),

        # Array types
        (Array{Float64,1}, Array{Float64,1}, Array{TracedRNumber{Float64},1}),
        (
            Array{ConcreteRArray{Float64,2},1},
            Array{TracedRArray{Float64,2},1},
            Array{TracedRArray{Float64,2},1},
        ),

        # AbstractArray types
        (
            AbstractArray{Float64,1},
            AbstractArray{Float64,1},
            AbstractArray{TracedRNumber{Float64},1},
        ),
        (AbstractArray, AbstractArray, AbstractArray),
        (
            AbstractArray{Float64},
            AbstractArray{Float64},
            AbstractArray{TracedRNumber{Float64}},
        ),
        (AbstractVector, AbstractVector, AbstractVector),
        (AbstractMatrix, AbstractMatrix, AbstractMatrix),
        (AbstractVector{<:Integer}, AbstractVector{<:Integer}, AbstractVector{<:Integer}),
        (
            AbstractVector{<:Int},
            AbstractVector{<:Int},
            AbstractVector{<:TracedRNumber{Int}},
        ),

        # BitArray types
        (BitArray, BitArray, BitArray),
        (BitArray{1}, BitArray{1}, BitArray{1}),

        # Union types
        (Union{Nothing,Int}, Union{Nothing,Int}, Union{Nothing,TracedRNumber{Int}}),
        (
            Union{Nothing,ConcreteRArray{Float64,1}},
            Union{Nothing,TracedRArray{Float64,1}},
            Union{Nothing,TracedRArray{Float64,1}},
        ),

        # UnionAll types
        (Array, Array, Array),
        (Array{Float64}, Array{Float64}, Array{TracedRNumber{Float64}}),
        (Matrix, Matrix, Matrix),
        (Array{<:AbstractFloat}, Array{<:AbstractFloat}, Array{<:AbstractFloat}),
        (Array{>:Float32}, Array{>:Float32}, Array{>:Float32}),
        (ConcreteRNumber, TracedRNumber, TracedRNumber),
        (ConcreteRArray, TracedRArray, TracedRArray),
        (ConcreteRArray{Float64}, TracedRArray{Float64}, TracedRArray{Float64}),
        (
            ConcreteRArray{T,2} where {T},
            TracedRArray{T,2} where {T},
            TracedRArray{T,2} where {T},
        ),
        (
            ConcreteRArray{<:AbstractFloat},
            TracedRArray{<:AbstractFloat},
            TracedRArray{<:AbstractFloat},
        ),
        (ConcreteRArray{>:Float32}, TracedRArray{>:Float32}, TracedRArray{>:Float32}),
        (Union{Nothing,Array}, Union{Nothing,Array}, Union{Nothing,Array}),
        (
            Union{Nothing,Array{Float64}},
            Union{Nothing,Array{Float64}},
            Union{Nothing,Array{TracedRNumber{Float64}}},
        ),
        (
            Union{Nothing,ConcreteRArray},
            Union{Nothing,TracedRArray},
            Union{Nothing,TracedRArray},
        ),
        (
            Union{Nothing,ConcreteRArray{Float64}},
            Union{Nothing,TracedRArray{Float64}},
            Union{Nothing,TracedRArray{Float64}},
        ),
        (
            Union{Nothing,ConcreteRArray{T,2} where {T}},
            Union{Nothing,TracedRArray{T,2} where {T}},
            Union{Nothing,TracedRArray{T,2} where {T}},
        ),
        (
            Union{Nothing,ConcreteRArray{T,2}} where {T},
            Union{Nothing,TracedRArray{T,2}} where {T},
            Union{Nothing,TracedRArray{T,2}} where {T},
        ),

        # Ptr types
        (Ptr{Float64}, Ptr{Float64}, Ptr{TracedRNumber{Float64}}),
        (
            Ptr{ConcreteRArray{Float64,1}},
            Ptr{TracedRArray{Float64,1}},
            Ptr{TracedRArray{Float64,1}},
        ),
        (
            Core.LLVMPtr{Float64},
            Core.LLVMPtr{Float64},
            Core.LLVMPtr{TracedRNumber{Float64}},
        ),
        (
            Core.LLVMPtr{ConcreteRArray{Float64,1}},
            Core.LLVMPtr{TracedRArray{Float64,1}},
            Core.LLVMPtr{TracedRArray{Float64,1}},
        ),
        (
            Base.RefValue{Float64},
            Base.RefValue{Float64},
            Base.RefValue{TracedRNumber{Float64}},
        ),
        (
            Base.RefValue{ConcreteRArray{Float64,1}},
            Base.RefValue{TracedRArray{Float64,1}},
            Base.RefValue{TracedRArray{Float64,1}},
        ),
        (Ref{Float64}, Ref{Float64}, Ref{TracedRNumber{Float64}}),
        (
            Ref{ConcreteRArray{Float64,1}},
            Ref{TracedRArray{Float64,1}},
            Ref{TracedRArray{Float64,1}},
        ),

        # Function types
        (
            MyFix{2,typeof(mul),ConcreteRArray{Float64,1}},
            MyFix{2,typeof(mul),TracedRArray{Float64,1}},
            MyFix{2,typeof(mul),TracedRArray{Float64,1}},
        ),

        # Val types
        (Val{0}, Val{0}, Val{0}),
        (Val{0.5}, Val{0.5}, Val{0.5}),
        (Val{:x}, Val{:x}, Val{:x}),
        (
            Dict{Int,ConcreteRArray{Float64,0}},
            Dict{Int,TracedRArray{Float64,0}},
            Dict{Int,TracedRArray{Float64,0}},
        ),

        # others
        (Dict{Int}, Dict{Int}, Dict{Int}),
        (Dict, Dict, Dict),
        (
            (Dict{A,ConcreteRArray{Float64,0}} where {A}),
            (Dict{A,TracedRArray{Float64,0}} where {A}),
            (Dict{A,TracedRArray{Float64,0}} where {A}),
        ),
        (
            (
                Dict{
                    Symbol,NTuple{nsteps,SpectralVariable3D}
                } where {nsteps} where {SpectralVariable3D}
            ),
            (
                Dict{
                    Symbol,NTuple{nsteps,SpectralVariable3D}
                } where {nsteps} where {SpectralVariable3D}
            ),
            (
                Dict{
                    Symbol,NTuple{nsteps,SpectralVariable3D}
                } where {nsteps} where {SpectralVariable3D}
            ),
        ),
        (
            Base.Pairs{Symbol,Union{}},
            Base.Pairs{Symbol,Union{}},
            Base.Pairs{Symbol,Union{}},
        ),
        (
            NTuple{nsteps,SpectralVariable3D} where {nsteps,SpectralVariable3D},
            NTuple{nsteps,SpectralVariable3D} where {nsteps,SpectralVariable3D},
            NTuple{nsteps,SpectralVariable3D} where {nsteps,SpectralVariable3D},
        ),
        (
            Base.RefValue{A} where {A},
            Base.RefValue{A} where {A},
            Base.RefValue{A} where {A},
        ),
        (IOStream, IOStream, IOStream),
        (Wrapper{Symbol,Symbol}, Wrapper{Symbol,Symbol}, Wrapper{Symbol,Symbol}),
        (
            Wrapper{Float64,Vector{Float64}},
            Wrapper{Float64,Vector{Float64}},
            Wrapper{TracedRNumber{Float64},Vector{Float64}},
        ),
        (
            Wrapper{Float64,ConcreteRArray{Float64,1}},
            Wrapper{Float64,TracedRArray{Float64,1}},
            Wrapper{TracedRNumber{Float64},TracedRArray{Float64,1}},
        ),
        (Wrapper{Symbol}, Wrapper{Symbol}, Wrapper{Symbol}),
        (Wrapper{Float64}, Wrapper{Float64}, Wrapper{TracedRNumber{Float64}}),
        (
            Wrapper{ConcreteRArray{Float64,1}},
            Wrapper{TracedRArray{Float64,1}},
            Wrapper{TracedRArray{Float64,1}},
        ),
        (Wrapper, Wrapper, Wrapper),
    ]
        tracedty = traced_type(
            origty,
            Val(ConcreteToTraced),
            Union{},
            Sharding.NoSharding(),
            Reactant.XLA.runtime(),
        )
        @test tracedty == targetty

        tracedty2 = traced_type(
            origty,
            Val(ConcreteToTraced),
            ReactantPrimitive,
            Sharding.NoSharding(),
            Reactant.XLA.runtime(),
        )
        @test tracedty2 == targetty
    end
end

@testset "traced_type exceptions" begin
    @testset "$type" for type in [
        TracedRArray{Float64,0},
        TracedRArray{Float64,1},
        TracedRArray{Float64,2},
        TracedRArray{Float64,3},
    ]
        @test_throws Union{ErrorException,String} traced_type(
            type,
            Val(ConcreteToTraced),
            Union{},
            Sharding.NoSharding(),
            Reactant.XLA.runtime(),
        )
    end

    struct Node
        x::Vector{Float64}
        y::Union{Nothing,Node}
    end
    @test_throws NoFieldMatchError traced_type(
        Node, Val(ArrayToConcrete), Union{}, Sharding.NoSharding(), Reactant.XLA.runtime()
    )
end

@testset "apply_type_with_promotion" begin
    struct Bar{T}
        b::T
    end
    struct Foo{T,B<:Bar{T},AT<:AbstractArray{T}}
        a::AT
        b::B
    end
    @test Reactant.apply_type_with_promotion(
        Foo, [Float64, Bar{Float64}, Reactant.TracedRArray{Float64,1}]
    ) == (
        Foo{
            TracedRNumber{Float64},
            Bar{TracedRNumber{Float64}},
            Reactant.TracedRArray{Float64,1},
        },
        [true, true, false],
    )

    @test Reactant.apply_type_with_promotion(
        Foo,
        [
            ConcreteRNumber{Float64},
            Bar{ConcreteRNumber{Float64}},
            ConcreteRArray{Float64,1},
        ],
    ) == (Foo{Float64,Bar{Float64},ConcreteRArray{Float64,1}}, [true, true, false])

    # Regression: concrete subtype has more params than the abstract bound.
    # Container{NF, G<:AbstractGridLike{NF}, F<:AbstractFoo{NF}} where F's concrete
    # type Bar{NF,A} has 2 params but AbstractFoo{NF} (the bound) has only 1.
    # apply_type_with_promotion must use param.name.wrapper (Bar), not rewrapped
    # (AbstractFoo), when recursing to fix up Bar's NF — otherwise it crashes with
    # a BoundsError accessing index 2 on a 1-element SimpleVector.
    abstract type AbstractMockFoo{NF} end
    abstract type AbstractMockGrid{NF} end

    struct MockBar{NF,A} <: AbstractMockFoo{NF}
        a::A
    end
    struct MockGrid{NF,A<:AbstractVector{NF}} <: AbstractMockGrid{NF}
        z::A
    end
    struct MockContainer{NF,G<:AbstractMockGrid{NF},F<:AbstractMockFoo{NF}}
        grid::G
        foo::F
    end

    NF_traced = TracedRNumber{Float64}
    @test Reactant.apply_type_with_promotion(
        MockContainer,
        [Float64, MockGrid{NF_traced,TracedRArray{Float64,1}}, MockBar{Float64,Float64}],
    ) == (
        MockContainer{
            NF_traced,MockGrid{NF_traced,TracedRArray{Float64,1}},MockBar{NF_traced,Float64}
        },
        [true, false, true],
    )

    CN = typeof(ConcreteRNumber(1.0f0))
    CA = typeof(ConcreteRArray(Float32[1, 2, 3]))
    @test Reactant.apply_type_with_promotion(
        MockScalarOrAbstractArrayUnion, [CN, CA, CN]
    ) == (MockScalarOrAbstractArrayUnion{Float32,CA,Float32}, [true, false, true])

    @test Reactant.apply_type_with_promotion(
        MockScalarOrAbstractArrayUnion, [CN, CA, CA]
    ) == (MockScalarOrAbstractArrayUnion{Float32,CA,CA}, [true, false, false])

    @test Reactant.apply_type_with_promotion(
        MockScalarOrAbstractArrayUnion,
        [TracedRNumber{Float32}, TracedRArray{Float32,1}, TracedRNumber{Float32}],
    ) == (
        MockScalarOrAbstractArrayUnion{
            TracedRNumber{Float32},TracedRArray{Float32,1},TracedRNumber{Float32}
        },
        [false, false, false],
    )
end

@testset "specialized dispatches" begin
    @test @inferred Union{Float64,ConcreteRArray{Float64}} Reactant.to_rarray(
        1.0; track_numbers=Number
    ) isa ConcreteRNumber
    @test @inferred Reactant.to_rarray(1.0) isa Float64
    @test @inferred Reactant.to_rarray(
        Reactant.TestUtils.construct_test_array(Float64, 3)
    ) isa ConcreteRArray

    x_ra = Reactant.to_rarray(Reactant.TestUtils.construct_test_array(Float64, 3))
    @test @inferred Reactant.to_rarray(x_ra) isa ConcreteRArray

    x_ra = Reactant.to_rarray(1.0; track_numbers=Number)
    @test @inferred Reactant.to_rarray(x_ra) isa ConcreteRNumber
end

@testset "BitArray" begin
    mask = BitVector([true, true, false])
    mask_ra = Reactant.to_rarray(mask)
    @test mask_ra isa ConcreteRArray{Bool,1}
    @test Array(mask_ra) == Bool[true, true, false]

    mask2d = BitArray([true false; false true])
    mask2d_ra = Reactant.to_rarray(mask2d)
    @test mask2d_ra isa ConcreteRArray{Bool,2}
    @test Array(mask2d_ra) == Bool[true false; false true]

    struct BitVecStorage{B}
        v::B
    end

    mask_struct = BitVecStorage(mask)
    mask_struct_ra = Reactant.to_rarray(mask_struct)
    @test mask_struct_ra isa BitVecStorage{<:ConcreteRArray{Bool,1}}
    @test mask_struct_ra.v isa ConcreteRArray{Bool,1}
    @test Array(mask_struct_ra.v) == Bool[true, true, false]
end

@testset "no trace Val" begin
    st = (; a=1, training=Val(true))
    st_traced = Reactant.to_rarray(st; track_numbers=Number)
    @test st_traced.training isa Val{true}
end

@testset "to_rarray(::AbstractRule)" begin
    opt = Descent(0.1)
    opt_traced = Reactant.to_rarray(opt; track_numbers=AbstractFloat)
    @test opt_traced.eta isa ConcreteRNumber{Float64}

    opt = RMSProp(0.1, 0.9, 1e-8, true)
    opt_traced = Reactant.to_rarray(opt; track_numbers=AbstractFloat)
    @test opt_traced.eta isa ConcreteRNumber{Float64}
    @test opt_traced.rho isa ConcreteRNumber{Float64}
    @test opt_traced.epsilon isa ConcreteRNumber{Float64}
    @test opt_traced.centred isa Bool
end

@testset "to_rarray with Union-bound type parameter" begin
    x = Float32[1, 2, 3]
    f(s) = s.x .* s.b

    @testset let b = 2.0f0
        mock = MockScalarOrAbstractArrayUnion(x, b)
        mock_re = Reactant.to_rarray(mock)
        @test mock_re isa
            MockScalarOrAbstractArrayUnion{Float32,<:ConcreteRArray{Float32,1},Float32}
        @test Array(mock_re.x) == x
        @test mock_re.b === b
        @test @jit(f(mock_re)) ≈ 2 .* x
    end

    @testset let b2 = Float32[4, 5, 6]
        mock = MockScalarOrAbstractArrayUnion(x, b2)
        mock_re = Reactant.to_rarray(mock)
        @test mock_re isa MockScalarOrAbstractArrayUnion{
            Float32,<:ConcreteRArray{Float32,1},<:ConcreteRArray{Float32,1}
        }
        @test Array(mock_re.b) == b2
        @test Array(@jit(f(mock_re))) ≈ x .* b2
    end
end

# When `a` and `b` alias on loop entry and `b` is reassigned inside the loop,
# the aliasing pattern changes (a and b no longer refer to the same object after
# the body runs). `@trace` detects this dynamically and throws an error, since
# Reactant's pre-loop unaliasing would silently give wrong results.
function aliased_trace_for_array_mutate_then_reassign(ms::AbstractArray{T}) where {T}
    a = ms
    b = ms   # alias on entry

    Reactant.@trace for _ in 1:8
        a .+= one(eltype(a))   # in-place mutation of shared array
        b = b .* 2             # reassign b AFTER the mutation
    end

    return a, b
end

@testset "aliased mutate-then-reassign in @trace for throws" begin
    ms = Float64[0.01, 0.1, 0.5, 0.9]
    ms_r = Reactant.to_rarray(ms)

    @test_throws ErrorException @jit aliased_trace_for_array_mutate_then_reassign(ms_r)
end

@testset "@skip_rewrite_func" begin
    a = ConcreteRArray([1.0 2.0; 3.0 4.0])

    # TODO(#2253) we should test it with a type-unstable method
    add_skip_rewrite(x) = x + x
    Reactant.@skip_rewrite_func add_skip_rewrite

    # wrapper because `@skip_rewrite_*` doesn't work with top-functions
    f(x) = add_skip_rewrite(x)

    # warmup
    @code_hlo optimize = false f(a)

    t = @timed @code_hlo optimize = false f(a)

    # `@timed` only measures compile time from v1.11.0 onward
    @static if VERSION >= v"1.11.0"
        @test iszero(t.compile_time)
    end
end

struct KindOptions{A}
    a::A
end

# `fieldnames(::UnionAll)` unwraps its argument and calls itself on the body, a
# `DataType` with a free typevar, which Julia's method cache does not tell apart
# from the UnionAll (#3518).
reflect_fieldnames(x) = x .+ length(fieldnames(KindOptions))
reflect_fieldname(x) = x .+ length(string(fieldname(KindOptions, 1)))
reflect_nameof(x) = x .+ length(string(nameof(KindOptions)))
reflect_parentmodule(x) = x .+ length(string(parentmodule(KindOptions)))
reflect_hasfield(x) = x .+ hasfield(KindOptions, :a)

@testset "reflection on a UnionAll (#3518)" begin
    x = Reactant.to_rarray([1.0])
    @test @jit(reflect_fieldnames(x)) ≈ [2.0]
    @test @jit(reflect_fieldname(x)) ≈ [2.0]
    @test @jit(reflect_nameof(x)) ≈ [1.0 + length("KindOptions")]
    @test @jit(reflect_parentmodule(x)) ≈ [1.0 + length(string(@__MODULE__))]
    @test @jit(reflect_hasfield(x)) ≈ [2.0]
end

struct CallableWithUnboundedTuples{F}
    f::F
    names::Vector{Tuple{Vararg{Symbol}}}
end
(c::CallableWithUnboundedTuples)(x) = c.f(x)

@testset "unbounded Vararg in a held value's type" begin
    # `Tuple{Vararg{Symbol}}` has a Vararg parameter without a length, and a
    # bare `Vararg` has no element type either.
    @test traced_type(
        Vector{Tuple{Vararg{Symbol}}},
        Val(ConcreteToTraced),
        Union{},
        Reactant.Sharding.NoSharding(),
        Val(:PJRT),
    ) == Vector{Tuple{Vararg{Symbol}}}
    @test traced_type(
        Tuple{Int,Vararg{Float64}},
        Val(ConcreteToTraced),
        Union{},
        Reactant.Sharding.NoSharding(),
        Val(:PJRT),
    ) == Tuple{Int,Vararg{Float64}}
    @test traced_type(
        Tuple{Vararg{Float64,2}},
        Val(ConcreteToTraced),
        Union{},
        Reactant.Sharding.NoSharding(),
        Val(:PJRT),
    ) == Tuple{Float64,Float64}
    held = CallableWithUnboundedTuples(x -> sum(abs2, x), Tuple{Vararg{Symbol}}[(:a, :b), (:c,)])
    x = Reactant.to_rarray([1.0, 2.0, 3.0])
    @test @jit(held(x)) ≈ 14.0
end

convert_same(x) = convert(Float64, x) * 2
convert_wider(n) = convert(Float64, n) / 2
convert_narrower(x) = convert(Float32, x)
convert_checked(x) = convert(Int, x)
convert_array(x) = sum(convert(AbstractVector{Float64}, x))
convert_abstract(x) = convert(AbstractFloat, x) / 2
convert_integer(x) = convert(Integer, x)
# An immutable `Ref` holding a function, as a zero-dimensional broadcast operand.
struct WrappedFunction{F} <: Ref{F}
    f::F
end
Base.getindex(x::WrappedFunction) = x.f
apply_wrapped(x) = ((g, v) -> g(v)).(WrappedFunction(sin), x)

# The range of a traced number's type, read from the number, as `eps(x)` is.
wide_float(x) = floatmax(x) > floatmax(Float32) ? 2x : 3x

construct_same(x) = sum(Float64.((x, x)))
construct_wider(n) = Float64(n) / 2
construct_checked(x) = Int(x)

@testset "A declared host type and the traced value that stands in for it" begin
    meets = Reactant.traced_meets_declared_type
    @test meets(TracedRNumber{Float64}, Float64)
    @test meets(TracedRNumber{Float64}, AbstractFloat)
    @test !meets(TracedRNumber{Float64}, Float32)
    @test !meets(TracedRNumber{Float64}, Int)
    @test meets(TracedRArray{Float64,1}, AbstractVector{Float64})
    @test meets(TracedRArray{Float64,2}, AbstractMatrix{Float64})
    @test meets(TracedRArray{Float64,1}, AbstractVector{<:Real})
    @test meets(
        SubArray{
            TracedRNumber{Float64},1,TracedRArray{Float64,1},Tuple{UnitRange{Int64}},true
        },
        AbstractVector{Float64},
    )
    @test !meets(TracedRArray{Float64,1}, Vector{Float64})
    @test !meets(TracedRArray{Float64,1}, AbstractMatrix{Float64})
    @test !meets(TracedRArray{Float64,1}, AbstractVector{Float32})
    # A host value is Julia's own business.
    @test !meets(Float64, Float64)
    @test !meets(Vector{Float64}, AbstractVector{Float64})

    number(v) = Reactant.to_rarray(v; track_numbers=Number)
    @test @jit(convert_same(number(1.5))) ≈ 3.0
    wider = @jit(convert_wider(number(3)))
    @test wider isa Reactant.AbstractConcreteNumber{Float64}
    @test wider ≈ 1.5
    narrower = @jit(convert_narrower(number(0.1)))
    @test narrower isa Reactant.AbstractConcreteNumber{Float32}
    @test narrower ≈ Float32(0.1)
    # Julia checks this conversion against the value, which tracing cannot do.
    @test_throws ArgumentError @jit(convert_checked(number(1.5)))
    @test @jit(convert_array(Reactant.to_rarray([1.0, 2.0, 3.5]))) ≈ 6.5
    # An abstract declared type keeps a traced number that belongs to it.
    @test @jit(convert_abstract(number(1.5))) ≈ 0.75
    @test @jit(convert_abstract(number(3))) ≈ 1.5
    @test @jit(convert_integer(number(3))) == 3
    @test_throws ArgumentError @jit(convert_integer(number(1.5)))
    # A primitive type applied to a traced number, as `Float64.(values)` does.
    @test @jit(construct_same(number(1.5))) ≈ 3.0
    @test @jit(construct_wider(number(3))) ≈ 1.5
    @test_throws ArgumentError @jit(construct_checked(number(1.5)))
    @test @jit(wide_float(number(1.5))) ≈ 3.0
end

function sum_type_kept(x)
    T = eltype(x)
    S = Core.Compiler.return_type(+, Base.inferencebarrier(Tuple{T,T}))
    return S === T ? x .+ 1 : x .- 1
end
function sum_type_kept_in_world(x)
    T = eltype(x)
    world = ccall(:jl_get_tls_world_age, UInt, ())
    S = Core.Compiler.return_type(Base.inferencebarrier(Tuple{typeof(+),T,T}), world)
    return S === T ? x .+ 1 : x .- 1
end

@testset "Core.Compiler.return_type called in a trace" begin
    # Inference folds a call it can type, so the argument types pass a barrier:
    # the call is then traced, as when RK computes an element type.
    @test Array(@jit(sum_type_kept(Reactant.to_rarray([1.0, 2.0])))) ≈ [2.0, 3.0]
    @test Array(@jit(sum_type_kept_in_world(Reactant.to_rarray([1.0, 2.0])))) ≈ [2.0, 3.0]
end

struct KeepsCode{A}
    values::A
    code::Any
end
shifted(k::KeepsCode) = k.values .+ 1

@testset "Code an object keeps is not traced into its globals" begin
    # The `GlobalRef` of a global, and its binding, which refers back to it.
    code = Expr(:call, GlobalRef(Base, :sin), 1.0)
    eval(code)
    k = KeepsCode(Reactant.to_rarray([1.0, 2.0]), code)
    @test Array(@jit(shifted(k))) ≈ [2.0, 3.0]
end

@testset "An immutable Ref is a zero-dimensional broadcast operand" begin
    @test Array(@jit(apply_wrapped(Reactant.to_rarray([0.0, 1.0, 2.0])))) ≈ sin.([0.0, 1.0, 2.0])
end

scaled_cells(x) = sum(Reactant.aos_to_soa([x[i] * i for i in eachindex(x)]))

@testset "An array of many traced scalars becomes one traced array" begin
    values = collect(range(0.0, 1.0; length=2000))
    x = Reactant.to_rarray(values)
    expected = sum(i * v for (i, v) in enumerate(values))
    @test Reactant.@allowscalar(@jit(scaled_cells(x))) ≈ expected
    grid = Reactant.to_rarray(reshape(values[1:6], 2, 3))
    kept(x) = Reactant.aos_to_soa([x[i, j] for i in 1:2, j in 1:3])
    @test Array(Reactant.@allowscalar(@jit(kept(grid)))) == reshape(values[1:6], 2, 3)
end

plain_tracer(x, mode) = Reactant.make_tracer(Reactant.OrderedIdDict(), x, (), mode)

@testset "An array of plain numbers is its own trace, without a copy" begin
    x = collect(range(0.0, 1.0; length=100_000))
    @testset "$mode" for mode in (
        Reactant.TracedSetPath,
        Reactant.TracedTrack,
        Reactant.NoStopTracedTrack,
        Reactant.ConcreteToTraced,
    )
        @test plain_tracer(x, mode) === x
        @test @allocated(plain_tracer(x, mode)) < sizeof(x) ÷ 10
    end
end
