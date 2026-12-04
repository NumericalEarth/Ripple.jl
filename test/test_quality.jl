using Aqua
using ExplicitImports

@testset "Code quality" begin
    Aqua.test_all(Ripple)
    @test check_no_implicit_imports(Ripple) === nothing
    @test check_no_stale_explicit_imports(Ripple) === nothing
end
