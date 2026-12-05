# Use the common analytical cases with unbounded parameters.
@testset "DIRECT_IPOPT with automatic gradients" begin
    test_alg_interval((algorithm=:DIRECT_IPOPT, skip=[]);
        method=:DIRECT_IPOPT,
        loss_grad=:AUTODIFF, constraint_tol=1e-8, ipopt_tol=1e-8)
end

@testset "DIRECT_IPOPT with finite differences" begin
    test_alg_interval((algorithm=:DIRECT_IPOPT, skip=[]);
        method=:DIRECT_IPOPT,
        loss_grad=:FINITE, constraint_tol=1e-8, ipopt_tol=1e-8)
end
