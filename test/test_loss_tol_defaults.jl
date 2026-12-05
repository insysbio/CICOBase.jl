@testset "method-specific loss tolerances" begin
    loss_defaults(x) = (x[1] - 3.0)^2
    scan_defaults(x) = x[1]
    for method in (:CICO_ONE_PASS, :LIN_EXTRAPOL, :QUADR_EXTRAPOL)
        expected_tol = method == :CICO_ONE_PASS ? 1e-3 : 0.0
        implicit = get_interval([3.0], 1, loss_defaults, method;
            loss_crit=4.0, silent=true)
        tolerance_option = method == :CICO_ONE_PASS ? (; constraint_tol=expected_tol) : (; loss_tol=expected_tol)
        explicit = get_interval([3.0], 1, loss_defaults, method;
            loss_crit=4.0, silent=true, tolerance_option...)
        @test [(p.status, p.value) for p in implicit.result] ==
              [(p.status, p.value) for p in explicit.result]
    end
    for tolerance in (-1.0, Inf, NaN)
        @test_throws ArgumentError get_endpoint([3.0], scan_defaults, loss_defaults, :CICO_ONE_PASS;
            loss_crit=4.0, constraint_tol=tolerance, silent=true)
        @test_throws ArgumentError get_endpoint([3.0], 1, loss_defaults, :CICO_ONE_PASS;
            loss_crit=4.0, constraint_tol=tolerance, silent=true)
    end
    endpoint = get_endpoint([3.0], scan_defaults, loss_defaults, :CICO_ONE_PASS;
        loss_crit=4.0, constraint_tol=0.0, silent=true)
    @test endpoint isa CICOBase.EndPoint
    for method in (:CICO_ONE_PASS, :DIRECT_IPOPT)
        options = method == :DIRECT_IPOPT ? (; loss_grad=:AUTODIFF, scan_grad=:AUTODIFF) : (;)
        for scan in (1, scan_defaults)
            grad_options = scan isa Int && method == :DIRECT_IPOPT ? (; loss_grad=:AUTODIFF) : options
            default = get_endpoint([3.0], scan, loss_defaults, method;
                loss_crit=4.0, silent=true, grad_options...)
            ignored = get_endpoint([3.0], scan, loss_defaults, method;
                loss_crit=4.0, loss_tol=1e-8, silent=true, grad_options...)
            @test (default.status, default.value) == (ignored.status, ignored.value)
        end
    end
end
