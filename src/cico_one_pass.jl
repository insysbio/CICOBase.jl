# evaluate right bound of scan_func
function get_right_endpoint(
    theta_init::Vector{Float64}, # initial point of parameters
    scan_func::Function, # h(theta) function for predictions or parameters
    loss_func::Function, # lambda(theta) - labmbda_min - delta_lambda
    method::Val{:CICO_ONE_PASS}; # function works only for method ONE_PASS;

    theta_bounds::Vector{Tuple{Float64,Float64}} = fill(DEFAUL_THETA_BOUNDS_ITEM, length(theta_init)),
    scan_bound::Float64 = 9.0,
    scan_tol::Float64 = 1e-3,
    scan_rtol::Float64 = 0.,
    penalty_tol::Float64 = 1e-6,
    constraint_tol::Float64 = 1e-3,
    # better results for LN_NELDERMEAD, :LD_MMA, :LD_SLSQP, :LD_CCSAQ
    # worse results for :LN_COBYLA, :LN_PRAXIS
    # errors for :LN_BOBYQA, :LN_SBPLX, :LN_NEWUOA
    local_alg::Symbol = DEFAULT_LOCAL_ALG,
    # Used by :LN_COBYLA, :LN_PRAXIS, :LN_NEWUOA, :LN_NEWUOA_BOUND,
    # :LN_BOBYQA, :LN_NELDERMEAD, :LN_SBPLX, :LD_MMA, :LD_CCSAQ.
    # Ignored by :LD_LBFGS, :LD_VAR1, :LD_VAR2, :LD_SLSQP,
    # :LD_TNEWTON, :LD_TNEWTON_RESTART, :LD_TNEWTON_PRECOND,
    # :LD_TNEWTON_PRECOND_RESTART (NLopt src/api/optimize.c).
    local_initial_step = nothing,
    # options for local fitter :max_iter
    max_iter::Int = 10^5,
    scan_grad::Union{Function, Symbol} = :EMPTY,
    loss_grad::Union{Function, Symbol} = :EMPTY,
    kwargs...
)
    # dim of the theta vector
    n_theta = length(theta_init)
    
    # checking scan_grad, loss_grad
    is_gradient = occursin(r"^LD_", String(local_alg))
    if scan_grad == :EMPTY && is_gradient
        throw(ArgumentError("`scan_grad` must be set for gradient local fitter `$(local_alg)`"))
    end
    if loss_grad == :EMPTY && is_gradient
        throw(ArgumentError("`loss_grad` must be set for gradient local fitter `$(local_alg)`"))
    end

    # optimizer
    local_opt = Opt(local_alg, n_theta)
    # The local objective includes AUGLAG's penalty for loss_func. Its scale
    # changes with the penalty coefficient. Independent local tolerances let
    # callers control the accuracy of these penalized subproblems.
    for (name, tol) in ((:penalty_tol, penalty_tol),
                        (:constraint_tol, constraint_tol))
        isfinite(tol) && tol >= 0 || throw(ArgumentError("$name must be finite and nonnegative"))
    end
    ftol_abs!(local_opt, penalty_tol)
    ftol_rel!(local_opt, 0.0)
    # This is not used here. Default is NULL
    #xtol_abs!(local_opt, 1e-3)
    # AUGLAG replaces a nonpositive local xtol_rel with 1e-8 when local
    # ftol_rel is also nonpositive. Keep this criterion nearly inactive so
    # the absolute function tolerance can stop the local optimization first.
    xtol_rel!(local_opt, 1e-18)
    # initial step for optimization
    if !isnothing(local_initial_step)
        initial_step!(local_opt, _validated_local_initial_step(local_initial_step, n_theta))
    end

    NLopt.nlopt_set_param(local_opt, "tolg", MAGIC_TOLG) # default 1e-8

    opt = Opt(:LN_AUGLAG, n_theta)
    function stop_after_callback_error(e, code, g, source)
        e isa NLopt.ForcedStop && throw(e) # Preserve an explicit NLopt stop from user code.
        @warn "Error in $source" exception = (e, catch_backtrace())
        NLopt.force_stop!(opt, code)
        fill!(g, 0.0)
        return 0.0 # NLopt still needs a finite callback result before stopping.
    end

    function constraints_func(x, g) # testing grad methods
        loss_value = try
            loss_func(x)
        catch e
            return stop_after_callback_error(e, STOP_CODE_LOSS_ERROR, g, "loss_func")
        end
        
        # Only report scan-bound success for points inside theta_bounds. This
        # also protects the alternative inequality-constraint implementation,
        # whose intermediate callback points can be outside the bounds.
        within_theta_bounds = all(i -> theta_bounds[i][1] <= x[i] <= theta_bounds[i][2], 1:n_theta)
        if loss_value < 0. && within_theta_bounds
            scan_value = try
                scan_func(x)
            catch e
                return stop_after_callback_error(e, STOP_CODE_SCAN_ERROR, g, "scan_func")
            end
            if scan_value >= scan_bound
                NLopt.force_stop!(opt, STOP_CODE_SCAN_BOUND)
                fill!(g, 0.0)
                return loss_value
            end
        end
        if length(g) > 0
            try
                if isa(loss_grad, Function)
                    g .= loss_grad(x)
                elseif loss_grad == :AUTODIFF
                    ForwardDiff.gradient!(g, loss_func, x)
                elseif loss_grad == :FINITE
                    Calculus.finite_difference!(loss_func, x, g, :central)
                end
            catch e
                return stop_after_callback_error(e, STOP_CODE_LOSS_GRAD_ERROR, g, "loss gradient")
            end
        end
        
        return loss_value
    end

    function obj_func(x, g)
        if length(g) > 0
            try
                if isa(scan_grad, Function)
                    g .= scan_grad(x)
                elseif scan_grad == :AUTODIFF
                    ForwardDiff.gradient!(g, scan_func, x)
                elseif scan_grad == :FINITE
                    Calculus.finite_difference!(scan_func, x, g, :central)
                end
            catch e
                return stop_after_callback_error(e, STOP_CODE_SCAN_GRAD_ERROR, g, "scan gradient")
            end
        end
        return try
            scan_func(x)
        catch e
            stop_after_callback_error(e, STOP_CODE_SCAN_ERROR, g, "scan_func")
        end
    end

    # constrain optimizer
    ftol_abs!(opt, scan_tol)
    ftol_rel!(opt, scan_rtol)

    max_objective!(
        opt,
        obj_func
        )
        
    local_optimizer!(opt, local_opt)
    maxeval!(opt, max_iter)

    # inequality constraints
    inequality_constraint!(
        opt,
        constraints_func,
        constraint_tol
    )

    # version 1: box constraints passed to :LN_AUGLAG and local methods
    opt.lower_bounds = [tb[1] for tb in theta_bounds]
    opt.upper_bounds = [tb[2] for tb in theta_bounds]

    # version 2: creating lower and upper bounds as general constraints
    # NLopt requires c(x) <= 0; infinite bounds must not become callbacks
    # returning infinities. Gradients are needed for gradient local methods.
    # for i in 1:n_theta
    #     lower, upper = theta_bounds[i]
    #     if isfinite(upper)
    #         inequality_constraint!(opt, (x, g) -> begin
    #             if !isempty(g)
    #                 fill!(g, 0.0)
    #                 g[i] = 1.0
    #             end
    #             x[i] - upper
    #         end, 0.0)
    #     end
    #     if isfinite(lower)
    #         inequality_constraint!(opt, (x, g) -> begin
    #             if !isempty(g)
    #                 fill!(g, 0.0)
    #                 g[i] = -1.0
    #             end
    #             lower - x[i]
    #         end, 0.0)
    #     end
    # end

    # start optimization
    (optf, optx, ret) = try 
        optimize(opt, theta_init)
    catch e
        @warn "Error when call optimize($opt, $theta_init)" exception = (e, catch_backtrace())
        return (nothing, ProfilePoint[], :UNKNOWN_STOP)
    end

    stop_code = NLopt.force_stop(opt)
    if stop_code == STOP_CODE_SCAN_BOUND
        res = (nothing, ProfilePoint[], :SCAN_BOUND_REACHED)
    elseif stop_code == STOP_CODE_LOSS_ERROR
        res = (nothing, ProfilePoint[], :LOSS_ERROR_STOP)
    elseif stop_code == STOP_CODE_SCAN_ERROR
        res = (nothing, ProfilePoint[], :SCAN_ERROR_STOP)
    elseif stop_code == STOP_CODE_LOSS_GRAD_ERROR
        res = (nothing, ProfilePoint[], :LOSS_GRAD_ERROR_STOP)
    elseif stop_code == STOP_CODE_SCAN_GRAD_ERROR
        res = (nothing, ProfilePoint[], :SCAN_GRAD_ERROR_STOP)
    elseif ret == :MAXEVAL_REACHED
        res = (nothing, ProfilePoint[], :MAX_ITER_STOP)
    elseif ret == :FORCED_STOP
        res = (nothing, ProfilePoint[], :NLOPT_FORCED_STOP)
    elseif ret == :FAILURE
        res = (nothing, ProfilePoint[], :NLOPT_FAILURE)
    elseif ret == :FTOL_REACHED # successful result
        loss = try
            loss_func(optx)
        catch e
            @warn "Error in loss_func after optimization" exception = (e, catch_backtrace())
            return (nothing, ProfilePoint[], :LOSS_ERROR_STOP)
        end
        pp = [ ProfilePoint(optf, loss, optx, ret, nothing) ]
        res = (optf, pp, :BORDER_FOUND_BY_SCAN_TOL)
    else
        # Other NLopt results without a recognized stopping condition.
        res = (nothing, ProfilePoint[], :UNKNOWN_STOP)
    end

    return res
end

function get_right_endpoint(
    theta_init::Vector{Float64}, # initial point of parameters
    theta_num::Int, # number of parameter to scan
    loss_func::Function, # lambda(theta) - labmbda_min - delta_lambda
    method::Val{:CICO_ONE_PASS}; # function works only for method ONE_PASS;

    theta_bounds::Vector{Tuple{Float64,Float64}} = fill(DEFAUL_THETA_BOUNDS_ITEM, length(theta_init)),
    scan_bound::Float64 = 9.0,
    scan_tol::Float64 = 1e-3,
    scan_rtol::Float64 = 0.,
    penalty_tol::Float64 = 1e-6,
    constraint_tol::Float64 = 1e-3,
    local_alg::Symbol = DEFAULT_LOCAL_ALG,
    local_initial_step = nothing,
    max_iter::Int = 10^5,
    loss_grad::Union{Function, Symbol} = :EMPTY,
    kwargs...
)
    # checking arguments
    if theta_num > length(theta_init)
        throw(DomainError(theta_num, "theta_num exceed theta dimension"))
    end

    scan_func(theta::Vector) = theta[theta_num]
    scan_grad(theta::Vector) = begin
        res = zeros(length(theta_init))
        res[theta_num] = 1.
        return res
    end

    get_right_endpoint(
        theta_init,
        scan_func,
        loss_func,
        method;

        theta_bounds,
        scan_bound,
        scan_tol,
        scan_rtol,
        penalty_tol,
        constraint_tol,
        local_alg,
        local_initial_step,
        max_iter,
        scan_grad,
        loss_grad
        #kwargs...
    )
end
