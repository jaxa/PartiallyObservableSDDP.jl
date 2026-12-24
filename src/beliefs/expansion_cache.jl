# Scratch used only by the second-order belief kernels. Each constructor call
# selects this helper by use, not by tensor rank: first derivatives also need
# four-dimensional covariance buffers and physical dynamics Hessians.
@inline function _second_order_zeros(::Type{T}, order::Int, dims::Vararg{Int,N}) where {T,N}
    return order == 2 ? zeros(T, dims...) : zeros(T, ntuple(_ -> 0, N))
end
@inline function _covariance_result_zeros(::Type{T}, order::Int, dims::Vararg{Int,N}) where {T,N}
    return order == 1 && N == 3 ? zeros(T, 0, 0, 0) : zeros(T, dims...)
end

﻿
struct FullCovarianceDerivativeResults{T}
    dxdx::Matrix{T}
    dxdu::Matrix{T}

    dSigmadx::Matrix{T}
    dSigmadSigma::Matrix{T}
    dSigmadu::Matrix{T}

    dPdx::Matrix{T}
    dPdSigma::Matrix{T}
    dPdP::Matrix{T}
    dPdu::Matrix{T}
    dPdK::Matrix{T}

    dxdxx::Array{T,3}
    dxdux::Array{T,3}
    dxduu::Array{T,3}

    dSigmadxx::Array{T,3}
    dSigmadux::Array{T,3}
    dSigmaduu::Array{T,3}
    dSigmadSigmaSigma::Array{T,3}
    dSigmadxSigma::Array{T,3}
    dSigmaduSigma::Array{T,3}

    dPdxx::Array{T,3}
    dPdux::Array{T,3}
    dPduu::Array{T,3}
    dPdxP::Array{T,3}
    dPduP::Array{T,3}
    dPdxSigma::Array{T,3}
    dPdSigmaSigma::Array{T,3}
    dPduSigma::Array{T,3}
    dPdKx::Array{T,3}
    dPdKP::Array{T,3}
    dPdKu::Array{T,3}
    dPdKK::Array{T,3}

    function FullCovarianceDerivativeResults{T}(Nx,Nu,Nw,Nobs; derivative_order::Int=2) where T
        derivative_order in (1, 2) || throw(ArgumentError("derivative_order must be 1 or 2"))
        dxdx = _covariance_result_zeros(T, derivative_order, Nx, Nx)
        dxdu = _covariance_result_zeros(T, derivative_order, Nx, Nu)

        dSigmadx = _covariance_result_zeros(T, derivative_order, Nx^2, Nx)
        dSigmadSigma = _covariance_result_zeros(T, derivative_order, Nx^2, Nx^2)
        dSigmadu = _covariance_result_zeros(T, derivative_order, Nx^2, Nu)

        dPdx = _covariance_result_zeros(T, derivative_order, Nx^2, Nx)
        dPdSigma = _covariance_result_zeros(T, derivative_order, Nx^2, Nx^2)
        dPdP = _covariance_result_zeros(T, derivative_order, Nx^2, Nx^2)
        dPdu = _covariance_result_zeros(T, derivative_order, Nx^2, Nu)
        dPdK = _covariance_result_zeros(T, derivative_order, Nx^2, Nu*Nx)

        dxdxx = _covariance_result_zeros(T, derivative_order, Nx, Nx, Nx)
        dxdux = _covariance_result_zeros(T, derivative_order, Nx, Nu, Nx)
        dxduu = _covariance_result_zeros(T, derivative_order, Nx, Nu, Nu)

        dSigmadxx = _covariance_result_zeros(T, derivative_order, Nx^2, Nx, Nx)
        dSigmadux = _covariance_result_zeros(T, derivative_order, Nx^2, Nu, Nx)
        dSigmaduu = _covariance_result_zeros(T, derivative_order, Nx^2, Nu, Nu)
        dSigmadSigmaSigma = _covariance_result_zeros(T, derivative_order, Nx^2, Nx^2, Nx^2)
        dSigmadxSigma = _covariance_result_zeros(T, derivative_order, Nx^2, Nx, Nx^2)
        dSigmaduSigma = _covariance_result_zeros(T, derivative_order, Nx^2, Nu, Nx^2)
        dPdxx = _covariance_result_zeros(T, derivative_order, Nx^2, Nx, Nx)
        dPdux = _covariance_result_zeros(T, derivative_order, Nx^2, Nu, Nx)
        dPduu = _covariance_result_zeros(T, derivative_order, Nx^2, Nu, Nu)
        dPdxP = _covariance_result_zeros(T, derivative_order, Nx^2, Nx, Nx^2)
        dPduP = _covariance_result_zeros(T, derivative_order, Nx^2, Nu, Nx^2)
        dPdSigmaSigma = _covariance_result_zeros(T, derivative_order, Nx^2, Nx^2, Nx^2)
        dPdxSigma = _covariance_result_zeros(T, derivative_order, Nx^2, Nx, Nx^2)
        dPduSigma = _covariance_result_zeros(T, derivative_order, Nx^2, Nu, Nx^2)
        dPdKx = _covariance_result_zeros(T, derivative_order, Nx^2, Nu*Nx, Nx)
        dPdKP = _covariance_result_zeros(T, derivative_order, Nx^2, Nu*Nx, Nx^2)
        dPdKu = _covariance_result_zeros(T, derivative_order, Nx^2, Nu*Nx, Nu)
        dPdKK = _covariance_result_zeros(T, derivative_order, Nx^2, Nu*Nx, Nu*Nx)

        new{T}(dxdx, dxdu, dSigmadx, dSigmadSigma, dSigmadu, dPdx, dPdSigma, dPdP, dPdu, dPdK,
                            dxdxx, dxdux, dxduu, dSigmadxx, dSigmadux, dSigmaduu, dSigmadSigmaSigma, dSigmadxSigma, dSigmaduSigma,
                            dPdxx, dPdux, dPduu, dPdxP, dPduP, dPdxSigma, dPdSigmaSigma, dPduSigma, dPdKx, dPdKP, dPdKu, dPdKK)
    end
end

# Only the element type is a type parameter: the dimensions are read from the
# arrays, so derivative kernels taking this cache compile once per element type.
struct FullCovarianceDerivativeCache{T}
    dP::Array{T,4}
    PS::Matrix{T}
    SdP::Array{T,4}

    Sx::Array{T,3}
    Su::Array{T,3}
    PSx::Array{T,3}
    PSu::Array{T,3}
    dPdK::Array{T,4}
    dPdKP::Array{T,6}
    dPdKx::Array{T,5}
    dPdKu::Array{T,5}
    dPdKK::Array{T,6}

    DuP::Array{T,4}
    Dudelta::Array{T,4}
    Sdelta::Array{T,4}

    dPtmpdx::Array{T,3}
    dPdSigma::Array{T,4}
    dPtmpdu::Array{T,3}

    dPtmpdxx::Array{T,4}
    dPtmpdux::Array{T,4}
    dPtmpduu::Array{T,4}
    dPdxSigma::Array{T,5}
    dPdSigmaSigma::Array{T,6}
    dPduSigma::Array{T,5}

    LambdaDx::Matrix{T}
    SigmanLambdaDx::Matrix{T}
    DxLambda::Matrix{T}
    DxLambdaSigman::Matrix{T}

    dLambdadx::Array{T,3}
    dLambdadu::Array{T,3}
    dLambdapostdx::Array{T,3}
    dLambdapostdu::Array{T,3}

    dSigmadSigma::Array{T,4}
    dLambdadSigma::Array{T,4}

    dSigmadSigmaLambdaDx::Array{T,4}
    dLambdadSigmaDx::Array{T,4}
    dSigmadxLambdaDx::Array{T,3}
    dLambdadxDx::Array{T,3}
    LambdaDxx::Array{T,3}
    dSigmaduLambdaDx::Array{T,3}
    dLambdaduDx::Array{T,3}
    LambdaDux::Array{T,3}
    SigmandLambdadSigmaDx::Array{T,4}
    SigmandLambdadxDx::Array{T,3}
    SigmanLambdaDxx::Array{T,3}
    SigmandLambdaduDx::Array{T,3}
    SigmanLambdaDux::Array{T,3}

    DxxLambda::Array{T,3}
    DuxLambda::Array{T,3}
    DxxLambdaSigman::Array{T,3}
    DuxLambdaSigman::Array{T,3}
    DxdLambdadx::Array{T,3}
    DxdLambdadu::Array{T,3}
    DxdLambdadSigma::Array{T,4}
    DxdLambdadxSigman::Array{T,3}
    DxdLambdaduSigman::Array{T,3}
    DxdLambdadSigmaSigman::Array{T,4}
    DxLambdadSigmadx::Array{T,3}
    DxLambdadSigmadu::Array{T,3}
    DxLambdadSigmadSigma::Array{T,4}

    dSigmadSigmaSigma::Array{T,6}
    dSigmadxSigma::Array{T,5}
    dSigmaduSigma::Array{T,5}

    #### for each observation
    SigmaGamma::Vector{Matrix{T}}
    PXiSigmaGamma::Vector{Matrix{T}}
    GammaPXi::Vector{Matrix{T}}
    GammaPXiSigmaGamma::Matrix{T}
    dPXi::Vector{Array{T,4}}

    dSigmaGammadx::Vector{Array{T,3}}
    dSigmaGammadSigma::Vector{Array{T,4}}
    dSigmaGammadu::Vector{Array{T,3}}
    dSigmaGammadxx::Vector{Array{T,4}}
    dSigmaGammadxSigma::Vector{Array{T,5}}
    dSigmaGammadSigmaSigma::Vector{Array{T,6}}
    dSigmaGammadux::Vector{Array{T,4}}
    dSigmaGammaduSigma::Vector{Array{T,5}}
    dSigmaGammaduu::Vector{Array{T,4}}

    dGalldx::Vector{Array{T,3}}
    dGalldSigma::Vector{Array{T,4}}
    dGalldu::Vector{Array{T,3}}
    dGalldxx::Vector{Array{T,4}}
    dGalldxSigma::Vector{Array{T,5}}
    dGalldSigmaSigma::Vector{Array{T,6}}
    dGalldux::Vector{Array{T,4}}
    dGallduSigma::Vector{Array{T,5}}
    dGallduu::Vector{Array{T,4}}

    SigmaGammadPXi::Vector{Array{T,4}}
    SigmaGammadPXiGamma::Array{T,4}  # NTuple{Nobs, Array{T,4}} → Array{T,4}
    dPXiSigmaGamma::Vector{Array{T,4}}
    GammadPXiSigmaGamma::Array{T,4}
    PXidSigmaGammadx::Vector{Array{T,3}}
    PXidSigmaGammadu::Vector{Array{T,3}}
    PXidSigmaGammadSigma::Vector{Array{T,4}}

    dGammaPXiSigmaGammax::Array{T,3}
    dGammaPXiSigmaGammau::Array{T,3}
    dPXiSigmaGammaGammadx::Array{T,3}
    dPXiSigmaGammaGammadu::Array{T,3}

    dPtmpdx_::Array{T,3}  # NTuple{Nobs, Array{T,3}} → Array{T,3}
    dPdSigma_::Array{T,4}     # NTuple{Nobs, Array{T,3}} → Array{T,4}
    dPtmpdu_::Array{T,3}  # NTuple{Nobs, Array{T,3}} → Array{T,3}

    dPtmpdxx_::Array{T,4}  # NTuple{Nobs, Array{T,4}} → Array{T,4}
    dPtmpdux_::Array{T,4}  # NTuple{Nobs, Array{T,4}} → Array{T,4}
    dPtmpduu_::Array{T,4}  # NTuple{Nobs, Array{T,4}} → Array{T,4}
    dPdxSigma_::Array{T,5}     # NTuple{Nobs, Array{T,5}} → Array{T,5}
    dPdSigmaSigma_::Array{T,6}     # NTuple{Nobs, Array{T,6}} → Array{T,6}
    dPduSigma_::Array{T,5}     # NTuple{Nobs, Array{T,5}} → Array{T,5}

    dPdx::Array{T,3}
    dPdP::Array{T,4}
    dPdu::Array{T,3}
    dPdxx::Array{T,4}
    dPdux::Array{T,4}
    dPduu::Array{T,4}
    dPdxP::Array{T,5}
    dPduP::Array{T,5}

    # estimation error covariance
    dGamma1dx::Array{T,3}
    dGamma1du::Array{T,3}
    dGamma2dx::Array{T,3}
    dGamma2du::Array{T,3}
    dGamma3dx::Array{T,3}
    dGamma3du::Array{T,3}
    dGamma1dxx::Array{T,4}
    dGamma1dux::Array{T,4}
    dGamma1duu::Array{T,4}
    dGamma2dxx::Array{T,4}
    dGamma2dux::Array{T,4}
    dGamma2duu::Array{T,4}
    dGamma3dxx::Array{T,4}
    dGamma3dux::Array{T,4}
    dGamma3duu::Array{T,4}
    dGamma4dx::Vector{Array{T,3}}
    dGamma4du::Vector{Array{T,3}}
    dGamma4dxx::Vector{Array{T,4}}
    dGamma4dux::Vector{Array{T,4}}
    dGamma4duu::Vector{Array{T,4}}
    dU_bar_dx::Vector{Array{T,3}}
    dU_bar_du::Vector{Array{T,3}}
    dU_bar_dxx::Vector{Array{T,4}}
    dU_bar_dux::Vector{Array{T,4}}
    dU_bar_duu::Vector{Array{T,4}}

    dGdx::Array{T,3}
    dGdu::Array{T,3}
    dGdxx::Array{T,4}
    dGdux::Array{T,4}
    dGduu::Array{T,4}

    dGammadx::Vector{Array{T,3}}
    dGammadu::Vector{Array{T,3}}
    dGammadxx::Vector{Array{T,4}}
    dGammadux::Vector{Array{T,4}}
    dGammaduu::Vector{Array{T,4}}

    dSigmadx::Array{T,3}
    dSigmadu::Array{T,3}
    dSigmadxx::Array{T,4}
    dSigmadux::Array{T,4}
    dSigmaduu::Array{T,4}

    F2xDx::Array{T,3}
    F2xDu::Array{T,3}
    F2xxDx::Array{T,4}
    F2xxDu::Array{T,4}

    # 1st order
    dG1dx::Array{T,3}
    dG1du::Array{T,3}
    dG2dx::Array{T,3}
    dG2du::Array{T,3}

    # 2nd order
    dG1dxx::Array{T,4}
    dG1dux::Array{T,4}
    dG1duu::Array{T,4}
    dG2dxx::Array{T,4}
    dG2dux::Array{T,4}
    dG2duu::Array{T,4}

    DxxSigma::Array{T,3}
    DuxSigma::Array{T,3}

    # 1st order
    dSigmapredx::Array{T,3}
    dSigmapredu::Array{T,3}

    dSigmapredxLambda::Array{T,3}
    dSigmapreduLambda::Array{T,3}

    # 2nd order
    dSigmapredxx::Array{T,4}
    dSigmapredux::Array{T,4}
    dSigmapreduu::Array{T,4}
    dLambdadxx::Array{T,4}
    dLambdadux::Array{T,4}
    dLambdaduu::Array{T,4}

    dSigmaLambdapredxx::Array{T,4}
    dSigmaLambdapredux::Array{T,4}
    dSigmaLambdapreduu::Array{T,4}

    ## intermediate tensor
    HxDx::Vector{Matrix{T}}
    HxDxx::Vector{Array{T,3}}
    HxxDx::Vector{Array{T,3}}
    HxxDxDx::Vector{Array{T,3}}
    HxDux::Vector{Array{T,3}}
    HxxDu::Vector{Array{T,3}}
    HxxDxDu::Vector{Array{T,3}}
    RxDx::Vector{Array{T,3}}
    RxDu::Vector{Array{T,3}}

    WinvC::Vector{Matrix{T}}
    WinvRxDx::Vector{Array{T,3}}
    WinvRxDu::Vector{Array{T,3}}

    # 1st order
    dCdx::Vector{Array{T,3}}
    dCdu::Vector{Array{T,3}}
    dHdx::Vector{Array{T,3}}
    dHdu::Vector{Array{T,3}}
    dWdx::Vector{Array{T,3}}
    dWdu::Vector{Array{T,3}}
    dWdxx::Vector{Array{T,4}}
    dWdux::Vector{Array{T,4}}
    dWduu::Vector{Array{T,4}}

    ## intermediate tensor
    CWx::Vector{Array{T,3}}
    CWu::Vector{Array{T,3}}
    WinvHxDx::Vector{Matrix{T}}
    WinvHxDxF1::Vector{Matrix{T}}
    HxDxF1::Vector{Matrix{T}}
    DxF1::Matrix{T}
    WinvCHx::Vector{Array{T,3}}
    WinvChx::Vector{Matrix{T}}
    Winvhx::Vector{Matrix{T}}
    HxF::Vector{Matrix{T}}
    WinvCHu::Vector{Array{T,3}}
    DxxF1::Array{T,3}
    DuxF1::Array{T,3}
    WinvCHxDx::Vector{Matrix{T}}
    FxDx::Array{T,3}
    FxDu::Array{T,3}
    WinvRsqrt::Vector{Matrix{T}}
    WinvCRsqrt_x::Vector{Array{T,3}}
    WinvhxF::Vector{Matrix{T}}

    ## intermediate tensor
    WinvHxDxF1x::Vector{Array{T,3}}
    HxxDxx::Vector{Array{T,4}}
    HxxDux::Vector{Array{T,4}}
    HxxDuu::Vector{Array{T,4}}
    dCdxx::Vector{Array{T,4}}
    dCdux::Vector{Array{T,4}}
    dCduu::Vector{Array{T,4}}
    dHdxx::Vector{Array{T,4}}
    dHdux::Vector{Array{T,4}}
    dHduu::Vector{Array{T,4}}

    #intermediate tensors
    WinvRx::Vector{Array{T,3}}
    WinvRxx::Vector{Array{T,4}}
    WinvRxxDx::Vector{Array{T,4}}
    WinvRxxDu::Vector{Array{T,4}}
    WinvRxxDxDx::Vector{Array{T,4}}
    WinvRxxDuDx::Vector{Array{T,4}}
    WinvRxxDuDu::Vector{Array{T,4}}
    WinvRxDxx::Vector{Array{T,4}}
    WinvRxDux::Vector{Array{T,4}}
    WinvRxDuu::Vector{Array{T,4}}
    WinvRxDxWinv::Vector{Array{T,3}}
    WinvRxDuWinv::Vector{Array{T,3}}

    CxWx::Vector{Array{T,4}}
    CxWu::Vector{Array{T,4}}
    CxWinv::Vector{Array{T,3}}
    CWxx::Vector{Array{T,4}}
    CuWx::Vector{Array{T,4}}
    CuWu::Vector{Array{T,4}}
    CuWinv::Vector{Array{T,3}}
    CWux::Vector{Array{T,4}}
    CWuu::Vector{Array{T,4}}

    CxWinvhx::Vector{Array{T,3}}
    dHdxDx::Vector{Array{T,3}}
    CuWinvhx::Vector{Array{T,3}}
    dHduDx::Vector{Array{T,3}}

    dHdxF1::Vector{Array{T,3}}
    HxDxF1x::Vector{Array{T,3}}
    HxDxF1u::Vector{Array{T,3}}
    hxDxxF1::Vector{Array{T,3}}
    WinvCdHdx::Vector{Array{T,3}}
    DxF1x::Array{T,3}
    WinvChxDxx::Vector{Array{T,3}}
    WinvCdHdxx::Vector{Array{T,4}}
    WinvHxDxF1u::Vector{Array{T,3}}
    DxF1u::Array{T,3}
    dHduF1::Vector{Array{T,3}}
    WinvCdHdux::Vector{Array{T,4}}
    hxDuxF1::Vector{Array{T,3}}
    WinvChxDux::Vector{Array{T,3}}
    WinvCdHdu::Vector{Array{T,3}}
    WinvCdHduu::Vector{Array{T,4}}

    dHdxF::Vector{Array{T,3}}
    HxFxDx::Vector{Array{T,3}}
    FxxDx::Array{T,4}
    FxxDxDx::Array{T,4}
    FxDxx::Array{T,4}
    CWxHx::Vector{Array{T,3}}
    dHduF::Vector{Array{T,3}}
    FxxDu::Array{T,4}
    FxxDuDx::Array{T,4}
    FxDux::Array{T,4}
    HxFxDu::Vector{Array{T,3}}
    FxxDuDu::Array{T,4}
    FxDuu::Array{T,4}

    Rsqrt_x::Vector{Array{T,3}}
    Rsqrt_xx::Vector{Array{T,4}}
    Rsqrt_xDx::Vector{Array{T,3}}
    Rsqrt_xDu::Vector{Array{T,3}}
    Rsqrt_xxDx::Vector{Array{T,4}}
    Rsqrt_xxDu::Vector{Array{T,4}}
    Rsqrt_xxDxDx::Vector{Array{T,4}}
    Rsqrt_xxDuDx::Vector{Array{T,4}}
    Rsqrt_xxDuDu::Vector{Array{T,4}}

    #intermediate tensors
    dLambdadxSigmanext::Array{T,3}
    dLambdaduSigmanext::Array{T,3}
    dLambdadxSigmanext_tmp::Array{T,3}
    dLambdaduSigmanext_tmp::Array{T,3}
    dLambdadSigmaSigmanext::Array{T,4}
    dLambdadxSigmanextdLambdadxSigmanext::Array{T,4}
    dLambdaduSigmanextdLambdadxSigmanext::Array{T,4}
    dLambdaduSigmanextdLambdaduSigmanext::Array{T,4}
    dLambdadxxSigmanext::Array{T,4}
    dLambdaduxSigmanext::Array{T,4}
    dLambdaduuSigmanext::Array{T,4}

    Sigma::Matrix{T}
    P::Matrix{T}
    K::Matrix{T}
    dGdx_tmp::Array{T,3}
    dGdu_tmp::Array{T,3}

    Winv::Vector{Matrix{T}}
    Rsqrt::Vector{Matrix{T}}

    results_cache_i::FullCovarianceDerivativeResults{T}
    results_cache_c::FullCovarianceDerivativeResults{T}

    dxdxx_tmp::Array{T,3}
    dxdux_tmp::Array{T,3}
    dSigmadxx_tmp::Array{T,3}
    dSigmadux_tmp::Array{T,3}
    dSigmadxSigma_tmp::Array{T,3}
    dSigmadSigmaSigma_tmp::Array{T,3}
    dSigmaduSigma_tmp::Array{T,3}
    dPdxx_tmp::Array{T,3}
    dPdux_tmp::Array{T,3}
    dPdxSigma_tmp::Array{T,3}
    dPdSigmaSigma_tmp::Array{T,3}
    dPduSigma_tmp::Array{T,3}
    dPdxP_tmp::Array{T,3}
    dPduP_tmp::Array{T,3}
    # Scratch of _gamma3_second_derivatives!, one per shape met.
    gamma3::Vector{_Gamma3Workspace{T}}
    # Views of the update map for the derivative kernels (kernel_data.jl).
    kernel_views::_FullCovKernelViews{T}

    function FullCovarianceDerivativeCache{T}(Nx::Int, Nu::Int, Nw::Int, ny::Vector{Int}; derivative_order::Int=2) where {T}
        Nobs = length(ny)
        derivative_order in (1, 2) || throw(ArgumentError("derivative_order must be 1 or 2"))
        dP = zeros(T,Nx, Nx, Nx, Nx)
        for i in 1:Nx, j in 1:Nx
            dP[i, j, i, j] = 1.0
        end

        PS = zeros(T,Nx, Nx)
        SdP = zeros(T,Nx, Nx, Nx, Nx)
        Sx = zeros(T,Nx,Nx,Nx)
        Su = zeros(T,Nx,Nx,Nu)
        PSx = zeros(T,Nx,Nx,Nx)
        PSu = zeros(T,Nx,Nx,Nu)
        dPdK = zeros(T,Nx,Nx,Nu,Nx)
        dPdKP = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx,Nx,Nx)
        dPdKx = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx,Nx)
        dPdKu = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx,Nu)
        dPdKK = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx,Nu,Nx)

        DuP = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        Dudelta = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        Sdelta = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)

        dPtmpdx = zeros(T,Nx,Nx,Nx)
        dPdSigma = zeros(T,Nx,Nx,Nx,Nx)
        dPtmpdu = zeros(T,Nx,Nx,Nu)

        dPtmpdxx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dPtmpdux = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        dPtmpduu = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nu)
        dPdxSigma = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx,Nx)
        dPdSigmaSigma = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx,Nx,Nx)
        dPduSigma = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx,Nx)

        LambdaDx = zeros(T,Nx,Nx)
        SigmanLambdaDx = zeros(T,Nx,Nx)
        DxLambda = zeros(T,Nx,Nx)
        DxLambdaSigman = zeros(T,Nx,Nx)

        dLambdadx = zeros(T,Nx,Nx,Nx)
        dLambdadu = zeros(T,Nx,Nx,Nu)
        dLambdapostdx = zeros(T,Nx,Nx,Nx)
        dLambdapostdu = zeros(T,Nx,Nx,Nu)

        dSigmadSigma = zeros(T,Nx,Nx,Nx,Nx)
        dLambdadSigma = zeros(T,Nx,Nx,Nx,Nx)

        dSigmadSigmaLambdaDx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dLambdadSigmaDx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dSigmadxLambdaDx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        dLambdadxDx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        LambdaDxx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        dSigmaduLambdaDx = _second_order_zeros(T, derivative_order,Nx,Nu,Nx)
        dLambdaduDx = _second_order_zeros(T, derivative_order,Nx,Nu,Nx)
        LambdaDux = _second_order_zeros(T, derivative_order,Nx,Nu,Nx)
        SigmandLambdadSigmaDx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        SigmandLambdadxDx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        SigmanLambdaDxx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        SigmandLambdaduDx= _second_order_zeros(T, derivative_order,Nx,Nu,Nx)
        SigmanLambdaDux = _second_order_zeros(T, derivative_order,Nx,Nu,Nx)

        DxxLambda = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        DuxLambda = _second_order_zeros(T, derivative_order,Nx,Nu,Nx)
        DxxLambdaSigman = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        DuxLambdaSigman = _second_order_zeros(T, derivative_order,Nx,Nu,Nx)
        DxdLambdadx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        DxdLambdadu = _second_order_zeros(T, derivative_order,Nx,Nx,Nu)
        DxdLambdadSigma = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        DxdLambdadxSigman = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        DxdLambdaduSigman = _second_order_zeros(T, derivative_order,Nx,Nx,Nu)
        DxdLambdadSigmaSigman = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        DxLambdadSigmadx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        DxLambdadSigmadu = _second_order_zeros(T, derivative_order,Nx,Nx,Nu)
        DxLambdadSigmadSigma = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)

        dSigmadSigmaSigma = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx,Nx,Nx)
        dSigmadxSigma = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx,Nx)
        dSigmaduSigma = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx,Nx)

        SigmaGamma = [zeros(T, Nx, Nx+ny[k]+2*Nw) for k in 1:Nobs]
        PXiSigmaGamma = [zeros(T, Nx+ny[k]+2*Nw, Nx) for k in 1:Nobs]
        GammaPXi = [zeros(T, Nx, Nx+ny[k]+2*Nw) for k in 1:Nobs]
        GammaPXiSigmaGamma = _second_order_zeros(T, derivative_order,Nx,Nx)
        dPXi = [zeros(T, Nx+2*Nw+ny[k], Nx+2*Nw+ny[k], Nx, Nx) for k in 1:Nobs]
        for obs = 1:Nobs
            for i in 1:Nx, j in 1:Nx
                dPXi[obs][i, j, i, j] = 1.0
            end
        end

        dSigmaGammadx = [zeros(T, Nx, Nx+ny[k]+2*Nw, Nx) for k in 1:Nobs]
        dSigmaGammadSigma = [zeros(T, Nx, Nx+ny[k]+2*Nw, Nx, Nx) for k in 1:Nobs]
        dSigmaGammadu = [zeros(T, Nx, Nx+ny[k]+2*Nw, Nu) for k in 1:Nobs]
        dSigmaGammadxx = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nx, Nx) for k in 1:Nobs]
        dSigmaGammadxSigma = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nx, Nx, Nx) for k in 1:Nobs]
        dSigmaGammadSigmaSigma = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nx, Nx, Nx, Nx) for k in 1:Nobs]
        dSigmaGammadux = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nu, Nx) for k in 1:Nobs]
        dSigmaGammaduSigma = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nu, Nx, Nx) for k in 1:Nobs]
        dSigmaGammaduu = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nu, Nu) for k in 1:Nobs]

        dGalldx = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nx) for k in 1:Nobs]
        dGalldSigma = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nx, Nx) for k in 1:Nobs]
        dGalldu = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nu) for k in 1:Nobs]
        dGalldxx = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nx, Nx) for k in 1:Nobs]
        dGalldxSigma = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nx, Nx, Nx) for k in 1:Nobs]
        dGalldSigmaSigma = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nx, Nx, Nx, Nx) for k in 1:Nobs]
        dGalldux = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nu, Nx) for k in 1:Nobs]
        dGallduSigma = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nu, Nx, Nx) for k in 1:Nobs]
        dGallduu = [_second_order_zeros(T, derivative_order, Nx, Nx+ny[k]+2*Nw, Nu, Nu) for k in 1:Nobs]

        SigmaGammadPXi = [zeros(T, Nx, Nx+ny[k]+2*Nw, Nx, Nx) for k in 1:Nobs]
        SigmaGammadPXiGamma = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dPXiSigmaGamma = [_second_order_zeros(T, derivative_order, Nx+ny[k]+2*Nw, Nx, Nx, Nx) for k in 1:Nobs]
        GammadPXiSigmaGamma = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        PXidSigmaGammadx = [_second_order_zeros(T, derivative_order, Nx+ny[k]+2*Nw, Nx, Nx) for k in 1:Nobs]
        PXidSigmaGammadu = [_second_order_zeros(T, derivative_order, Nx+ny[k]+2*Nw, Nx, Nu) for k in 1:Nobs]
        PXidSigmaGammadSigma = [zeros(T, Nx+ny[k]+2*Nw, Nx, Nx, Nx) for k in 1:Nobs]

        dGammaPXiSigmaGammax = _second_order_zeros(T, derivative_order, Nx, Nx, Nx)
        dGammaPXiSigmaGammau = _second_order_zeros(T, derivative_order, Nx, Nx, Nu)
        dPXiSigmaGammaGammadx = _second_order_zeros(T, derivative_order, Nx, Nx, Nx)
        dPXiSigmaGammaGammadu = _second_order_zeros(T, derivative_order, Nx, Nx, Nu)

        dPtmpdx_ = zeros(T,Nx,Nx,Nx)
        dPdSigma_ = zeros(T,Nx,Nx,Nx,Nx)
        dPtmpdu_  = zeros(T,Nx,Nx,Nu)

        dPtmpdxx_ = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dPtmpdux_  = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        dPtmpduu_  = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nu)
        dPdxSigma_ = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx,Nx)
        dPdSigmaSigma_ = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx,Nx,Nx)
        dPduSigma_= _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx,Nx)

        dPdx = zeros(T,Nx,Nx,Nx)
        dPdP = zeros(T,Nx,Nx,Nx,Nx)
        dPdu = zeros(T,Nx,Nx,Nu)
        dPdxx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dPdux = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        dPduu = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nu)
        dPdxP = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx,Nx)
        dPduP = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx,Nx)

        # estimation error covariance
        dGamma1dx = zeros(T,Nx, Nx, Nx)
        dGamma1du = zeros(T,Nx, Nx, Nu)
        dGamma2dx = zeros(T,Nx, Nw, Nx)
        dGamma2du = zeros(T,Nx, Nw, Nu)
        dGamma3dx = zeros(T,Nx, Nw, Nx)
        dGamma3du = zeros(T,Nx, Nw, Nu)
        dGamma1dxx = _second_order_zeros(T, derivative_order,Nx, Nx, Nx, Nx)
        dGamma1dux = _second_order_zeros(T, derivative_order,Nx, Nx, Nu, Nx)
        dGamma1duu = _second_order_zeros(T, derivative_order,Nx, Nx, Nu, Nu)
        dGamma2dxx = _second_order_zeros(T, derivative_order,Nx, Nw, Nx, Nx)
        dGamma2dux = _second_order_zeros(T, derivative_order,Nx, Nw, Nu, Nx)
        dGamma2duu = _second_order_zeros(T, derivative_order,Nx, Nw, Nu, Nu)
        dGamma3dxx = _second_order_zeros(T, derivative_order,Nx, Nw, Nx, Nx)
        dGamma3dux = _second_order_zeros(T, derivative_order,Nx, Nw, Nu, Nx)
        dGamma3duu = _second_order_zeros(T, derivative_order,Nx, Nw, Nu, Nu)
        dGamma4dx = [zeros(T,Nx, ny[k], Nx) for k in 1:Nobs]
        dGamma4du = [zeros(T,Nx, ny[k], Nu) for k in 1:Nobs]
        dGamma4dxx = [_second_order_zeros(T, derivative_order,Nx, ny[k], Nx, Nx) for k in 1:Nobs]
        dGamma4dux = [_second_order_zeros(T, derivative_order,Nx, ny[k], Nu, Nx) for k in 1:Nobs]
        dGamma4duu = [_second_order_zeros(T, derivative_order,Nx, ny[k], Nu, Nu) for k in 1:Nobs]
        dU_bar_dx = [zeros(T,Nx, Nx, Nx) for k in 1:Nobs]
        dU_bar_du = [zeros(T,Nx, Nx, Nu) for k in 1:Nobs]
        dU_bar_dxx = [_second_order_zeros(T, derivative_order,Nx, Nx, Nx, Nx) for k in 1:Nobs]
        dU_bar_dux = [_second_order_zeros(T, derivative_order,Nx, Nx, Nu, Nx) for k in 1:Nobs]
        dU_bar_duu = [_second_order_zeros(T, derivative_order,Nx, Nx, Nu, Nu) for k in 1:Nobs]

        dGdx = zeros(T,Nx, 2*Nw, Nx)
        dGdu = zeros(T,Nx, 2*Nw, Nu)
        dGdxx = _second_order_zeros(T, derivative_order,Nx, 2*Nw, Nx, Nx)
        dGdux = _second_order_zeros(T, derivative_order,Nx, 2*Nw, Nu, Nx)
        dGduu = _second_order_zeros(T, derivative_order,Nx, 2*Nw, Nu, Nu)

        dGammadx = [zeros(T,Nx, Nx+2*Nw+ny[k], Nx) for k in 1:Nobs]
        dGammadu = [zeros(T,Nx, Nx+2*Nw+ny[k], Nu) for k in 1:Nobs]
        dGammadxx = [_second_order_zeros(T, derivative_order,Nx, Nx+2*Nw+ny[k], Nx, Nx) for k in 1:Nobs]
        dGammadux = [_second_order_zeros(T, derivative_order,Nx, Nx+2*Nw+ny[k], Nu, Nx) for k in 1:Nobs]
        dGammaduu = [_second_order_zeros(T, derivative_order,Nx, Nx+2*Nw+ny[k], Nu, Nu) for k in 1:Nobs]

        dSigmadx = zeros(T,Nx, Nx,Nx)
        dSigmadu = zeros(T,Nx, Nx,Nu)
        dSigmadxx = _second_order_zeros(T, derivative_order,Nx, Nx,Nx,Nx)
        dSigmadux = _second_order_zeros(T, derivative_order,Nx, Nx,Nu,Nx)
        dSigmaduu = _second_order_zeros(T, derivative_order,Nx, Nx,Nu,Nu)

        F2xDx = zeros(T,Nx,Nw,Nx)
        F2xDu = zeros(T,Nx,Nw,Nu)
        F2xxDx = _second_order_zeros(T, derivative_order,Nx,Nw,Nx,Nx)
        F2xxDu = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nx)

        # 1st order
        dG1dx = zeros(T,Nx,Nw,Nx)
        dG1du = zeros(T,Nx,Nw,Nu)
        dG2dx = zeros(T,Nx,Nw,Nx)
        dG2du = zeros(T,Nx,Nw,Nu)

        # 2nd order
        dG1dxx = _second_order_zeros(T, derivative_order,Nx,Nw,Nx,Nx)
        dG1dux = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nx)
        dG1duu = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nu)
        dG2dxx = _second_order_zeros(T, derivative_order,Nx,Nw,Nx,Nx)
        dG2dux = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nx)
        dG2duu = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nu)

        DxxSigma = zeros(T,Nx,Nx,Nx)
        DuxSigma = zeros(T,Nx,Nu,Nx)

        # 1st order
        dSigmapredx = zeros(T,Nx,Nx,Nx)
        dSigmapredu = zeros(T,Nx,Nx,Nu)

        dSigmapredxLambda = zeros(T,Nx,Nx,Nx)
        dSigmapreduLambda = zeros(T,Nx,Nx,Nu)

        # 2nd order
        dSigmapredxx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dSigmapredux = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        dSigmapreduu = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nu)
        dLambdadxx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dLambdadux = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        dLambdaduu = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nu)

        dSigmaLambdapredxx = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dSigmaLambdapredux = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        dSigmaLambdapreduu = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nu)

        ## intermediate tensor
        HxDx = [zeros(T, ny[k], Nx) for k in 1:Nobs]
        HxDxx = [zeros(T, ny[k], Nx, Nx) for k in 1:Nobs]
        HxxDx = [zeros(T, ny[k], Nx, Nx) for k in 1:Nobs]
        HxxDxDx = [zeros(T, ny[k], Nx, Nx) for k in 1:Nobs]
        HxDux = [zeros(T, ny[k], Nx, Nu) for k in 1:Nobs]
        HxxDu = [zeros(T, ny[k], Nx, Nu) for k in 1:Nobs]
        HxxDxDu = [zeros(T, ny[k], Nx, Nu) for k in 1:Nobs]
        RxDx = [zeros(T, ny[k], ny[k], Nx) for k in 1:Nobs]
        RxDu = [zeros(T, ny[k], ny[k], Nu) for k in 1:Nobs]

        WinvC = [zeros(T, ny[k], Nx) for k in 1:Nobs]
        WinvRxDx = [zeros(T, ny[k], ny[k], Nx) for k in 1:Nobs]
        WinvRxDu = [zeros(T, ny[k], ny[k], Nu) for k in 1:Nobs]

        # 1st order
        dCdx = [zeros(T, ny[k], Nx, Nx) for k in 1:Nobs]
        dCdu = [zeros(T, ny[k], Nx, Nu) for k in 1:Nobs]
        dHdx = [zeros(T, ny[k], Nx, Nx) for k in 1:Nobs]
        dHdu = [zeros(T, ny[k], Nx, Nu) for k in 1:Nobs]
        dWdx = [zeros(T, ny[k], ny[k], Nx) for k in 1:Nobs]
        dWdu = [zeros(T, ny[k], ny[k], Nu) for k in 1:Nobs]
        dWdxx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx, Nx) for k in 1:Nobs]
        dWdux = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nx) for k in 1:Nobs]
        dWduu = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nu) for k in 1:Nobs]

        ## intermediate tensor
        CWx = [zeros(T, Nx, ny[k], Nx) for k in 1:Nobs]
        CWu = [zeros(T, Nx, ny[k], Nu) for k in 1:Nobs]
        WinvHxDx = [zeros(T, ny[k], Nx) for k in 1:Nobs]
        WinvHxDxF1 = [zeros(T, ny[k], Nw) for k in 1:Nobs]
        HxDxF1 = [zeros(T, ny[k], Nw) for k in 1:Nobs]
        DxF1 = zeros(T, Nx, Nw)
        WinvCHx = [zeros(T, Nx, Nx, Nx) for k in 1:Nobs]
        WinvChx = [zeros(T, Nx, Nx) for k in 1:Nobs]
        Winvhx = [zeros(T, ny[k], Nx) for k in 1:Nobs]
        HxF = [zeros(T, ny[k], Nw) for k in 1:Nobs]
        WinvCHu = [zeros(T, Nx, Nx, Nu) for k in 1:Nobs]
        DxxF1 = zeros(T,Nx,Nw,Nx)
        DuxF1 = zeros(T,Nx,Nu,Nw)
        WinvCHxDx = [zeros(T, Nx, Nx) for k in 1:Nobs]
        FxDx = zeros(T,Nx,Nw,Nx)
        FxDu = zeros(T,Nx,Nw,Nu)
        WinvRsqrt = [zeros(T, ny[k], ny[k]) for k in 1:Nobs]
        WinvCRsqrt_x = [zeros(T, Nx, ny[k], Nx) for k in 1:Nobs]
        WinvhxF = [zeros(T, ny[k], Nw) for k in 1:Nobs]

        WinvHxDxF1x = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nx) for k in 1:Nobs]
        HxxDxx = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nx, Nx) for k in 1:Nobs]
        HxxDux = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nu, Nx) for k in 1:Nobs]
        HxxDuu = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nu, Nu) for k in 1:Nobs]
        dCdxx = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nx, Nx) for k in 1:Nobs]
        dCdux = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nu, Nx) for k in 1:Nobs]
        dCduu = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nu, Nu) for k in 1:Nobs]
        dHdxx = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nx, Nx) for k in 1:Nobs]
        dHdux = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nu, Nx) for k in 1:Nobs]
        dHduu = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nu, Nu) for k in 1:Nobs]

        #intermediate tensors
        WinvRx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx) for k in 1:Nobs]
        WinvRxx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx, Nx) for k in 1:Nobs]
        WinvRxxDx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx, Nx) for k in 1:Nobs]
        WinvRxxDu = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nx) for k in 1:Nobs]
        WinvRxxDxDx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx, Nx) for k in 1:Nobs]
        WinvRxxDuDx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nx) for k in 1:Nobs]
        WinvRxxDuDu = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nu) for k in 1:Nobs]
        WinvRxDxx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx, Nx) for k in 1:Nobs]
        WinvRxDux = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nx) for k in 1:Nobs]
        WinvRxDuu = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nu) for k in 1:Nobs]
        WinvRxDxWinv = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx) for k in 1:Nobs]
        WinvRxDuWinv  = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu) for k in 1:Nobs]

        CxWx = [_second_order_zeros(T, derivative_order, Nx, ny[k], Nx, Nx) for k in 1:Nobs]
        CxWu  = [_second_order_zeros(T, derivative_order, Nx, ny[k], Nu, Nx) for k in 1:Nobs]
        CxWinv = [_second_order_zeros(T, derivative_order, Nx, ny[k], Nx) for k in 1:Nobs]
        CWxx = [_second_order_zeros(T, derivative_order, Nx, ny[k], Nx, Nx) for k in 1:Nobs]
        CuWx = [_second_order_zeros(T, derivative_order, Nx, ny[k], Nu, Nx) for k in 1:Nobs]
        CuWu = [_second_order_zeros(T, derivative_order, Nx, ny[k], Nu, Nu) for k in 1:Nobs]
        CuWinv = [_second_order_zeros(T, derivative_order, Nx, ny[k], Nu) for k in 1:Nobs]
        CWux = [_second_order_zeros(T, derivative_order, Nx, ny[k], Nu, Nx) for k in 1:Nobs]
        CWuu = [_second_order_zeros(T, derivative_order, Nx, ny[k], Nu, Nu) for k in 1:Nobs]

        CxWinvhx = [_second_order_zeros(T, derivative_order, Nx, Nx, Nx) for k in 1:Nobs]
        dHdxDx = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nx) for k in 1:Nobs]
        CuWinvhx = [_second_order_zeros(T, derivative_order, Nx, Nx, Nu) for k in 1:Nobs]
        dHduDx  = [_second_order_zeros(T, derivative_order, ny[k], Nx, Nu) for k in 1:Nobs]

        HxDxF1x = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nx) for k in 1:Nobs]
        HxDxF1u = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nu) for k in 1:Nobs]
        hxDxxF1 = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nx) for k in 1:Nobs]
        WinvCdHdx = [_second_order_zeros(T, derivative_order, Nx, Nx, Nx) for k in 1:Nobs]
        DxF1x = _second_order_zeros(T, derivative_order,Nx,Nw,Nx)
        WinvChxDxx = [_second_order_zeros(T, derivative_order, Nx, Nx, Nx) for k in 1:Nobs]
        dHdxF1 = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nx) for k in 1:Nobs]
        WinvCdHdxx = [_second_order_zeros(T, derivative_order, Nx, Nx, Nx, Nx) for k in 1:Nobs]
        WinvHxDxF1u = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nu) for k in 1:Nobs]
        DxF1u = _second_order_zeros(T, derivative_order,Nx,Nw,Nu)
        dHduF1 = [_second_order_zeros(T, derivative_order, ny[k], Nu, Nw) for k in 1:Nobs]
        WinvCdHdux = [_second_order_zeros(T, derivative_order, Nx, Nx, Nu, Nx) for k in 1:Nobs]
        hxDuxF1 = [_second_order_zeros(T, derivative_order, ny[k], Nu, Nw) for k in 1:Nobs]
        WinvChxDux = [_second_order_zeros(T, derivative_order, Nx, Nu, Nx) for k in 1:Nobs]
        WinvCdHdu = [_second_order_zeros(T, derivative_order, Nx, Nx, Nu) for k in 1:Nobs]
        WinvCdHduu = [_second_order_zeros(T, derivative_order, Nx, Nx, Nu, Nu) for k in 1:Nobs]

        dHdxF = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nx) for k in 1:Nobs]
        HxFxDx = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nx) for k in 1:Nobs]
        FxxDx = _second_order_zeros(T, derivative_order,Nx,Nw,Nx,Nx)
        FxxDxDx = _second_order_zeros(T, derivative_order,Nx,Nw,Nx,Nx)
        FxDxx= _second_order_zeros(T, derivative_order,Nx,Nw,Nx,Nx)
        CWxHx = [_second_order_zeros(T, derivative_order, Nx, Nx, Nx) for k in 1:Nobs]
        dHduF = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nu) for k in 1:Nobs]  # Fixed dimension
        FxxDu = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nx)
        FxxDuDx = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nx)
        FxDux = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nx)
        HxFxDu = [_second_order_zeros(T, derivative_order, ny[k], Nw, Nu) for k in 1:Nobs]
        FxxDuDu = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nu)
        FxDuu = _second_order_zeros(T, derivative_order,Nx,Nw,Nu,Nu)

        Rsqrt_x = [zeros(T, ny[k], ny[k], Nx) for k in 1:Nobs]
        Rsqrt_xx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx, Nx) for k in 1:Nobs]
        Rsqrt_xDx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx) for k in 1:Nobs]
        Rsqrt_xDu = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu) for k in 1:Nobs]
        Rsqrt_xxDx = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx, Nx) for k in 1:Nobs]
        Rsqrt_xxDu = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nx) for k in 1:Nobs]
        Rsqrt_xxDxDx  = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nx, Nx) for k in 1:Nobs]
        Rsqrt_xxDuDx  = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nx) for k in 1:Nobs]
        Rsqrt_xxDuDu  = [_second_order_zeros(T, derivative_order, ny[k], ny[k], Nu, Nu) for k in 1:Nobs]

        #intermediate tensors
        dLambdadxSigmanext = zeros(T,Nx,Nx,Nx)
        dLambdaduSigmanext = zeros(T,Nx,Nx,Nu)
        dLambdadxSigmanext_tmp = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        dLambdaduSigmanext_tmp = _second_order_zeros(T, derivative_order,Nx,Nx,Nu)
        dLambdadSigmaSigmanext = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dLambdadxSigmanextdLambdadxSigmanext = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dLambdaduSigmanextdLambdadxSigmanext = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        dLambdaduSigmanextdLambdaduSigmanext = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nu)
        dLambdadxxSigmanext = _second_order_zeros(T, derivative_order,Nx,Nx,Nx,Nx)
        dLambdaduxSigmanext = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nx)
        dLambdaduuSigmanext = _second_order_zeros(T, derivative_order,Nx,Nx,Nu,Nu)

        Sigma = zeros(T,Nx,Nx)
        P = zeros(T,Nx,Nx)
        K = zeros(T,Nu,Nx)
        dGdx_tmp = _second_order_zeros(T, derivative_order,Nx, 2*Nw, Nx)
        dGdu_tmp = _second_order_zeros(T, derivative_order,Nx, 2*Nw, Nu)

        Winv = [zeros(T, ny[k], ny[k]) for k in 1:Nobs]
        Rsqrt = [zeros(T, ny[k], ny[k]) for k in 1:Nobs]

        results_cache_i = FullCovarianceDerivativeResults{T}(Nx,Nu,Nw,Nobs; derivative_order)
        results_cache_c = FullCovarianceDerivativeResults{T}(Nx,Nu,Nw,Nobs; derivative_order)

        dxdxx_tmp = _second_order_zeros(T, derivative_order,Nx,Nx,Nx)
        dxdux_tmp = _second_order_zeros(T, derivative_order,Nx,Nu,Nx)
        dSigmadxx_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nx,Nx)
        dSigmadux_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nu,Nx)
        dSigmadxSigma_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nx,Nx^2)
        dSigmadSigmaSigma_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nx^2,Nx^2)
        dSigmaduSigma_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nu,Nx^2)
        dPdxx_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nx,Nx)
        dPdux_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nu,Nx)
        dPdxSigma_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nx,Nx^2)
        dPdSigmaSigma_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nx^2,Nx^2)
        dPduSigma_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nu,Nx^2)
        dPdxP_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nx,Nx^2)
        dPduP_tmp = _covariance_result_zeros(T, derivative_order,Nx^2,Nu,Nx^2)

        new{T}(dP, PS, SdP, Sx, Su, PSx, PSu, dPdK, dPdKP, dPdKx, dPdKu, dPdKK,
        DuP, Dudelta, Sdelta,
        dPtmpdx, dPdSigma, dPtmpdu, dPtmpdxx, dPtmpdux, dPtmpduu, dPdxSigma, dPdSigmaSigma, dPduSigma,
        LambdaDx, SigmanLambdaDx, DxLambda, DxLambdaSigman, dLambdadx, dLambdadu, dLambdapostdx, dLambdapostdu, dSigmadSigma, dLambdadSigma, dSigmadSigmaLambdaDx, dLambdadSigmaDx, dSigmadxLambdaDx, dLambdadxDx, LambdaDxx, dSigmaduLambdaDx, dLambdaduDx,
        LambdaDux, SigmandLambdadSigmaDx, SigmandLambdadxDx, SigmanLambdaDxx, SigmandLambdaduDx, SigmanLambdaDux,
        DxxLambda, DuxLambda, DxxLambdaSigman, DuxLambdaSigman, DxdLambdadx, DxdLambdadu, DxdLambdadSigma, DxdLambdadxSigman, DxdLambdaduSigman, DxdLambdadSigmaSigman, DxLambdadSigmadx, DxLambdadSigmadu, DxLambdadSigmadSigma,
        dSigmadSigmaSigma, dSigmadxSigma, dSigmaduSigma,
        SigmaGamma, PXiSigmaGamma, GammaPXi, GammaPXiSigmaGamma, dPXi,
        dSigmaGammadx, dSigmaGammadSigma, dSigmaGammadu, dSigmaGammadxx, dSigmaGammadxSigma, dSigmaGammadSigmaSigma, dSigmaGammadux, dSigmaGammaduSigma, dSigmaGammaduu,
        dGalldx, dGalldSigma, dGalldu, dGalldxx, dGalldxSigma, dGalldSigmaSigma, dGalldux, dGallduSigma, dGallduu,
        SigmaGammadPXi, SigmaGammadPXiGamma, dPXiSigmaGamma, GammadPXiSigmaGamma, PXidSigmaGammadx, PXidSigmaGammadu, PXidSigmaGammadSigma, dGammaPXiSigmaGammax, dGammaPXiSigmaGammau, dPXiSigmaGammaGammadx, dPXiSigmaGammaGammadu,
        dPtmpdx_, dPdSigma_, dPtmpdu_, dPtmpdxx_, dPtmpdux_, dPtmpduu_, dPdxSigma_, dPdSigmaSigma_, dPduSigma_,
        dPdx, dPdP, dPdu, dPdxx, dPdux, dPduu, dPdxP, dPduP,
        dGamma1dx, dGamma1du, dGamma2dx, dGamma2du, dGamma3dx, dGamma3du, dGamma1dxx, dGamma1dux, dGamma1duu, dGamma2dxx, dGamma2dux, dGamma2duu, dGamma3dxx, dGamma3dux, dGamma3duu,
        dGamma4dx, dGamma4du, dGamma4dxx, dGamma4dux, dGamma4duu, dU_bar_dx, dU_bar_du, dU_bar_dxx, dU_bar_dux, dU_bar_duu,
        dGdx, dGdu, dGdxx, dGdux, dGduu,
        dGammadx, dGammadu, dGammadxx, dGammadux, dGammaduu,
        dSigmadx, dSigmadu, dSigmadxx, dSigmadux, dSigmaduu,
        F2xDx, F2xDu, F2xxDx, F2xxDu, dG1dx, dG1du, dG2dx, dG2du, dG1dxx, dG1dux, dG1duu, dG2dxx, dG2dux, dG2duu,
        DxxSigma, DuxSigma, dSigmapredx, dSigmapredu, dSigmapredxLambda, dSigmapreduLambda, dSigmapredxx, dSigmapredux, dSigmapreduu, dLambdadxx, dLambdadux, dLambdaduu, dSigmaLambdapredxx, dSigmaLambdapredux, dSigmaLambdapreduu,
        HxDx, HxDxx, HxxDx, HxxDxDx, HxDux, HxxDu, HxxDxDu, RxDx, RxDu,
        WinvC, WinvRxDx, WinvRxDu,
        dCdx, dCdu, dHdx, dHdu, dWdx, dWdu, dWdxx, dWdux, dWduu,
        CWx, CWu, WinvHxDx, WinvHxDxF1, HxDxF1, DxF1, WinvCHx, WinvChx, Winvhx, HxF, WinvCHu, DxxF1, DuxF1,
        WinvCHxDx, FxDx, FxDu, WinvRsqrt, WinvCRsqrt_x, WinvhxF,
        WinvHxDxF1x,
        HxxDxx, HxxDux, HxxDuu,
        dCdxx, dCdux, dCduu, dHdxx, dHdux, dHduu,
        WinvRx, WinvRxx, WinvRxxDx, WinvRxxDu, WinvRxxDxDx, WinvRxxDuDx, WinvRxxDuDu,
        WinvRxDxx, WinvRxDux, WinvRxDuu, WinvRxDxWinv, WinvRxDuWinv,
        CxWx, CxWu, CxWinv, CWxx, CuWx, CuWu, CuWinv, CWux, CWuu,
        CxWinvhx, dHdxDx, CuWinvhx, dHduDx,
        dHdxF1, HxDxF1x, HxDxF1u, hxDxxF1, WinvCdHdx, DxF1x,
        WinvChxDxx, WinvCdHdxx, WinvHxDxF1u, DxF1u, dHduF1,
        WinvCdHdux, hxDuxF1, WinvChxDux, WinvCdHdu, WinvCdHduu,
        dHdxF, HxFxDx, FxxDx, FxxDxDx, FxDxx, CWxHx, dHduF,
        FxxDu, FxxDuDx, FxDux, HxFxDu, FxxDuDu, FxDuu,
        Rsqrt_x, Rsqrt_xx, Rsqrt_xDx, Rsqrt_xDu, Rsqrt_xxDx, Rsqrt_xxDu, Rsqrt_xxDxDx, Rsqrt_xxDuDx, Rsqrt_xxDuDu,
        dLambdadxSigmanext, dLambdaduSigmanext, dLambdadxSigmanext_tmp, dLambdaduSigmanext_tmp,
        dLambdadSigmaSigmanext, dLambdadxSigmanextdLambdadxSigmanext,
        dLambdaduSigmanextdLambdadxSigmanext, dLambdaduSigmanextdLambdaduSigmanext,
        dLambdadxxSigmanext,
        dLambdaduxSigmanext, dLambdaduuSigmanext,
        Sigma, P, K, dGdx_tmp, dGdu_tmp, Winv, Rsqrt,
        results_cache_i, results_cache_c,
        dxdxx_tmp, dxdux_tmp, dSigmadxx_tmp, dSigmadux_tmp, dSigmadxSigma_tmp, dSigmadSigmaSigma_tmp, dSigmaduSigma_tmp, dPdxx_tmp, dPdux_tmp, dPdxSigma_tmp, dPdSigmaSigma_tmp, dPduSigma_tmp, dPdxP_tmp, dPduP_tmp,
        _Gamma3Workspace{T}[], _FullCovKernelViews{T}())
    end
end

_new_covariance_workspace(pool::CovarianceWorkspacePool{C}) where {C<:FullCovarianceDerivativeCache} =
    C(pool.dimensions..., pool.observation_dimensions; derivative_order=pool.derivative_order)
