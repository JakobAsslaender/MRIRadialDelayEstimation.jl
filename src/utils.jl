# ── Device transfer helpers ──────────────────────────────────────────────
"""
    to_device(device, x)

Transfer `x` to the given device.  `device` should be a callable such as
`cu` (from CUDA.jl) or `identity` / `cpu` for CPU arrays.
"""
to_device(device, x::AbstractArray) = device(x)
to_device(::typeof(identity), x::AbstractArray) = x
to_device(device, x::Nothing) = nothing
to_device(device, xs::Vector{<:AbstractArray}) = [to_device(device, xi) for xi in xs]

"""
    to_cpu(x)

Collect a (potentially GPU-backed) array to a plain CPU `Array`.
No-op for arrays that are already `Array`.
"""
to_cpu(x::Array) = x
to_cpu(x::AbstractArray) = Array(x)
to_cpu(x::Nothing) = nothing

# ── CG reconstruction ───────────────────────────────────────────────────
"""
    reconstruct_cg(data, trj, img_shape;
        cmaps=(1,), sample_mask=trues(size(trj, 2)),
        Niter_cg=100, verbose=false,
    ) -> x

CG reconstruction from non-Cartesian k-space data.

Builds the Toeplitz-based NFFT normal operator via
`MRISubspaceRecon.NFFTNormalOp` and solves `AᴴA x = Aᴴ data` with
conjugate gradients.

All input arrays (`data`, `trj`, `cmaps`) should already reside on the
desired device (CPU or GPU) before calling this function.  The caller
(e.g. `estimate_delay`) is responsible for device transfers.

# Arguments
- `data`: k-space data, shape `(samples,)` for single coil or
  `(samples, Ncoil)` for multi-coil.
- `trj`: trajectory, shape `(Ndim, samples)` or `(Ndim, samples, 1)`.
  A trailing subspace/time-frame dimension is added automatically.
- `img_shape::NTuple{N,Int}`: reconstruction matrix size.

# Keyword Arguments
- `cmaps`: coil sensitivity maps.  Pass `(1,)` (default) for a single-coil
  reconstruction.  Pass a `Vector`/`Tuple` of arrays (one per coil, each
  of size `img_shape`) for a SENSE-combined multi-coil reconstruction.
- `sample_mask::AbstractVector{Bool}`: which k-space samples to include.
  Default `trues(size(trj, 2))`.
- `Niter_cg::Int`: maximum CG iterations.  Default `100`.
- `verbose::Bool`: print timing info.  Default `false`.

# Returns
- `x::Array{Complex,N}`: reconstructed image of size `(img_shape...)`.
"""
function reconstruct_cg(
    data::AbstractArray{Tc},
    trj::AbstractArray{T},
    img_shape::NTuple{N,<:Integer};
    cmaps=(1,),
    sample_mask::AbstractVector{Bool} = trues(size(trj, 2)),
    Niter_cg::Integer = 100,
    verbose::Bool = false,
) where {T <: Real, Tc <: Complex{T}, N}

    # Add subspace/time-frame dimension for MRISubspaceRecon
    trj = ndims(trj) == 2 ? reshape(trj, size(trj, 1), :, 1) : trj
    sample_mask = reshape(sample_mask, :, 1)
    U_cpu = T.([1.0])
    U = similar(trj, T, size(U_cpu)...)
    copyto!(U, U_cpu)
    Ncoil = length(cmaps)

    data = reshape(data, :, 1, Ncoil)

    AᴴA = NFFTNormalOp(img_shape, trj, U; cmaps, sample_mask, verbose)

    if length(cmaps) == 1
        xbp = calculate_backprojection(data, trj, img_shape;
            U, sample_mask, verbose)
    else
        xbp = calculate_backprojection(data, trj, cmaps;
            U, sample_mask, verbose)
    end


    x = similar(xbp, Tc, size(xbp)...)
    fill!(x, zero(Tc))
    x = vec(x)
    bi = vec(xbp)

    cg!(x, AᴴA, bi; maxiter=Niter_cg, verbose, reltol=0)
    return reshape(x,img_shape...)

end


# ── Linear phase fit ────────────────────────────────────────────────────
"""
    fit_linear_phase(recon_phalf, recon_nhalf; phase_fit=:weighted, threshold=0.5) -> p

Fit the phase difference `angle(recon_phalf / recon_nhalf)` with the linear
model `p[1] + Σ_d p[d+1] * x_d`, where `x_d ∈ [-0.5, 0.5]` spans the grid
along dimension `d`.

# Keyword Arguments
- `phase_fit::Symbol`: fitting method.
  - `:weighted` (default): weighted least squares over all voxels with
    inverse-variance weights `w = |p|²|n|² / (|p|² + |n|²)`, which follow from
    `Var(angle(p/n)) ≈ σ²/2 · (1/|p|² + 1/|n|²)` for i.i.d. complex noise of
    variance `σ²`.  To be robust against phase wrapping, the fit is applied to
    the residual phase after removing an initial estimate obtained from the
    weighted mean phase increment between neighboring voxels.  Has no free
    parameters.
  - `:masked`: unweighted least squares inside a mask obtained by thresholding
    `|p + n|` and morphological opening.
- `threshold::Real`: relative threshold (fraction of the 90th percentile of
  `|p + n|`) for the mask.  Only used with `phase_fit = :masked`.

# Returns
- `p::Vector`: fitted coefficients `[offset, slope_1, …, slope_N]`.
"""
function fit_linear_phase(
    recon_phalf::AbstractArray{<:Complex},
    recon_nhalf::AbstractArray{<:Complex};
    phase_fit::Symbol = :weighted,
    threshold::Real = 0.5,
)
    grid = ndgrid((range(-0.5, 0.5, n) for n in size(recon_phalf))...)

    if phase_fit === :weighted
        # Complex phase difference c = p n̄ / √(|p|² + |n|²), so that |c|² equals
        # the inverse-variance weight.  Normalize first to avoid Float32 underflow.
        s = max(maximum(abs, recon_phalf), maximum(abs, recon_nhalf))
        p = recon_phalf ./ s
        n = recon_nhalf ./ s
        c = @. p * conj(n) / sqrt(max(abs2(p) + abs2(n), floatmin(real(eltype(p)))))
        w = abs2.(c)

        # Wrap-robust initial estimate: the slope is the (weighted) mean phase
        # increment between neighboring voxels, the offset the weighted mean phase
        # after removing the ramp.  Requires a phase increment < π per voxel.
        p0 = zeros(real(eltype(c)), ndims(c) + 1)
        for d in 1:ndims(c)
            nd = size(c, d)
            nd > 1 || continue
            p0[d+1] = angle(sum(selectdim(c, d, 2:nd) .* conj.(selectdim(c, d, 1:nd-1)))) * (nd - 1)
        end
        ramp = sum(p0[d+1] .* grid[d] for d in 1:ndims(c))
        p0[1] = angle(sum(c .* cis.(-ramp)))

        # Weighted least squares on the re-wrapped residual phase:
        # minimize ‖√w ⊙ (A Δp - r)‖²
        r = angle.(c .* cis.(-(p0[1] .+ ramp)))
        sw = vec(sqrt.(w))
        A = hcat(sw, (sw .* vec(g) for g in grid)...)
        return p0 .+ A \ (sw .* vec(r))
    elseif phase_fit === :masked
        pd = angle.(recon_phalf ./ recon_nhalf)
        combined = recon_phalf .+ recon_nhalf
        mask = abs.(combined) .> threshold * quantile(vec(abs.(combined)), 0.9)
        mask = opening(mask, strel_box(mask, r=1))

        A = hcat(ones(eltype(grid[1]), count(mask)), (g[mask] for g in grid)...)
        return A \ pd[mask]
    else
        throw(ArgumentError("`phase_fit` must be `:weighted` or `:masked`, got `:$phase_fit`."))
    end
end


function traj_3D_radial(Nr, theta, phi, delay)
    theta = reshape(theta, :, 1)
    phi   = reshape(phi,   :, 1)
    trj = traj_kooshball(Nr, theta, phi; delay)
    return trj
end

function traj_2D_radial(Nr, phi, _delay)
    phi   = reshape(phi,   :, 1)
    theta = similar(phi)
    theta .= π/2
    trj = traj_kooshball(Nr, theta, phi; delay=[_delay[1],_delay[2], 0])
    return trj[1:2, ntuple(_ -> :, ndims(trj) - 1)...]
end