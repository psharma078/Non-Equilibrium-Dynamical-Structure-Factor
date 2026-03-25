using ITensors, ITensorMPS, Arpack, Plots, HDF5, Random, Statistics
using Observers: observer

function save_mps(fname, psi)
    f = h5open(fname,"w")
        write(f,"psi",psi)
    close(f)
end

function Hamiltonian(N::Int64, th::Float64, U::Float64, V::Float64)

    os = OpSum()
    for j=1:N-1
        os += -th, "Cdagup", j, "Cup", j+1
        os += -th, "Cdagup", j+1, "Cup", j
        os += -th, "Cdagdn", j, "Cdn", j+1
        os += -th, "Cdagdn", j+1, "Cdn", j
    end

    #Hubbard U term
    for i=1:N
        os += U, "Nupdn", i
    end

    #Extended NN interaction
    for k=1:N-1
        os += V, "Ntot", k, "Ntot", k+1
    end

    return os
end

#Floquet term: ac electric field
function Floquet_Ham(H, N::Int64,F::Float64, Ω::Float64, t::Float64)
    Fsin = F * sin(Ω * t)
    for j in 1:N
        H += Fsin * j, "Ntot", j
    end
    return H
end

function ground_state(N::Int64, th::Float64, U::Float64, V::Float64,Nup::Int64,Ndn::Int64)
    sites = siteinds("Electron", N, conserve_qns=true)
    H = MPO(Hamiltonian(N, th, U, V), sites) #before drive

    ntot = Nup+Ndn
    select_sites = sort(randperm(N)[1:ntot])
    state = ["Emp" for n in 1:N]

    for (id, s) in enumerate(select_sites)
            state[s] = isodd(id) ? "Up" : "Dn"
    end

    #state = [isodd(n) ? "Up" : "Dn" for n=1:N]
    @show state
    psi0 = randomMPS(sites,state,linkdims=10)

    @show sum(expect(psi0,"Sz"))
    @show sum(expect(psi0,"Ntot"))

    println("Initial energy : ", inner(psi0',H,psi0))
    nsweeps = 20

    maxdim = [10,20,40,80,80,120,120,200,200,200,200,300,300,300,300,300,500,500,500,500,1000]
    cutoff = [1E-11]
    noise = [1E-4, 1E-5, 1E-6, 1E-6, 1E-7, 1E-7, 1E-8, 1E-8, 1E-8, 0.0, 0.0, 0.0]

    #energy, psi = dmrg(H, psi0; nsweeps, maxdim, cutoff, noise)
    obs = DMRGObserver(; energy_tol=1e-10)
    energy, psi = dmrg(H, psi0; nsweeps, maxdim, cutoff,noise,observer=obs,eigsolve_krylovdim=8)

    Sz = expect(psi,"Sz")
    println("Ground state Sz : ", round.(Sz,digits=5))
    NDocc = expect(psi,"Nupdn")
    println("Ground state Nupdn : ", round.(NDocc,digits=5))

    println()

    GC.gc(true)
    return psi, energy
end

## ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Computing steady state and evolution of energy and doublon
## ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
function steadyState(ψg::MPS, Eg::Float64, th::Float64, U::Float64, V::Float64, F::Float64, Ω::Float64,
                        ttotal::Float64, maxdim_cutoff::Int64)

    sites = siteinds(ψg)
    N = length(sites)
    No = div(N,2) #central site

    #measure ground state correlation
    ninj = correlation_matrix(ψg, "Ntot", "Ntot")
    ntot = expect(ψg,"Ntot")
    Dupdn_o = expect(ψg,"Nupdn")

    #@show ntot
    println()

    #measure ground state correlations
    Ntot = round(Int, sum(ntot))
    fname = "data_steadyState_L$(N)_Ntot$(Ntot)_F$(F)_Omega$(Ω).h5"
    h5write(fname, "ntot_gs", ntot)
    h5write(fname, "ninj_gs", ninj)
    h5write(fname, "doublon_gs", Dupdn_o)
    #h5write(fname, "Eav$(0)", Eg)
    
    ninj = nothing
    ntot = nothing

    #########################################################
    # Evaluating steady state 
    
    psi_t = deepcopy(ψg)
    
    Tperiod = 2*pi/Ω
    ndiv = 8   # change if needed
    tstep = Tperiod/ndiv
    @show tstep
    nsteps = round(Int, ttotal/tstep)
    #Time = [tstep * n for n in 1:nsteps]
    
    Time = Float64[]
    push!(Time, 0.0)
    
    Energy = zeros(Float64, ndiv+1) #including boundaries
    Eavr_t = Float64[]  #with average over pulse period
    push!(Eavr_t, 0)

    Dupdn = zeros(Float64, ndiv+1) #including boundaries
    Davr_t = Float64[] # with average over pulse period
    push!(Davr_t, 0.0)
    
    n = 1
    Energy[n] = Eg #initial energy needed for averaging over the period
    Dupdn[n] = 0.0
    
    Et = Float64[] #without average over pulse period
    Dt = Float64[]
    Tt = Float64[]
    push!(Et, 0.0)
    push!(Dt, 0.0)
    push!(Tt, 0.0)

    os = Hamiltonian(N, th, U, V) #operator sum of time-ind Hamiltonian
    for step in 1:nsteps
        time_val = step * tstep
        Ht = MPO(Floquet_Ham(os, N, F, Ω, time_val), sites) #H(t) = H + Hdrive(t)
        
        numcenter = 1
        #maxDim = maxlinkdim(psi_t)
        #if maxDim < maxdim_cutoff
        #    numcenter = 2
        #end
        
        psi_t = tdvp(
                Ht, -im * tstep, psi_t; time_step=-im * tstep, cutoff=1e-10,
                reverse_step=true, normalize=true,maxdim=maxdim_cutoff,
                nsite = numcenter, updater_backend="exponentiate",outputlevel=1
                )
            
        En_t = real(inner(psi_t',Ht,psi_t))
        Dupdn_t = expect(psi_t, "Nupdn")
        println("t = ", round(time_val,digits=4)," Et = ", round.(En_t, digits=4))
        dobn_t = sum(real.(Dupdn_t)-Dupdn_o)/N
        push!(Et, En_t-Eg)
        push!(Dt, dobn_t)
        push!(Tt, time_val)
        
        if step % ndiv != 0;
            n += 1
            Energy[n] = real(En_t)
            Dupdn[n] = dobn_t
        else 
            Energy[end] = En_t
            println()
            println("t = ", round(time_val,digits=4)," Energy over T : ", round.(Energy, digits=4))
            println()
            Dupdn[end] = dobn_t
            push!(Eavr_t, mean(Energy)-Eg)
            push!(Davr_t, mean(Dupdn))
            print(time_val, " ", mean(Energy)-Eg)
            push!(Time, time_val - Tperiod/2)
            Energy[1] = Energy[end]
            Dupdn[1] = dobn_t
            n = 1
        end
    end
    #save steady state results 
    h5write(fname, "doublon_t", Dt)
    h5write(fname, "E_t", Et)
    h5write(fname, "doublon_avr_t", Davr_t)
    h5write(fname, "E_avr_t", Eavr_t)
    h5write(fname, "time", Tt)
    h5write(fname, "time_avr", Time)
    #save steady state MPS
    Tsteady = nsteps[end] * tstep
    fname_psi = "psiSteady_L$(N)_Omega$(Ω)_F$(F)_time$(Tsteady).h5"
    save_mps(fname_psi,psi_t)
    GC.gc(true)

    return psi_t, Tsteady
end

# measure dynamical structure factor after steady state is achieved
####################################################################
function noneq_dynamical_corr(psi_steady::MPS, tsteady::Float64, th::Float64, U::Float64, V::Float64, F::Float64,
                                Ω::Float64, maxdim_cutoff::Int64, opr1::String, opr2::String)

    sites = siteinds(psi_steady)
    N = length(sites)
    No = div(N,2) #central site

    Ntot_steady = expect(psi_steady, "Ntot")
    Ntot = round(Int, sum(Ntot_steady))
    println()
    println("Ntot ffrom steady state : ", Ntot)
    println()
    
    OiOL = correlation_matrix(psi_steady, opr2, opr1)
    @show OiOL[:,No]
    fname = "data_noneq_Axt_L$(N)_Ntot$(Ntot)_F$(F)_Omega$(Ω).h5"
    h5write(fname, "correlation$(0)", OiOL[:,No])
    h5write(fname, "Ntot$(0)", Ntot_steady)
    
    psi_t =  deepcopy(psi_steady)
    psi_t = apply(op(opr2, sites, No), psi_t)
    
    tstep = 0.2
    tend = 10.0
    nsw = round(Int,tend/tstep)

    Time_spec = Float64[]
    push!(Time_spec, 0.0)
    os = Hamiltonian(N, th, U, V)
    for n in 1:nsw
        time_val = n * tstep
        Ht = MPO(Floquet_Ham(os, N, F, Ω, (time_val-tstep/2)+tsteady), sites) #H(t) = H + Hdrive(t)
        println()
        
        psi_t = tdvp(Ht, -im * tstep, psi_t, time_step=-im * tstep, cutoff=1e-10,
              reverse_step=true, normalize=false, maxdim=maxdim_cutoff,
               nsite = 1, updater_backend="exponentiate",outputlevel=1
              )

        psi_steady = tdvp(Ht, -im * tstep, psi_steady, time_step=-im * tstep, cutoff=1e-9,
              reverse_step=true, normalize=false, maxdim=maxdim_cutoff,
               nsite = 1, updater_backend="exponentiate",outputlevel=1
              )
        
        Ntot_t = expect(psi_steady, "Ntot")

        println("time : ", round(n*tstep,digits=2), " norm(psiSteady and psi_t) : ",norm(psi_steady), " ", norm(psi_t))

        OjOL = @time [inner(psi_steady, apply(op(opr1,sites,k), psi_t)) for k in 1:N]
        #@show round.(OjOL, digits=4)
        
        push!(Time_spec, n*tstep)
        h5write(fname, "correlation$(n)", round.(OjOL, digits=4))
        h5write(fname, "Ntot$(n)", round.(Ntot_t, digits=4))

        OjOL = nothing
        GC.gc(true)
    end
    h5write(fname,"time_spec", Time_spec) 
    println("Calculations completed.")
    return
end

function dyn_corr(N::Int64, th::Float64, U::Float64, V::Float64,Nup::Int64,Ndn::Int64,F::Float64, 
                  Ω::Float64, ttotal::Float64, maxdim_cutoff::Int64, opr1::String, opr2::String)
    psi_g, Eg = ground_state(N, th, U, V, Nup, Ndn)
    psi_steady, T_steady = steadyState(psi_g, Eg, th, U, V, F, Ω, ttotal, maxdim_cutoff)
    #psi_steady, T_steady = psi_g, 0.0 #if you want equilibrium spectral function
    noneq_dynamical_corr(psi_steady, T_steady, th, U, V, F, Ω, maxdim_cutoff, opr1, opr2)
    return 
end

# sys params
N = 16
Nup = 8
Ndn = 8
th = 1.0
U = 8.0
V = -1.0

# Floquet params
Famp = 0.2
Omega = 8.0

# tdvp para
tend = 18.0 #For steady state cals
maxdim_cutoff = 130

@show N, Nup, Ndn
@show th
@show U, V
@show Famp, Omega
@show maxdim_cutoff
println()
op1, op2 = "Ntot", "Ntot"
dyn_corr(N,th,U,V,Nup,Ndn,Famp,Omega,tend,maxdim_cutoff, op1, op2)
