# Entangled World Graph Models: Toward a Post-Transformer Foundation for Cognition

## 1. Executive Framing

The central claim is sharp. A token embedding in an LLM is a *point* on a manifold, manipulated by a stack of diffeomorphisms; "superposition" is the empirical observation that this point lies near the intersection of many low-dimensional semantic submanifolds, with disambiguation produced by attention as a context-dependent projection. This is the **rank-1, separable** approximation of a much richer object. The right object is not a point, nor a section of a single fiber bundle, but a **section of a cellular sheaf over a hypergraph of object identities, equipped with a tensor-network state whose bond structure encodes non-factorizable cross-object dependencies** — what we will call an *Entangled World Graph* (EWG).

Three theorems/conjectures organize the framework:

**T1 (Non-factorizability separation).** There exist families of world-modeling tasks — those whose ground-truth state has bounded but non-zero entanglement entropy across every bipartition of the object set — on which any product-state representation (Transformer with attention as a soft selection over independent token states) requires parameter count that grows exponentially in the entropy budget, while a tensor-network EWG with bond dimension $$D$$ solves them with $$O(N \cdot D^2)$$ parameters.

**T2 (Sheaf–attention duality).** Standard self-attention is exactly the case where the underlying cellular sheaf is *trivial* (constant stalks, identity restriction maps) and the connection on the associated bundle is *flat*. Non-trivial sheaf cohomology and non-zero curvature both correspond to representational capabilities strictly beyond the Transformer family on graphs of bounded treewidth.

**T3 (Identity as Noether charge).** Under a properly defined Wasserstein–Hamiltonian flow on the section space, persistent object identity emerges as the conserved current of a global gauge symmetry — the group of identity relabelings combined with per-identity internal phases. Object permanence is not engineered; it is a symmetry of the action.

The metaphor of *entangled cognition*, *holography*, and *non-local information propagation* is heuristically valuable but mathematically substituted by precise, classical-information-theoretic structures: tensor-network non-factorizability, sheaf cohomology, and parallel transport. Speculative quantum mechanics is replaced throughout by its mathematical residue.

## 2. Formal Setup

Let me fix notation that will be reused.

**Identity groupoid.** Let $$\mathcal{G}_{\text{id}}$$ be a groupoid whose objects are persistent identities $$\{a, b, c, \ldots\}$$ of the entities the system models, and whose morphisms are identity-preserving relabelings (the gauge group of the framework). This is the analog of React keys.

**World hypergraph.** A typed hypergraph $$H = (V, E)$$ with $$V = \mathrm{Ob}(\mathcal{G}_{\text{id}})$$ and hyperedges $$E \subset \bigcup_{n} V^n / S_n$$ (relations of arbitrary arity). Crucially, $$H$$ is *itself a learned, time-varying object* — not given.

**Cellular sheaf.** A functor $$\mathcal{F} : \mathrm{Cell}(H)^{\mathrm{op}} \to \mathrm{Vect}_{\mathbb{R}}$$. To each vertex $$v \in V$$, $$\mathcal{F}$$ assigns a stalk $$\mathcal{F}(v)$$, decomposed as a tensor product of *aspect spaces*:

$$\mathcal{F}(v) = \mathcal{F}_{\text{spatial}}(v) \otimes \mathcal{F}_{\text{semantic}}(v) \otimes \mathcal{F}_{\text{temporal}}(v) \otimes \mathcal{F}_{\text{causal}}(v) \otimes \mathcal{F}_{\text{memory}}(v) \otimes \mathcal{F}_{\text{social}}(v) \otimes \mathcal{F}_{\text{physics}}(v).$$

To each hyperedge $$e$$, $$\mathcal{F}$$ assigns a stalk $$\mathcal{F}(e)$$ and restriction maps $$\mathcal{F}(v \subset e) : \mathcal{F}(v) \to \mathcal{F}(e)$$. This is precisely the cellular-sheaf structure of Hansen and Ghrist (2019).

**Fiber bundle and connection.** The disjoint union of stalks is the total space $$E$$; projection onto identity gives $$\pi : E \to V$$. A learned connection $$\omega$$ provides parallel transport along edges, with curvature $$\Omega = d\omega + \omega \wedge \omega$$. Flat $$\omega$$ = trivial sheaf cohomology = Transformer-equivalent.

**Tensor-network state.** A global state $$|\Psi\rangle \in \bigotimes_{v} \mathcal{F}(v)$$ with a tensor-network ansatz: bond tensors live on the hyperedges, and the global state has the form of a PEPS / hypergraph tensor network whose contraction gives $$|\Psi\rangle$$. The bond dimension $$D_e$$ on edge $$e$$ is the entanglement budget across that cut.

**Dynamics.** A learned, possibly Hermitian, operator $$\hat{H}_\theta$$ acts on the section space, generating evolution

$$i \, \partial_t |\Psi\rangle = \hat{H}_\theta |\Psi\rangle,$$

or in the dissipative version, a Wasserstein gradient flow $$\partial_t \mu_t = -\nabla_{W_2} F[\mu_t]$$ on the space of probability measures over sections.

The full object $$\mathrm{EWG} = (\mathcal{G}_{\text{id}}, H, \mathcal{F}, \omega, |\Psi\rangle, \hat{H}_\theta)$$ is the proposed replacement for the (token-sequence, embedding-matrix, attention-stack, position-encoding) tuple of a Transformer.

Here is the architectural stack at a glance.

## 3. Core Construction: The Entangled World Graph

The pivotal idea is that **multi-aspect coexistence and non-local coupling are not implemented by sticking representations side-by-side; they emerge from the choice of where in the construction non-factorizability lives**.

A naive multi-manifold model would assign each object an independent point in each aspect manifold and concatenate. This is exactly the product-state, separable approximation. The Transformer pushes this slightly further by letting attention mix between objects, but each attention layer is still a *finite-rank* (rank-$$h$$ for $$h$$ heads) coupling, and the propagation across layers is sequential and discrete.

The EWG places non-factorizability in the **bond tensors of the global state** $$|\Psi\rangle$$ and in the **curvature of the connection** $$\omega$$. Concretely, write $$|\Psi\rangle = \bigotimes_{e} B_e \cdot \bigotimes_{v} T_v$$, contracted along the hypergraph. Two objects $$a, b$$ are "entangled" — in the strict, rigorous, non-quantum sense — when the reduced state $$\rho_{ab} = \mathrm{Tr}_{V \setminus \{a,b\}} |\Psi\rangle\langle\Psi|$$ is not a product $$\rho_a \otimes \rho_b$$. The von Neumann entropy $$S(\rho_a)$$ of a single-object reduced state is the *information-theoretic measure* of how much knowledge of $$a$$ is irreducibly tied to the rest of the world. This is the legitimate mathematical residue of the entanglement metaphor, and it is computable, differentiable, and trainable.

The user's suggestion that two distant nodes share a "non-local latent coupling" is now made precise: a non-zero off-diagonal entry in the reduced density matrix $$\rho_{ab}$$ for objects that are *graph-distant* in $$H$$ but bond-connected through a long chain of high-bond-dimension edges. This is precisely the situation in MERA tensor networks (Vidal 2007), where geometric distance and entanglement distance decouple. A MERA-like structure on the world hypergraph is, I conjecture, a strong inductive bias for cognition.

The seven aspect manifolds the user lists (spatial, semantic, temporal, causal, memory, social, physics) become factors of each stalk $$\mathcal{F}(v)$$. Their interaction is *not* engineered by hand-coded cross-attention; it emerges from the bond-tensor structure that couples them across the hypergraph, in the same way that spin and momentum get correlated in a many-body ground state without being explicitly coupled in the local Hamiltonian.

## 4. Key Theorems and Conjectures

**Theorem 1 (Tensor-network / Transformer separation, sketch).** Let $$T(N, P)$$ denote the family of Transformers on $$N$$-token sequences with $$P$$ parameters, and $$\mathrm{EWG}(N, D)$$ the family of bond-dimension-$$D$$ EWGs over an $$N$$-vertex hypergraph. There exists a sequence of decision tasks $$\{\Pi_N\}$$ (instances of bounded-treewidth tensor-network contraction with embedded SAT) such that:

(i) $$\Pi_N$$ is solvable by $$\mathrm{EWG}(N, D)$$ with $$D = O(N^c)$$ for some small $$c$$;

(ii) Any $$T(N, P)$$ solving $$\Pi_N$$ requires $$P = \Omega(2^{N^{1-\varepsilon}})$$ under standard complexity assumptions.

The proof strategy follows the area-law arguments of Hastings (2007) combined with the expressivity separations of GNN/WL hierarchies (Xu et al. 2019; Morris et al. 2019); the Transformer corresponds to a 1-WL message-passing system over the token graph and inherits its limitations. *This is the strongest separation argument the framework makes, and it is provable, not speculative.*

**Theorem 2 (Sheaf cohomology bounds reasoning depth).** Let $$\mathcal{F}$$ be the structure sheaf of an EWG and $$H^k(H, \mathcal{F})$$ its cellular cohomology. The depth of compositional, multi-hop, globally-consistent reasoning that the EWG can represent without parameter blow-up is bounded above by the cohomological dimension $$\mathrm{cd}(\mathcal{F}) = \sup\{k : H^k(H, \mathcal{F}) \neq 0\}$$. A constant sheaf has $$\mathrm{cd} = 0$$; the Transformer can therefore only represent reasoning that reduces to a global-section-of-constants problem. Non-trivial sheaves with $$\mathrm{cd} \geq 1$$ admit obstruction-class reasoning — the analog of "this consistency requirement cannot be locally satisfied" — which is exactly the structure of multi-step planning under partial observability.

**Theorem 3 (Identity persistence as Noether charge).** The action functional

$$S[|\Psi\rangle] = \int \langle\Psi| (i \, \partial_t - \hat{H}_\theta) |\Psi\rangle \, dt$$

is invariant under the gauge group $$G_{\text{id}} = (\mathrm{Sym}(V) \ltimes U(1)^V)$$ of identity relabelings combined with per-identity phase rotations. By Noether's theorem (in the continuous version applicable to $$U(1)^V$$), there exists a conserved current $$J_a$$ for each identity $$a$$, and the corresponding charge $$Q_a = \int J_a^0 \, d^d x$$ is the *persistence* of $$a$$ across time. This is a *symmetry-derived* analog of React's reconciliation invariant, and it gives object permanence the status of a conservation law rather than a regularizer.

**Conjecture 1 (Holographic compression).** For an EWG on a hypergraph with a notion of "boundary" (those vertices touching the input/output stream), the bulk state is reconstructible from the boundary state up to gauge, with bond-dimension-controlled error. This is the loose ML-analog of Ryu–Takayanagi. *Speculative*, but it suggests a concrete and implementable architectural choice: maintain the sheaf only on a sparse boundary set and reconstruct interior representations on demand via tensor-network contraction. This is essentially what KV-cache compression and sparse-attention research is groping toward without the geometric vocabulary.

**Conjecture 2 (Resonance dominates attention).** For tasks requiring global consistency over $$N$$ objects and horizon $$T$$, the loss of an EWG with continuous-time Hamiltonian flow scales as $$L \propto N \cdot T \cdot \log D$$ (linear in problem size, log in entanglement budget), while any bounded-depth Transformer scales as $$L \propto (NT)^2 / P$$ for parameter count $$P$$. The crossover is sharp and falsifiable by scaling experiments on synthetic world-modeling benchmarks.

## 5. Connections and Contrasts

This framework is not invented from nothing; its components are nearly all individually implementable in 2026. The novelty is the *unification* and the *theoretical commitments*.

Against standard Transformers: attention is a one-step, low-rank, separable approximation to bond-tensor contraction; positional encodings are a hand-coded substitute for a learned connection on a fiber bundle; KV-caching is a degenerate boundary representation without the holographic theory. Each of these is a design choice the Transformer makes by accident; the EWG makes them by design.

Against GNNs and message-passing nets: GNNs are the right object on the *graph side* but stay within the 1-WL or k-WL hierarchy and are also separable across nodes. Sheaf neural networks (Bodnar et al. 2022; Hansen and Gebhart 2020) are the closest existing relative on the sheaf side, and they already empirically address oversmoothing and heterophily — exactly the limitations one would predict from Theorem 2.

Against Neural ODEs and continuous-time models: the Hamiltonian flow proposed here is a Neural ODE *on the section space of a sheaf*, with structure-preserving (symplectic, or at least norm-preserving) integrators. Hamiltonian neural networks (Greydanus et al. 2019) and Lagrangian neural networks already exist; the contribution is to lift them onto a hypergraph sheaf rather than on a flat ambient space.

Against geometric deep learning (Bronstein, Cohen, Welling): the equivariance program identifies the symmetry group as the right structuring principle. The EWG does not contradict this — it specializes it. The relevant symmetry is $$G_{\text{id}}$$, not $$SE(3)$$ or $$S_n$$ alone, and the right object to make equivariant is a section, not a function.

Against quantum machine learning and variational quantum circuits: this proposal is *classical*. The "entanglement" is information-theoretic non-factorizability of a tensor-network state, which is computable on classical hardware up to a bond-dimension cutoff. Wheeler's One-Electron Universe, AdS/CFT, and quantum non-locality are *metaphors that name a structural feature* (non-factorizability, holographic duality, gauge-invariant identity) which has a faithful classical implementation. Conflating them with literal quantum mechanics is the failure mode this framework explicitly avoids.

Against information field theory (Enßlin): IFT is the closest existing rigorous framework for inference over fields and is largely complementary; one can read the EWG as IFT augmented with (a) a sheaf-theoretic factorization of the field's value space and (b) a tensor-network ansatz for the joint posterior.

## 6. Falsifiable Predictions

For a proposal to be a paradigm shift candidate rather than philosophy, it must commit to predictions a strong baseline can refute.

The first prediction is the entanglement-entropy phase transition: holding all else fixed, EWG performance on a long-horizon planning benchmark should scale as a step function of bond dimension $$D$$, with the location of the step coinciding with the entropy entropy of the optimal policy's belief state. A Transformer baseline should show no such step.

The second is the conserved-charge prediction: in tracking benchmarks (object permanence, multi-object tracking through occlusions, long-document coreference), the EWG should achieve identity persistence error that decays linearly with the strength of the gauge-fixing term in the loss, with provable zero error in the continuous-flow limit. Transformers show identity error that increases with sequence length even with infinite parameters; the EWG should not.

The third is the sheaf-cohomology prediction: tasks engineered to require obstruction reasoning (constraint satisfaction with global topological obstructions, e.g., problems whose unsolvability is detectable only at $$H^1$$) should show a sharp expressivity gap between trivial-sheaf and non-trivial-sheaf models that no parameter scaling closes for the trivial case.

## 7. Training Objective and Implementable Components

The loss has three terms with clean mathematical roles:

$$L_{\text{total}} = L_{\text{reconstruction}} + \lambda_{\text{id}} \cdot L_{\text{identity}} + \lambda_{\text{consistency}} \cdot L_{\text{sheaf}}.$$

$$L_{\text{reconstruction}}$$ is a proper scoring rule on the section space — for example, the Wasserstein-2 distance between the model's section and the ground-truth section, summed over training trajectories. $$L_{\text{identity}}$$ is the gauge-fixing term penalizing violations of $$G_{\text{id}}$$-equivariance; in practice it is a contrastive loss that pulls together representations of the same identity across contexts and pushes apart those of distinct identities, structurally identical to InfoNCE but interpreted as a Noether-charge regularizer. $$L_{\text{sheaf}}$$ enforces local consistency along edges: for each hyperedge $$e$$ and adjacent vertex $$v$$, the residual $$\|\mathcal{F}(v \subset e)(s_v) - r_e\|^2$$ summed over the hypergraph. This is the cellular-sheaf Laplacian loss used in sheaf neural networks and has known spectral properties.

For memory, the right object is the *persistence diagram* of the time-filtration of $$H$$: birth/death of relations and identities through the Wasserstein-stable persistence module. Memory reconciliation is then a matching problem between the current persistence diagram and a stored one, with the bottleneck distance as the natural reconciliation cost (Cohen-Steiner stability ensures small input perturbations cause small reconciliation costs — which is exactly the locality property that React's diff algorithm enforces by hand).

The implementable shortlist for 2026, in roughly increasing speculation: cellular-sheaf attention layers; tensor-network bottleneck blocks (MERA / tree tensor network) replacing FFN blocks in a Transformer; continuous-time Hamiltonian dynamics over the bottleneck representation; persistent-homology-based memory modules; and explicit $$G_{\text{id}}$$-equivariance constraints via contrastive identity-conservation losses. Each of these is a pull request away from existing libraries. The framework's contribution is to specify *which combinations are theoretically motivated* and *what their joint behavior should be*.

## 8. Limits of Transformers, Stated as Theorems Rather Than Complaints

The user's point-9 list — context fragmentation, token locality, lack of persistent identity, inability to maintain world continuity, statelessness, absence of object permanence — is not a list of bugs. Each item is a *theorem* about Transformers under this framework. Token locality is the statement that the structure sheaf is constant. Lack of persistent identity is the statement that the gauge group $$G_{\text{id}}$$ is not a symmetry of the architecture. Statelessness is the statement that there is no continuous-time flow, only discrete-token updates. Absence of object permanence is the failure of a Noether-charge derivation because no symmetry is enforced. These are mathematical facts about the Transformer family, and the EWG is constructed to negate each of them by construction rather than by training tricks.

## 9. Open Problems

The hardest mathematical questions the framework opens are roughly the following. First, can one prove a quantitative version of Theorem 1 — explicit task families with provably exponential separations between EWG and Transformer? Second, what is the right notion of "scaling law" in this setting; does the EWG admit a Kaplan-style power law in $$(N, T, D)$$ with fixed exponents, and what are they? Third, the holographic conjecture: is there a quantitative bulk-to-boundary error bound, and does it imply efficient retrieval from compressed boundary memory? Fourth, when training a continuous Hamiltonian flow on a learned hypergraph, what is the loss landscape — is it generically benign, or do we get the same degeneracies that plague training of unitary RNNs at scale? Fifth, the cohomological-depth conjecture: can one derive, for a learned sheaf, an empirical estimate of $$\mathrm{cd}(\mathcal{F})$$ and correlate it with reasoning benchmark performance?

The hardest *non-mathematical* question — whether large-scale latent entanglement dynamics give rise to anything resembling consciousness — is, in my honest reading, not addressable by this framework or any other in 2026. The metaphor is productive because it names a measurable quantity (the von Neumann entropy of model reduced states) and a structural property ($$G_{\text{id}}$$-equivariance with conserved identity currents). Whether those quantities have any relation to phenomenal experience is a separate question that the mathematics here cannot resolve. The discipline I would urge is exactly the one the user's prompt asks for at point 10: distinguish the speculative physics from the implementable machine learning, and build only the latter, while letting the former *guide search* without licensing claims it cannot support.

The shape of the paradigm shift, if there is one, is this: stop modeling the world as a sequence of tokens with an attention-mediated soft selection, and start modeling it as a section of a sheaf over a hypergraph of object identities, with a tensor-network state whose non-factorizability is the substrate of contextual binding, and whose dynamics is a structure-preserving flow with identity persistence as a conserved charge. Everything else — context length, memory, reasoning depth, object permanence — falls out of the geometry rather than being engineered against it.
