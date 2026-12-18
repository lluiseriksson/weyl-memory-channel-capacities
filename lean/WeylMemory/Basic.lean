namespace WeylMemory

/-- Exact symplectic radical divisibility: if g divides (k + 1) and g * r = d,
then d divides (k + 1) * (a * r) for every integer shift index a.
This certifies that R_g = {(a*r, b*r)} lies in the projective center of W_{m,n}^{(k)}. -/
theorem symplectic_radical_divisibility (d k g r a : Nat)
    (hdiv : g ∣ k + 1) (hprod : g * r = d) : d ∣ (k + 1) * (a * r) := by
  rcases hdiv with ⟨u, hu⟩
  refine ⟨u * a, ?_⟩
  rw [hu, ← hprod]
  have h1 : g * r * (u * a) = g * u * (a * r) := by
    calc
      g * r * (u * a) = g * (r * (u * a)) := Nat.mul_assoc g r (u * a)
      _ = g * (u * (a * r)) := by
        congr 1
        calc
          r * (u * a) = r * (a * u) := by rw [Nat.mul_comm u a]
          _ = (r * a) * u := (Nat.mul_assoc r a u).symm
          _ = u * (r * a) := Nat.mul_comm (r * a) u
          _ = u * (a * r) := by rw [Nat.mul_comm r a]
      _ = g * u * (a * r) := (Nat.mul_assoc g u (a * r)).symm
  exact h1.symm

/-- Exact phase invariance of the canonical subgroup Bell state |Phi_g> under Z^n x Z^{kn}:
for every d, k, g, r, s, n with g | (k+1) and g*r = d, the phase exponent n*(k+1)*(s*r)
is an exact multiple of d, so omega^{n*(k+1)*(s*r)} = 1 for all s and n. -/
theorem subgroup_bell_phase_invariance (d k g r s n : Nat)
    (hdiv : g ∣ k + 1) (hprod : g * r = d) : d ∣ n * ((k + 1) * (s * r)) := by
  exact Nat.dvd_mul_left_of_dvd (symplectic_radical_divisibility d k g r s hdiv hprod) n

/-- Exact nu-invariance parity identity for KDC (k = 1) in even dimension d = 2*m:
for every n and s, both (1 + 1)*(s*m) and (1 - 1)*(s*m) are multiples of d = 2*m. -/
theorem kdc_even_nu_invariance (m s n : Nat) :
    (2 * m) ∣ n * (2 * (s * m)) := by
  refine ⟨n * s, ?_⟩
  calc
    n * (2 * (s * m)) = (n * 2) * (s * m) := (Nat.mul_assoc n 2 (s * m)).symm
    _ = (2 * n) * (s * m) := by rw [Nat.mul_comm n 2]
    _ = 2 * (n * (s * m)) := Nat.mul_assoc 2 n (s * m)
    _ = 2 * ((n * s) * m) := by rw [Nat.mul_assoc n s m]
    _ = 2 * (m * (n * s)) := by rw [Nat.mul_comm (n * s) m]
    _ = (2 * m) * (n * s) := (Nat.mul_assoc 2 m (n * s)).symm

/-- Key integer packing inequality for Theorem 2 (QCD all-dimension majorization at index j = d):
whenever g >= 2 and r >= 2, the g + (r - 1) leading non-trivial eigenvalues of |Phi_g> fit
inside the top d = g * r eigenvalues: g + r - 1 <= g * r. -/
theorem qcd_eigenvalue_packing (g r : Nat) (hg : 2 ≤ g) (hr : 2 ≤ r) :
    g + r - 1 ≤ g * r := by
  have h1 : 1 ≤ g - 1 := by omega
  have h2 : 1 ≤ r - 1 := by omega
  have hmul : 1 ≤ (g - 1) * (r - 1) := Nat.mul_pos h1 h2
  have hexp : (g - 1) * (r - 1) + g + r = g * r + 1 := by
    have hgr : g * r = (g - 1 + 1) * (r - 1 + 1) := by
      have hg1 : g - 1 + 1 = g := by omega
      have hr1 : r - 1 + 1 = r := by omega
      rw [hg1, hr1]
    rw [hgr]
    have hdist : (g - 1 + 1) * (r - 1 + 1) = (g - 1) * (r - 1) + (g - 1) + (r - 1) + 1 := by
      rw [Nat.add_mul, Nat.mul_add, Nat.mul_add, Nat.one_mul, Nat.mul_one, Nat.one_mul]
      omega
    omega
  omega

/-- Exact multiplicity conservation for the 5-level QD spectrum of |Phi_g>:
1 + (g^2 - 1) + 2*g*(d - g) + (r - 1) + ((d - g)^2 - (r - 1)) = d^2
for every d, g, r with g >= 1, r >= 1, g * r = d. -/
theorem qd_phig_multiplicity_sum (d g r : Nat) (hg : 1 ≤ g) (hr : 1 ≤ r) (hprod : g * r = d) :
    1 + (g * g - 1) + 2 * g * (d - g) + (r - 1) + ((d - g) * (d - g) - (r - 1)) = d * d := by
  have hgd : g ≤ d := by
    calc
      g = g * 1 := (Nat.mul_one g).symm
      _ ≤ g * r := Nat.mul_le_mul_left g hr
      _ = d := hprod
  have hgg : 1 ≤ g * g := Nat.mul_pos hg hg
  have hr_le : r - 1 ≤ (d - g) * (d - g) := by
    by_cases h1 : g = 1
    · subst h1
      have hrd : r = d := by simpa using hprod
      subst hrd
      exact Nat.le_mul_self (r - 1)
    · have hg2 : 2 ≤ g := by omega
      have hdg : r - 1 ≤ d - g := by
        by_cases hr1 : r = 1
        · subst hr1; omega
        · have hpack := qcd_eigenvalue_packing g r hg2 (by omega)
          rw [hprod] at hpack
          omega
      exact Nat.le_trans hdg (Nat.le_mul_self (d - g))
  have hsq : g * g + 2 * (g * (d - g)) + (d - g) * (d - g) = d * d := by
    have hd : d = g + (d - g) := (Nat.add_sub_cancel' hgd).symm
    conv => rhs; rw [hd]
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    have hcomm : (d - g) * g = g * (d - g) := Nat.mul_comm (d - g) g
    rw [hcomm]
    omega
  have hassoc : 2 * g * (d - g) = 2 * (g * (d - g)) := Nat.mul_assoc 2 g (d - g)
  rw [hassoc]
  omega

/-- Exact multiplicity conservation for the 6-level QCD spectrum of |Phi_g>:
1 + (g - 1) + g*(g - 1) + 2*g*(d - g) + (r - 1) + ((d - g)^2 - (r - 1)) = d^2. -/
theorem qcd_phig_multiplicity_sum (d g r : Nat) (hg : 1 ≤ g) (hr : 1 ≤ r) (hprod : g * r = d) :
    1 + (g - 1) + g * (g - 1) + 2 * g * (d - g) + (r - 1) + ((d - g) * (d - g) - (r - 1)) = d * d := by
  have hsub : 1 + (g - 1) + g * (g - 1) = 1 + (g * g - 1) := by
    have h1 : g + g * (g - 1) = g * g := by
      have : g * (g - 1 + 1) = g * g := by
        have hg1 : g - 1 + 1 = g := by omega
        rw [hg1]
      rw [Nat.mul_add, Nat.mul_one] at this
      omega
    have hgg : 1 ≤ g * g := Nat.mul_pos hg hg
    omega
  have hbase := qd_phig_multiplicity_sum d g r hg hr hprod
  omega

/-- Exact multiplicity conservation for the 4-level product spectrum of |0,0>:
1 + (d - 1) + (2*d - 2) + (d - 1)*(d - 2) = d^2 for every d >= 2. -/
theorem prod_multiplicity_sum (d : Nat) (hd : 2 ≤ d) :
    1 + (d - 1) + (2 * d - 2) + (d - 1) * (d - 2) = d * d := by
  have h1 : (d - 1) * (d - 2) + 2 * (d - 1) = (d - 1) * d := by
    have : (d - 1) * (d - 2 + 2) = (d - 1) * d := by
      have : d - 2 + 2 = d := by omega
      rw [this]
    rw [Nat.mul_add] at this
    rw [Nat.mul_comm (d - 1) 2] at this
    exact this
  have h2 : (d - 1) * d + d = d * d := by
    have : (d - 1 + 1) * d = d * d := by
      have : d - 1 + 1 = d := by omega
      rw [this]
    rw [Nat.add_mul, Nat.one_mul] at this
    exact this
  omega

/-- Elementary square nonnegativity in Int without Classical.choice. -/
theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases Int.le_total 0 x with
  | inl h => exact Int.mul_nonneg h h
  | inr h =>
    have hneg : 0 ≤ -x := by omega
    have hsq : (-x) * (-x) = x * x := Int.neg_mul_neg x x
    rw [← hsq]
    exact Int.mul_nonneg hneg hneg

/-- Exact algebraic core of Theorem 4(a)'s 3-line AM-GM upper bound for lambda_max:
for all integers u, t, a, b and alpha >= 0,
2*(u*t + alpha*(a*b)) <= (u^2 + t^2) + alpha*(a^2 + b^2). -/
theorem amgm_lmax_core (u t a b alpha : Int) (halpha : 0 ≤ alpha) :
    2 * (u * t + alpha * (a * b)) ≤ (u * u + t * t) + alpha * (a * a + b * b) := by
  have h1 : 0 ≤ (u - t) * (u - t) := int_sq_nonneg (u - t)
  have h2 : 0 ≤ (a - b) * (a - b) := int_sq_nonneg (a - b)
  have hut : 2 * (u * t) ≤ u * u + t * t := by
    have hexp : (u - t) * (u - t) = u * u + t * t - 2 * (u * t) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm t u]
      omega
    omega
  have hab : 2 * (a * b) ≤ a * a + b * b := by
    have hexp : (a - b) * (a - b) = a * a + b * b - 2 * (a * b) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm b a]
      omega
    omega
  have h3 : alpha * (2 * (a * b)) ≤ alpha * (a * a + b * b) :=
    Int.mul_le_mul_of_nonneg_left hab halpha
  have hcomm : 2 * (alpha * (a * b)) = alpha * (2 * (a * b)) := by
    rw [← Int.mul_assoc, Int.mul_comm 2 alpha, Int.mul_assoc]
  rw [Int.mul_add, hcomm]
  exact Int.add_le_add hut h3

/-- Exact algebraic core of Theorem 4(b)'s orthogonal-projection purity bound:
if eta2 <= alpha2, nu2 <= alpha2, en2 <= alpha2 and pE, pF, pP >= 0, then
p0 + eta2*pE + nu2*pF + en2*pP <= p0 + alpha2*(pE + pF + pP). -/
theorem purity_orthogonal_core (p0 pE pF pP eta2 nu2 en2 alpha2 : Int)
    (hpE : 0 ≤ pE) (hpF : 0 ≤ pF) (hpP : 0 ≤ pP)
    (h1 : eta2 ≤ alpha2) (h2 : nu2 ≤ alpha2) (h3 : en2 ≤ alpha2) :
    p0 + eta2 * pE + nu2 * pF + en2 * pP ≤ p0 + alpha2 * (pE + pF + pP) := by
  have m1 : eta2 * pE ≤ alpha2 * pE := Int.mul_le_mul_of_nonneg_right h1 hpE
  have m2 : nu2 * pF ≤ alpha2 * pF := Int.mul_le_mul_of_nonneg_right h2 hpF
  have m3 : en2 * pP ≤ alpha2 * pP := Int.mul_le_mul_of_nonneg_right h3 hpP
  have hdist : alpha2 * (pE + pF + pP) = alpha2 * pE + alpha2 * pF + alpha2 * pP := by
    rw [Int.mul_add, Int.mul_add]
  rw [hdist]
  omega

/-- Exact algebraic characterization of the d-independent QD min-entropy threshold (Theorem 2):
for g >= 2, mu_num in [0, D], eta_num in [0, E] (cleared denominators D, E > 0),
mu*(g - 1) > (1 - mu)*eta*(2 - 2/g) iff mu*(g + 2*eta) > 2*eta, in integer form. -/
theorem qd_min_entropy_threshold_iff (g D E m e : Int)
    (hg : 2 ≤ g) :
    (g - 1) * (g * E * m - 2 * e * (D - m)) > 0 ↔
    m * (g * E + 2 * e) > 2 * D * e := by
  have hgp : 0 < g - 1 := by omega
  have hid : g * E * m - 2 * e * (D - m) = m * (g * E + 2 * e) - 2 * D * e := by
    rw [Int.mul_sub, Int.mul_add]
    have hc1 : g * E * m = m * (g * E) := Int.mul_comm (g * E) m
    have hc2 : 2 * e * m = m * (2 * e) := Int.mul_comm (2 * e) m
    have hc3 : 2 * e * D = 2 * D * e := by
      rw [Int.mul_assoc, Int.mul_comm e D, ← Int.mul_assoc]
    omega
  rw [hid]
  constructor
  · intro h
    by_cases hle : m * (g * E + 2 * e) ≤ 2 * D * e
    · have hnonpos : m * (g * E + 2 * e) - 2 * D * e ≤ 0 := by omega
      have hprod : (g - 1) * (m * (g * E + 2 * e) - 2 * D * e) ≤ 0 :=
        Int.mul_nonpos_of_nonneg_of_nonpos (by omega) hnonpos
      omega
    · omega
  · intro h
    have hpos : 0 < m * (g * E + 2 * e) - 2 * D * e := by omega
    exact Int.mul_pos hgp hpos

end WeylMemory
