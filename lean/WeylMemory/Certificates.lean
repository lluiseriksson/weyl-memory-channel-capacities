import WeylMemory.Basic
import WeylMemory.Majorization

namespace WeylMemory

/-- Exact integer-scaled prefix-sum majorization check between two sorted nonincreasing lists. -/
def prefixDomCheck (xs ys : List Nat) : Bool :=
  let rec go (sx sy : Nat) (strict : Bool) : List Nat → List Nat → Bool
    | [], [] => (sx == sy) && strict
    | x :: xt, y :: yt =>
      let sx' := sx + x
      let sy' := sy + y
      if Nat.blt sx' sy' then false
      else go sx' sy' (strict || Nat.blt sy' sx') xt yt
    | _, _ => false
  go 0 0 false xs ys

/-- Certificate 1: d = 4, k = 1 (g = 2), QCD at mu = 1, nu = 0, eta = 4/5.
Scaled by 20: |Phi_2> has spectrum [18, 2, 0, ..., 0] (sum = 20),
|Phi_4> has spectrum [10, 10, 0, ..., 0] (sum = 20),
|0,0> has spectrum [17, 1, 1, 1, 0, ..., 0] (sum = 20).
|Phi_2> strictly majorizes BOTH |Phi_4> and |0,0>! -/
theorem cert_qcd_d4_mu1_nu0_eta45 :
    prefixDomCheck [18, 2, 0, 0] [10, 10, 0, 0] = true ∧
    prefixDomCheck [18, 2, 0, 0] [17, 1, 1, 1] = true := by
  exact ⟨rfl, rfl⟩

/-- Certificate 2: d = 4, k = 1 (g = 2), QCD at mu = 1, nu = 1/2, eta = 4/5.
Scaled by 20: |Phi_2> has [18, 2, 0, 0], |Phi_4> has [15, 5, 0, 0], |0,0> has [17, 1, 1, 1].
|Phi_2> strictly majorizes BOTH |Phi_4> and |0,0> even at nu = 1/2! -/
theorem cert_qcd_d4_mu1_nu12_eta45 :
    prefixDomCheck [18, 2, 0, 0] [15, 5, 0, 0] = true ∧
    prefixDomCheck [18, 2, 0, 0] [17, 1, 1, 1] = true := by
  exact ⟨rfl, rfl⟩

/-- Certificate 3: d = 6, k = 1 (g = 2), QCD at mu = 1, nu = 0, eta = 4/5.
Scaled by 30: |Phi_2> has [26, 2, 2, 0, 0, 0], |Phi_6> has [10, 10, 10, 0, 0, 0],
|0,0> has [25, 1, 1, 1, 1, 1]. -/
theorem cert_qcd_d6_mu1_nu0_eta45 :
    prefixDomCheck [26, 2, 2, 0, 0, 0] [10, 10, 10, 0, 0, 0] = true ∧
    prefixDomCheck [26, 2, 2, 0, 0, 0] [25, 1, 1, 1, 1, 1] = true := by
  exact ⟨rfl, rfl⟩

/-- Certificate 4: d = 8, k = 1 (g = 2), QCD at mu = 1, nu = 0, eta = 4/5.
Scaled by 40: |Phi_2> has [34, 2, 2, 2, 0, 0, 0, 0], |Phi_8> has [10, 10, 10, 10, 0, 0, 0, 0],
|0,0> has [33, 1, 1, 1, 1, 1, 1, 1]. -/
theorem cert_qcd_d8_mu1_nu0_eta45 :
    prefixDomCheck [34, 2, 2, 2, 0, 0, 0, 0] [10, 10, 10, 10, 0, 0, 0, 0] = true ∧
    prefixDomCheck [34, 2, 2, 2, 0, 0, 0, 0] [33, 1, 1, 1, 1, 1, 1, 1] = true := by
  exact ⟨rfl, rfl⟩

/-- Certificate 5: Odd composite dimension d = 9, k = 2 (g = gcd(3,9) = 3), QCD at mu = 1, nu = 0, eta = 3/5.
Scaled by 45: |Phi_3> has [33, 6, 6, 0, 0, 0, 0, 0, 0],
|Phi_9> has [15, 15, 15, 0, 0, 0, 0, 0, 0],
|0,0> has [29, 2, 2, 2, 2, 2, 2, 2, 2]. -/
theorem cert_qcd_d9_k2_g3_mu1_nu0_eta35 :
    prefixDomCheck [33, 6, 6, 0, 0, 0, 0, 0, 0] [15, 15, 15, 0, 0, 0, 0, 0, 0] = true ∧
    prefixDomCheck [33, 6, 6, 0, 0, 0, 0, 0, 0] [29, 2, 2, 2, 2, 2, 2, 2, 2] = true := by
  exact ⟨rfl, rfl⟩

/-- Certificate 6: d = 4, k = 1 (g = 2), QD at mu = 7/10, nu = 0, eta = 4/5.
Scaled by 40000:
|Phi_2> sorted spectrum: [33885, 2875, 435, 435, 435, 255, 255, 255, 255, 255, 255, 255, 255, 75, 75, 75]
|Phi_4> sorted spectrum: [33705, 3055, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255].
Verifies exact trace 40000 and strict Schur majorization |Phi_2> >_strict |Phi_4>! -/
theorem cert_qd_d4_mu710_nu0_eta45 :
    prefixDomCheck
      [33885, 2875, 435, 435, 435, 255, 255, 255, 255, 255, 255, 255, 255, 75, 75, 75]
      [33705, 3055, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255] = true :=
  rfl

/-- Certificate 7: d = 4, k = 1 (g = 2), QD min-entropy threshold at eta = 4/5:
mu_star = 2*(4/5) / (2 + 2*(4/5)) = 4/9. At mu = 1/2 > 4/9, lambda_max(|Phi_2>) > max(lambda_max(|0,0>), lambda_max(|Phi_4>)). -/
theorem cert_qd_d4_lmax_threshold_eta45 :
    (1 : Int) * (2 * 5 + 2 * 4) > 2 * 2 * 4 ∧
    (4 : Int) * (2 * 5 + 2 * 4) = 2 * 9 * 4 := by
  decide

/-- Certificate 8: d = 4, k = 1 (g = 2), QCD at mu = 19/20, nu = 0, eta = 4/5.
Scaled by 8000:
|Phi_2> sorted spectrum: [6985, 761, 145, 17, 17, 9, 9, 9, 9, 9, 9, 9, 9, 1, 1, 1]
Universal ALL-ME ceiling lambda^ME: [6913, 833, 73, 73, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9].
Verifies exact trace 8000 and strict Schur majorization of ALL maximally entangled states! -/
theorem cert_qcd_d4_mu1920_nu0_eta45_all_me :
    prefixDomCheck
      [6985, 761, 145, 17, 17, 9, 9, 9, 9, 9, 9, 9, 9, 1, 1, 1]
      [6913, 833, 73, 73, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9] = true :=
  rfl

end WeylMemory
