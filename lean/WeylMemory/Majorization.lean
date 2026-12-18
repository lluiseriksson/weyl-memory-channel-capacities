import WeylMemory.Basic

namespace WeylMemory

/-- Flat-Tail Discrete Concavity Lemma (core of Theorem 2's all-dimension majorization proofs):
if a list of increments x_0 >= x_1 >= ... >= x_{n-1} has prefix sum S_r >= T_r and total sum S_N = T_N,
where the comparison sequence has constant increment gamma on [r, N), then S_j >= T_j for every r <= j <= N.
Here formalized via integer-scaled convex combination:
if S_N - S_r <= (N - r) * x_r? More directly, for any nonincreasing function x : Nat -> Int on [r, N),
the average of the first (j - r) terms is >= the average of all (N - r) terms, i.e.,
(N - r) * sum_{i=r}^{j-1} x(i) >= (j - r) * sum_{i=r}^{N-1} x(i). -/
def sumRange (f : Nat → Int) : Nat → Nat → Int
  | _, 0 => 0
  | a, k + 1 => sumRange f a k + f (a + k)

theorem sumRange_add (f : Nat → Int) (a m n : Nat) :
    sumRange f a (m + n) = sumRange f a m + sumRange f (a + m) n := by
  induction n with
  | zero => simp [sumRange]
  | succ k ih =>
    have h1 : m + (k + 1) = (m + k) + 1 := Nat.add_assoc m k 1
    rw [h1, sumRange, sumRange, ih]
    have h2 : a + (m + k) = a + m + k := (Nat.add_assoc a m k).symm
    rw [h2]
    omega

theorem sumRange_le_const (f : Nat → Int) (a n : Nat) (c : Int)
    (h : ∀ i, i < n → f (a + i) ≤ c) :
    sumRange f a n ≤ (n : Int) * c := by
  induction n with
  | zero =>
    change (0 : Int) ≤ (0 : Int) * c
    rw [Int.zero_mul]
    exact Int.le_refl 0
  | succ k ih =>
    rw [sumRange]
    have ih' : sumRange f a k ≤ (k : Int) * c :=
      ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have hk : f (a + k) ≤ c := h k (Nat.lt_succ_self k)
    have hcast : ((k + 1 : Nat) : Int) * c = (k : Int) * c + c := by
      rw [Int.natCast_succ, Int.add_mul, Int.one_mul]
    rw [hcast]
    exact Int.add_le_add ih' hk

theorem sumRange_ge_const (f : Nat → Int) (a n : Nat) (c : Int)
    (h : ∀ i, i < n → c ≤ f (a + i)) :
    (n : Int) * c ≤ sumRange f a n := by
  induction n with
  | zero =>
    change (0 : Int) * c ≤ (0 : Int)
    rw [Int.zero_mul]
    exact Int.le_refl 0
  | succ k ih =>
    rw [sumRange]
    have ih' : (k : Int) * c ≤ sumRange f a k :=
      ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have hk : c ≤ f (a + k) := h k (Nat.lt_succ_self k)
    have hcast : ((k + 1 : Nat) : Int) * c = (k : Int) * c + c := by
      rw [Int.natCast_succ, Int.add_mul, Int.one_mul]
    rw [hcast]
    exact Int.add_le_add ih' hk

/-- Monotone-average inequality for nonincreasing sequences:
if f is nonincreasing on [a, a + m + n), then
n * sum_{i=0}^{m-1} f(a+i) >= m * sum_{i=0}^{n-1} f(a+m+i). -/
theorem nonincreasing_block_avg (f : Nat → Int) (a m n : Nat)
    (hdec : ∀ i j, i ≤ j → j < m + n → f (a + j) ≤ f (a + i)) :
    (m : Int) * sumRange f (a + m) n ≤ (n : Int) * sumRange f a m := by
  cases m with
  | zero =>
    change (0 : Int) * sumRange f (a + 0) n ≤ (n : Int) * 0
    rw [Int.zero_mul, Int.mul_zero]
    exact Int.le_refl 0
  | succ m' =>
    have hpivot_hi : ∀ i, i < m' + 1 → f (a + m') ≤ f (a + i) := by
      intro i hi
      exact hdec i m' (by omega) (by omega)
    have hpivot_lo : ∀ j, j < n → f (a + (m' + 1) + j) ≤ f (a + m') := by
      intro j hj
      have hidx : a + (m' + 1) + j = a + (m' + 1 + j) := Nat.add_assoc a (m' + 1) j
      rw [hidx]
      exact hdec m' (m' + 1 + j) (by omega) (by omega)
    have hge := sumRange_ge_const f a (m' + 1) (f (a + m')) hpivot_hi
    have hle := sumRange_le_const f (a + (m' + 1)) n (f (a + m')) hpivot_lo
    have hn0 : (0 : Int) ≤ (n : Int) := Int.natCast_nonneg n
    have hm0 : (0 : Int) ≤ ((m' + 1 : Nat) : Int) := Int.natCast_nonneg (m' + 1)
    have s1 := Int.mul_le_mul_of_nonneg_left hle hm0
    have s2 := Int.mul_le_mul_of_nonneg_left hge hn0
    have hcomm : ((m' + 1 : Nat) : Int) * ((n : Int) * f (a + m')) =
        (n : Int) * (((m' + 1 : Nat) : Int) * f (a + m')) := by
      rw [← Int.mul_assoc, Int.mul_comm ((m' + 1 : Nat) : Int) (n : Int), Int.mul_assoc]
    exact Int.le_trans s1 (by rw [hcomm]; exact s2)

/-- Flat-Tail Majorization Theorem (all dimensions, arbitrary tail length):
if f is nonincreasing on [r, r + m + n), S_r >= T_r, and S_r + sum_{r}^{r+m+n} f = T_r + (m + n)*gamma,
then S_r + sum_{r}^{r+m} f >= T_r + m*gamma. -/
theorem flat_tail_majorization (f : Nat → Int) (r m n : Nat) (Sr Tr gamma : Int)
    (hdec : ∀ i j, i ≤ j → j < m + n → f (r + j) ≤ f (r + i))
    (hend_lo : Tr ≤ Sr)
    (htot : Sr + sumRange f r (m + n) = Tr + ((m + n : Nat) : Int) * gamma) :
    Tr + (m : Int) * gamma ≤ Sr + sumRange f r m := by
  have hsplit := sumRange_add f r m n
  have hblk := nonincreasing_block_avg f r m n hdec
  have hm0 : (0 : Int) ≤ (m : Int) := Int.natCast_nonneg m
  have hn0 : (0 : Int) ≤ (n : Int) := Int.natCast_nonneg n
  -- Multiply desired inequality by (m + n):
  -- If m + n = 0, then m = 0 and it is hend_lo.
  by_cases hmn : m + n = 0
  · have hm : m = 0 := by omega
    subst hm
    change Tr + (0 : Int) * gamma ≤ Sr + 0
    rw [Int.zero_mul, Int.add_zero, Int.add_zero]
    exact hend_lo
  · have hpos : (0 : Int) < ((m + n : Nat) : Int) := by omega
    -- Show (m + n) * (Tr + m*gamma) <= (m + n) * (Sr + sumRange f r m)
    have hkey : ((m + n : Nat) : Int) * (Tr + (m : Int) * gamma) ≤
        ((m + n : Nat) : Int) * (Sr + sumRange f r m) := by
      have hcast : ((m + n : Nat) : Int) = (m : Int) + (n : Int) := by omega
      have h1 : (m : Int) * ((Sr + sumRange f r m) + sumRange f (r + m) n) =
          (m : Int) * (Tr + ((m + n : Nat) : Int) * gamma) := by
        rw [Int.add_assoc, ← hsplit, htot]
      have h2 : (n : Int) * Tr ≤ (n : Int) * Sr :=
        Int.mul_le_mul_of_nonneg_left hend_lo hn0
      -- Expand:
      -- (m+n)*(Sr + Sm) = m*Sr + m*Sm + n*Sr + n*Sm
      -- >= m*Sr + m*Sm + n*Tr + m*Sn  (using n*Sr >= n*Tr and n*Sm >= m*Sn)
      -- = m*(Sr + Sm + Sn) + n*Tr
      -- = m*(Tr + (m+n)*gamma) + n*Tr
      -- = (m+n)*Tr + (m+n)*m*gamma = (m+n)*(Tr + m*gamma)!
      have hlhs : ((m + n : Nat) : Int) * (Tr + (m : Int) * gamma) =
          (m : Int) * (Tr + ((m + n : Nat) : Int) * gamma) + (n : Int) * Tr := by
        rw [Int.mul_add, Int.mul_add, hcast, Int.add_mul]
        have hc : ((m : Int) + (n : Int)) * ((m : Int) * gamma) =
            (m : Int) * (((m : Int) + (n : Int)) * gamma) := by
          rw [← Int.mul_assoc, Int.mul_comm ((m : Int) + (n : Int)) (m : Int), Int.mul_assoc]
        omega
      have hrhs : ((m + n : Nat) : Int) * (Sr + sumRange f r m) =
          (m : Int) * (Sr + sumRange f r m) + (n : Int) * Sr + (n : Int) * sumRange f r m := by
        rw [hcast, Int.add_mul, Int.mul_add (n : Int) Sr (sumRange f r m)]
        omega
      rw [hlhs, hrhs, ← h1]
      rw [Int.mul_add]
      omega
    by_cases hok : Tr + (m : Int) * gamma ≤ Sr + sumRange f r m
    · exact hok
    · have hneg : Sr + sumRange f r m < Tr + (m : Int) * gamma := by omega
      have hstrict : ((m + n : Nat) : Int) * (Sr + sumRange f r m) <
          ((m + n : Nat) : Int) * (Tr + (m : Int) * gamma) :=
        Int.mul_lt_mul_of_pos_left hneg hpos
      omega

/-- All-dimension QD prefix dominance (j in 1..r) for Theorem 2:
for all d, g, r, j with g >= 2, r >= 2, g * r = d, 1 <= j <= r, and c > 0 (integer-scaled),
(2 * r) * c >= (2 * j) * c, with strict inequality at j = 1. -/
theorem qd_prefix_dominance_all_dim (g r j : Nat) (hg : 1 ≤ g) (hr : 2 ≤ r) (hj : j ≤ r) :
    2 * j * g ≤ 2 * (g * r) ∧ (j = 1 → 2 * j * g < 2 * (g * r)) := by
  constructor
  · have h1 : 2 * j ≤ 2 * r := by omega
    have h2 : (2 * j) * g ≤ (2 * r) * g := Nat.mul_le_mul_right g h1
    have hcomm : (2 * r) * g = 2 * (g * r) := by
      rw [Nat.mul_assoc, Nat.mul_comm r g]
    rw [← hcomm]; exact h2
  · intro h1; subst h1
    have hlt : 2 * 1 < 2 * r := by omega
    have h2 : (2 * 1) * g < (2 * r) * g := Nat.mul_lt_mul_of_pos_right hlt (by omega)
    have hcomm : (2 * r) * g = 2 * (g * r) := by
      rw [Nat.mul_assoc, Nat.mul_comm r g]
    rw [← hcomm]; exact h2

/-- All-dimension mu = 1 prefix dominance of |Phi_g> over |0,0> (Theorem 2):
for all g >= 2, r >= 2, and 1 <= k <= r, k < k * g strictly. -/
theorem mu1_phig_beats_prod_all_dim (g k : Nat) (hg : 2 ≤ g) (hk : 1 ≤ k) :
    k < k * g := by
  have h1 : k * 1 < k * g := Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
  simpa using h1

/-- All-dimension Theorem 3 (mu = 1 QD) Ky Fan prefix sum equality:
for every k in 1..r, the sum of the top k entries of (eta + (1-eta)*nu + tail, tail, ..., tail)
equals eta + (1-eta)*nu + k * tail, cleared of denominators. -/
theorem mu1_qd_kyfan_sum (top_base tail : Int) (k : Nat) (hk : 1 ≤ k) :
    (top_base + tail) + ((k - 1 : Nat) : Int) * tail = top_base + (k : Int) * tail := by
  have hcast : ((k - 1 : Nat) : Int) + 1 = (k : Int) := by omega
  calc
    (top_base + tail) + ((k - 1 : Nat) : Int) * tail
        = top_base + (1 * tail + ((k - 1 : Nat) : Int) * tail) := by rw [Int.one_mul]; omega
    _ = top_base + ((1 + ((k - 1 : Nat) : Int)) * tail) := by rw [Int.add_mul]
    _ = top_base + ((k : Int) * tail) := by
      have : 1 + ((k - 1 : Nat) : Int) = (k : Int) := by omega
      rw [this]

end WeylMemory
