use ark_bn254::Fr;
use ark_ff::PrimeField;
use praxis_core::{Gate, Params, PraxisError, Relation, Result};

/// Choice of witness coordinates for a Groth16 Miller loop. Encryption and
/// decryption must agree on the relation and witness ordering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MillerLoopLayout {
    /// Store the successive Miller products.
    #[default]
    Forward,
    /// Store their reciprocals to combine a squaring and a line multiplication
    /// in the same quadratic equations.
    Reciprocal,
    /// Use reciprocal coordinates and omit redundant intermediates in the
    /// native Fr6 and BLS12-377 verifiers.
    CompactReciprocal,
}

/// Index of a Boolean witness wire (`1..=N`); wire `0` is the fixed constant `1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BitVar(pub usize);

/// Builder for compiling Boolean quadratic-gate constraints into a `praxis_core::Relation<F>`.
///
/// Mirrors the constraint model of `Praxis/Algebra/Definitions/Relation.lean`:
/// - Witness `x` has length `N + 1` with `x[0] = 1` and `x[1..=N] in {0, 1}`.
/// - Each gate enforces `∑_f dot(left[f], x) * dot(right[f], x) = x[0] * dot(linear, x)`.
#[derive(Clone, Debug)]
pub struct BooleanRelationBuilder<F: PrimeField = Fr> {
    n_vars: usize,
    gates: Vec<Gate<F>>,
    assignment: Vec<bool>,
}

impl BooleanRelationBuilder<Fr> {
    /// Construct a builder over BN254's scalar field `Fr` (preserving zero-annotation inference).
    pub fn new() -> Self {
        Self::new_for_field()
    }
}

impl<F: PrimeField> BooleanRelationBuilder<F> {
    /// Construct a builder parameterized over an arbitrary prime field `F`.
    pub fn new_for_field() -> Self {
        Self {
            n_vars: 0,
            gates: Vec::new(),
            assignment: Vec::new(),
        }
    }

    /// Allocate a new Boolean wire with an optional witness assignment bit.
    pub fn alloc_bit(&mut self, value: bool) -> BitVar {
        self.n_vars += 1;
        self.assignment.push(value);
        BitVar(self.n_vars)
    }

    /// Allocate `k` little-endian Boolean wires representing an integer `val`.
    pub fn alloc_u64_bits(&mut self, val: u64, bits: usize) -> Vec<BitVar> {
        (0..bits)
            .map(|i| self.alloc_bit(((val >> i) & 1) == 1))
            .collect()
    }

    /// Enforce `a AND b == c` (`a * b = c`).
    pub fn enforce_and(&mut self, a: BitVar, b: BitVar, c: BitVar) {
        let mut g = Gate::empty();
        g.add_product(vec![(a.0, F::one())], vec![(b.0, F::one())]);
        g.linear = vec![(c.0, F::one())];
        self.gates.push(g);
    }

    /// Enforce `a XOR b == c`, i.e., `2 * a * b = a + b - c`.
    pub fn enforce_xor(&mut self, a: BitVar, b: BitVar, c: BitVar) {
        let mut g = Gate::empty();
        g.add_product(vec![(a.0, F::from(2u64))], vec![(b.0, F::one())]);
        g.linear = vec![(a.0, F::one()), (b.0, F::one()), (c.0, -F::one())];
        self.gates.push(g);
    }

    /// Enforce `a == constant` (`0 = a - constant * x0`).
    pub fn enforce_const(&mut self, a: BitVar, expected: bool) {
        let mut g = Gate::empty();
        if expected {
            g.linear = vec![(a.0, F::one()), (0, -F::one())];
        } else {
            g.linear = vec![(a.0, F::one())];
        }
        self.gates.push(g);
    }

    /// Enforce an arbitrary weighted linear equation over Boolean wires:
    /// `∑_i coeffs[i] * vars[i] == target`.
    pub fn enforce_linear_eq(&mut self, terms: &[(BitVar, F)], target: F) {
        let mut g = Gate::empty();
        g.linear.push((0, -target));
        for &(v, c) in terms {
            g.linear.push((v.0, c));
        }
        self.gates.push(g);
    }

    /// Enforce a packed multi-product inner product gate (using Praxis's high fan-in
    /// `products_per_gate_max = U - 1` gates!):
    /// `∑_k (a_k * b_k) == ∑_j c_j * out_j + target`.
    pub fn enforce_dot_product(
        &mut self,
        pairs: &[(BitVar, BitVar)],
        linear_terms: &[(BitVar, F)],
        const_term: F,
    ) {
        let mut g = Gate::empty();
        for &(a, b) in pairs {
            g.add_product(vec![(a.0, F::one())], vec![(b.0, F::one())]);
        }
        if !const_term.is_zero() {
            g.linear.push((0, const_term));
        }
        for &(v, c) in linear_terms {
            g.linear.push((v.0, c));
        }
        self.gates.push(g);
    }

    /// Push a preconstructed raw `Gate<F>` directly onto the builder.
    pub fn push_gate(&mut self, gate: Gate<F>) {
        self.gates.push(gate);
    }

    pub fn num_vars(&self) -> usize {
        self.n_vars
    }

    pub fn num_gates(&self) -> usize {
        self.gates.len()
    }

    pub fn gates(&self) -> &[Gate<F>] {
        &self.gates
    }

    /// Finalize into an unpadded `Relation<F>` and Boolean witness vector `Vec<F>`
    /// (useful for inspecting exact gate/variable counts before padding to a `Params`).
    pub fn build_unpadded(self) -> (Relation<F>, Vec<F>) {
        let rel = Relation {
            n_vars: self.n_vars,
            gates: self.gates,
        };
        let witness = Relation::<F>::witness_from_bits(&self.assignment);
        (rel, witness)
    }

    /// Finalize into a `Relation<F>` padded to `params`, and return `(relation, witness)`.
    pub fn build(self, params: &Params) -> Result<(Relation<F>, Vec<F>)> {
        params.validate_for_field::<F>()?;
        if self.n_vars > params.n_vars {
            return Err(PraxisError::InvalidRelationShape(format!(
                "builder allocated {} vars > params.n_vars {}",
                self.n_vars, params.n_vars
            )));
        }
        if self.gates.len() > params.gates_max {
            return Err(PraxisError::InvalidRelationShape(format!(
                "builder emitted {} gates > params.gates_max {}",
                self.gates.len(),
                params.gates_max
            )));
        }
        let mut rel = Relation {
            n_vars: params.n_vars,
            gates: self.gates,
        };
        rel.pad_to_params(params)?;
        rel.check_in_shape(params)?;

        let mut bits = self.assignment;
        bits.resize(params.n_vars, false);
        let witness = Relation::<F>::witness_from_bits(&bits);
        Ok((rel, witness))
    }
}

impl<F: PrimeField> Default for BooleanRelationBuilder<F> {
    fn default() -> Self {
        Self::new_for_field()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_build_rejects_unbounded_params_without_allocation_panic() {
        let base = Params::toy_bn254();

        let mut bad_vars = base.clone();
        bad_vars.n_vars = usize::MAX;
        assert!(matches!(
            BooleanRelationBuilder::new().build(&bad_vars),
            Err(PraxisError::InvalidParams(_))
        ));

        let mut bad_gates = base.clone();
        bad_gates.gates_max = usize::MAX;
        assert!(matches!(
            BooleanRelationBuilder::new().build(&bad_gates),
            Err(PraxisError::InvalidParams(_))
        ));

        let mut bad_d = base;
        bad_d.d_deg = usize::MAX;
        assert!(matches!(
            BooleanRelationBuilder::new().build(&bad_d),
            Err(PraxisError::InvalidParams(_))
        ));
    }

    #[test]
    fn builder_generic_bw6_761_builds_and_rejects_mismatched_field_params() {
        type Bw6Fr = ark_bw6_761::Fr;
        let params = Params::toy_bw6_761();
        let mut b = BooleanRelationBuilder::<Bw6Fr>::new_for_field();
        let x = b.alloc_bit(true);
        let y = b.alloc_bit(true);
        let z = b.alloc_bit(true);
        b.enforce_and(x, y, z);

        let (rel, wit) = b.clone().build(&params).expect("toy_bw6_761 must validate");
        assert!(rel.check_in_shape(&params).is_ok());
        assert!(rel.is_witness(&wit));

        // Mismatched BN254 params must be rejected by validate_for_field::<Bw6Fr>()
        let bn_params = Params::toy_bn254();
        assert!(matches!(
            b.build(&bn_params),
            Err(PraxisError::InvalidParams(_))
        ));
    }
}
