import casadi as ca
from fastplot import PDFReport

def casadi_spy_data(mat, drop_zeros=False):
    """Converts a CasADi SX, MX, DM, or Sparsity object into (rows, cols, shape)."""
    if drop_zeros and isinstance(mat, ca.DM):
        mat = ca.sparsify(mat)
    sp = mat if hasattr(mat, "get_triplet") else mat.sparsity()
    rows, cols = sp.get_triplet()
    return rows, cols, sp.shape

# --- Example Usage ---
x = ca.MX.sym("x", 100)
g = ca.vertcat(x[:-1] - x[1:], ca.sumsqr(x))

J = ca.jacobian(g, x)
H = ca.hessian(ca.sumsqr(x), x)[0]

with PDFReport("casadi_sparsity.pdf") as pdf:
    pdf.add_spy(*casadi_spy_data(J), title="Jacobian")
    pdf.add_spy(*casadi_spy_data(H), title="Hessian")
