/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7242
 * Dataset record id: teacher::codenet_1312b9bd45283dd9_simple_seed::grounded_direct_v1
 * sample_id: codenet_1312b9bd45283dd9_simple_seed
 * split: test
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void simple_seed(double *a, double *counts, const double *pp, int n, int k) {
    if (!a || !counts || !pp || n <= 0 || k <= 0) return;
    for (int i = 0; i < n; ++i) {
        double x = a[i];
        double p = pp[i % k];
        double invp = (p != 0.0) ? (1.0 / p) : 0.0;
        double c = 0.0, m, x1;

        x1 = x * invp;
        m = (p != 0.0 && x >= p) ? 1.0 : 0.0;
        x = m * x1 + (1.0 - m) * x;
        c += m;

        x1 = x * invp;
        m = (p != 0.0 && x >= p) ? 1.0 : 0.0;
        x = m * x1 + (1.0 - m) * x;
        c += m;

        x1 = x * invp;
        m = (p != 0.0 && x >= p) ? 1.0 : 0.0;
        x = m * x1 + (1.0 - m) * x;
        c += m;

        a[i] = x;
        counts[i] = c;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(double *a, double *counts, const double *pp, int n, int k)
{
    if (!a || !counts || !pp || n <= 0 || k <= 0) return;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        double pbuf[vl];
        double invpbuf[vl];

        int idx = i % k;
        for (size_t j = 0; j < vl; ++j) {
            double p = pp[idx];
            pbuf[j] = p;
            invpbuf[j] = (p != 0.0) ? (1.0 / p) : 0.0;
            idx++;
            if (idx == k) idx = 0;
        }

        vfloat64m1_t vx = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t vp = __riscv_vle64_v_f64m1(pbuf, vl);
        vfloat64m1_t v_inv = __riscv_vle64_v_f64m1(invpbuf, vl);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vfloat64m1_t vone = __riscv_vfmv_v_f_f64m1(1.0, vl);
        vfloat64m1_t vc = vzero;
        vbool64_t m_pnz = __riscv_vmfne_vf_f64m1_b64(vp, 0.0, vl);

        for (int t = 0; t < 3; ++t) {
            vbool64_t m_ge = __riscv_vmfge_vv_f64m1_b64(vx, vp, vl);
            vbool64_t m = __riscv_vmand_mm_b64(m_pnz, m_ge, vl);
            vfloat64m1_t vx1 = __riscv_vfmul_vv_f64m1(vx, v_inv, vl);
            vx = __riscv_vmerge_vvm_f64m1(vx, vx1, m, vl);
            vfloat64m1_t v_inc = __riscv_vmerge_vvm_f64m1(vzero, vone, m, vl);
            vc = __riscv_vfadd_vv_f64m1(vc, v_inc, vl);
        }

        __riscv_vse64_v_f64m1(a + i, vx, vl);
        __riscv_vse64_v_f64m1(counts + i, vc, vl);
        i += (int)vl;
    }
}
