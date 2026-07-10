/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1369
 * Dataset record id: teacher::codenet_3112e192f87345d4_simple_seed::grounded_direct_v1
 * sample_id: codenet_3112e192f87345d4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_fp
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
void bisearch_simple_seed_fp(const float *restrict nn_in,
                             float *restrict out,
                             int n, int w, int h, int limit)
{
    int i = 0;
    while (i < n) {
        int nn = (int)nn_in[i];
        int lo = 1, hi = limit;
        int wh = (w > h) ? w : h;

        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;

            int cond1 = (mid / wh) >= nn;
            int cond2 = 0;
            if (!cond1) {
                int a = mid / h;
                int b = mid / w;
                long double lhs = __builtin_log2l((long double)a) + __builtin_log2l((long double)b);
                long double rhs = __builtin_log2l((long double)nn);
                cond2 = (lhs >= rhs);
            }

            if (cond1 || cond2)
                hi = mid;
            else
                lo = mid + 1;
        }

        out[i] = (float)lo;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bisearch_simple_seed_fp(const float *restrict nn_in, float *restrict out, int n, int w, int h, int limit)
{
    int wh = (w > h) ? w : h;

    int steps = 0;
    for (int t = limit - 1; t > 0; t >>= 1) {
        steps++;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vnn_f = __riscv_vle32_v_f32m1(nn_in + i, vl);
        vint32m1_t vnn = __riscv_vfcvt_rtz_x_f_v_i32m1(vnn_f, vl);

        vint32m1_t vlo = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vhi = __riscv_vmv_v_x_i32m1(limit, vl);

        for (int s = 0; s < steps; ++s) {
            vbool32_t m_active = __riscv_vmslt_vv_i32m1_b32(vlo, vhi, vl);

            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vhi, vlo, vl);
            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff, 1, vl);
            vint32m1_t vmid = __riscv_vadd_vv_i32m1(vlo, vhalf, vl);
            vint32m1_t vmid1 = __riscv_vadd_vx_i32m1(vmid, 1, vl);

            vint32m1_t vq_wh = __riscv_vdiv_vx_i32m1(vmid, wh, vl);
            vbool32_t m1_lt = __riscv_vmslt_vv_i32m1_b32(vq_wh, vnn, vl);
            vbool32_t m_cond1 = __riscv_vmnot_m_b32(m1_lt, vl);

            vint32m1_t va = __riscv_vdiv_vx_i32m1(vmid, h, vl);
            vint32m1_t vb = __riscv_vdiv_vx_i32m1(vmid, w, vl);
            vint64m2_t vprod = __riscv_vwmul_vv_i64m2(va, vb, vl);
            vint64m2_t vnn64 = __riscv_vsext_vf2_i64m2(vnn, vl);

            vbool32_t m2_lt = __riscv_vmslt_vv_i64m2_b32(vprod, vnn64, vl);
            vbool32_t m_cond2 = __riscv_vmnot_m_b32(m2_lt, vl);

            vbool32_t m_cond = __riscv_vmor_mm_b32(m_cond1, m_cond2, vl);

            vbool32_t m_hi = __riscv_vmand_mm_b32(m_active, m_cond, vl);
            vbool32_t m_lo = __riscv_vmand_mm_b32(m_active, __riscv_vmnot_m_b32(m_cond, vl), vl);

            vhi = __riscv_vmerge_vvm_i32m1(vhi, vmid, m_hi, vl);
            vlo = __riscv_vmerge_vvm_i32m1(vlo, vmid1, m_lo, vl);
        }

        vfloat32m1_t vout = __riscv_vfcvt_f_x_v_f32m1(vlo, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);
        i += (int)vl;
    }
}
