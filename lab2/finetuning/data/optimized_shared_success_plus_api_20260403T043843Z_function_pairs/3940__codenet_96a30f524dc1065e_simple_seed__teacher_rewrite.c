/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3940
 * Dataset record id: teacher::codenet_96a30f524dc1065e_simple_seed::grounded_direct_v1
 * sample_id: codenet_96a30f524dc1065e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int update_ans2_simple(int *wa, const int *ose_col, int c, int r) {
    int ans2 = 0;
    for (int i = 0; i < c; i++) {
        if (ose_col[i] == 0) {
            wa[i]++;
        } else {
            wa[i]--;
        }
        int v = wa[i];
        ans2 += (v > r - v) ? v : (r - v);
    }
    return ans2;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_ans2_simple(int *wa, const int *ose_col, int c, int r) {
    if (c <= 0) return 0;

    size_t n = (size_t)c;
    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    if (n < vl) vl = __riscv_vsetvl_e32m1(n);

    size_t i = 0;
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
    for (; i + vl <= n; i += vl) {
        vint32m1_t vwa = __riscv_vle32_v_i32m1((const int32_t *)(wa + i), vl);
        vint32m1_t vose = __riscv_vle32_v_i32m1((const int32_t *)(ose_col + i), vl);

        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vose, 0, vl);

        vint32m1_t vwa_inc = __riscv_vadd_vx_i32m1(vwa, 1, vl);
        vint32m1_t vwa_dec = __riscv_vadd_vx_i32m1(vwa, -1, vl);
        vint32m1_t vwa_new = __riscv_vmerge_vvm_i32m1(vwa_dec, vwa_inc, m_zero, vl);

        __riscv_vse32_v_i32m1((int32_t *)(wa + i), vwa_new, vl);

        vint32m1_t vr_minus_v = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(vwa_new, -1, vl), r, vl);
        vbool32_t m_v_gt = __riscv_vmslt_vv_i32m1_b32(vr_minus_v, vwa_new, vl);
        vint32m1_t vmax = __riscv_vmerge_vvm_i32m1(vr_minus_v, vwa_new, m_v_gt, vl);

        vsum = __riscv_vwadd_wv_i64m2(vsum, vmax, vl);
    }

    vint64m1_t red =
        __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
    int64_t lane0 = 0;
    __riscv_vse64_v_i64m1(&lane0, red, 1);
    long long ans2 = (long long)lane0;

    for (; i < n; ++i) {
        if (ose_col[i] == 0) {
            wa[i]++;
        } else {
            wa[i]--;
        }
        int v = wa[i];
        ans2 += (v > r - v) ? v : (r - v);
    }

    return (int)ans2;
}
