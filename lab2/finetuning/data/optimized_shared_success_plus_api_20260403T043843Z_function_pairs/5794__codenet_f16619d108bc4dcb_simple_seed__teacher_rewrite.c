/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5794
 * Dataset record id: teacher::codenet_f16619d108bc4dcb_simple_seed::grounded_direct_v1
 * sample_id: codenet_f16619d108bc4dcb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int min_balanced_sum(const int *a, int n, const int *b, int m, int sum0, int sum1) {
    int min_val = 2147483647;
    int diff = sum1 - sum0;
    if ((diff & 1) != 0) {
        return -1;
    }
    int target = diff / 2;
    for (int i = 0; i < n; ++i) {
        int ai = a[i];
        for (int j = 0; j < m; ++j) {
            int bj = b[j];
            int s = ai + bj;
            if (bj - ai == target && s < min_val) {
                min_val = s;
            }
        }
    }
    return min_val == 2147483647 ? -1 : min_val;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_balanced_sum(const int *a, int n, const int *b, int m, int sum0, int sum1)
{
    int diff = sum1 - sum0;
    if ((diff & 1) != 0) {
        return -1;
    }
    int target = diff / 2;

    const int32_t *a32 = (const int32_t *)a;
    const int32_t *b32 = (const int32_t *)b;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(2147483647, vlmax);
    int min_scalar = 2147483647;
    const int vlmax_i = (int)vlmax;

    for (int i = 0; i < n; ++i) {
        int32_t ai = a32[i];
        int j = 0;
        for (; (j + vlmax_i) <= m; j += vlmax_i) {
            size_t vl = vlmax;
            vint32m1_t vb = __riscv_vle32_v_i32m1(b32 + j, vl);

            vint32m1_t vdiff = __riscv_vadd_vx_i32m1(vb, (int32_t)(-ai), vl);
            vbool32_t m_match = __riscv_vmseq_vx_i32m1_b32(vdiff, (int32_t)target, vl);
            vint32m1_t vsum = __riscv_vadd_vx_i32m1(vb, ai, vl);

            vint32m1_t vmin2 = __riscv_vmin_vv_i32m1(vmin, vsum, vl);
            vmin = __riscv_vmerge_vvm_i32m1(vmin2, vmin, m_match, vl);
        }
        for (; j < m; ++j) {
            const int32_t bj = b32[j];
            const int s = (int)(ai + bj);
            if ((int32_t)(bj - ai) == (int32_t)target && s < min_scalar) {
                min_scalar = s;
            }
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(2147483647, 1);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    int min_val = __riscv_vmv_x_s_i32m1_i32(vred);
    if (min_scalar < min_val) min_val = min_scalar;
    return (min_val == 2147483647) ? -1 : min_val;
}
