/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2770
 * Dataset record id: teacher::codenet_663173544b00825b_simple_seed::grounded_direct_v1
 * sample_id: codenet_663173544b00825b_simple_seed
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
int find_min_equal_pair_sum(const int *a, int na, const int *b, int nb, int sum0, int sum1){
    int best = -1;
    for (int i = 0; i < na; ++i) {
        int ai = a[i];
        for (int j = 0; j < nb; ++j) {
            int bj = b[j];
            if (sum0 - ai + bj == sum1 - bj + ai) {
                int s = ai + bj;
                if (best < 0 || s < best) {
                    best = s;
                }
            }
        }
    }
    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_min_equal_pair_sum(const int *a, int na, const int *b, int nb, int sum0, int sum1)
{
    if (na <= 0 || nb <= 0) return -1;

    int64_t delta = (int64_t)sum1 - (int64_t)sum0;
    const int64_t sentinel = (int64_t)0x7fffffffffffffffLL;
    int64_t best64 = sentinel;
    size_t vlmax = __riscv_vsetvlmax_e32m1();

    for (int i = 0; i < na; ++i) {
        int32_t ai = (int32_t)a[i];
        int64_t rhs64 = (int64_t)ai * 2 + delta;

        vint64m2_t vbest = __riscv_vmv_v_x_i64m2(sentinel, vlmax);
        for (int j = 0; j < nb; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(nb - j));
            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b + j), vl);
            vint64m2_t vb64 = __riscv_vsext_vf2_i64m2(vb, vl);
            vint64m2_t two_vb64 = __riscv_vadd_vv_i64m2(vb64, vb64, vl);
            vbool32_t m_eq = __riscv_vmseq_vx_i64m2_b32(two_vb64, rhs64, vl);
            vint64m2_t vsum = __riscv_vadd_vx_i64m2(vb64, (int64_t)ai, vl);
            vint64m2_t vmasked = __riscv_vmerge_vvm_i64m2(
                __riscv_vmv_v_x_i64m2(sentinel, vl), vsum, m_eq, vl);
            vbest = __riscv_vmin_vv_i64m2(vbest, vmasked, vl);

            j += (int)vl;
        }

        vint64m1_t vinit = __riscv_vmv_v_x_i64m1(sentinel, 1);
        vint64m1_t vred = __riscv_vredmin_vs_i64m2_i64m1(vbest, vinit, vlmax);
        int64_t min_ai = __riscv_vmv_x_s_i64m1_i64(vred);
        if (min_ai < best64) best64 = min_ai;
    }

    return (best64 == sentinel) ? -1 : (int)best64;
}
