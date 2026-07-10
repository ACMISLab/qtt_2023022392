/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6199
 * Dataset record id: teacher::codenet_a9d378fd6b0e2a66_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a9d378fd6b0e2a66_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int cheak(const int *restrict A, int k) {
    if (k <= 0) return -1;
    int target = A[k];
    int idx = -1;
    for (int i = 0; i < k; ++i) {
        int pick = (idx < 0) && (A[i] == target);
        idx = pick ? i : idx;
    }
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int cheak(const int *restrict A, int k)
{
    if (k <= 0) return -1;

    const int32_t target = (int32_t)A[k];

    for (int i = 0; i < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(A + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, target, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) return i + (int)first;

        i += (int)vl;
    }

    return -1;
}
