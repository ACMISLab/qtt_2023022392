/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2422
 * Dataset record id: teacher::codenet_57d60cb58ecb41e6_simple_seed::grounded_direct_v1
 * sample_id: codenet_57d60cb58ecb41e6_simple_seed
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
int vanish(const int *restrict row, int n, int nil) {
    if (n < 3) return 0;

    int i = 1;
    int len = 1;
    int found = 0;

    while (i < n) {
        int same = (row[i] != nil) && (row[i] == row[i - 1]);
        len = same ? (len + 1) : 1;
        found = (len >= 3) ? 1 : found;
        ++i;
    }

    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int vanish(const int *restrict row, int n, int nil)
{
    if (n < 3) return 0;

    const int32_t *r = (const int32_t *)row;
    const int32_t nil32 = (int32_t)nil;

    int i = 2;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v0 = __riscv_vle32_v_i32m1(r + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(r + i - 1, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(r + i - 2, vl);

        vbool32_t m_non_nil = __riscv_vmsne_vx_i32m1_b32(v0, nil32, vl);
        vbool32_t m_eq1 = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vv_i32m1_b32(v0, v2, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_non_nil, m_eq1, vl);
        m = __riscv_vmand_mm_b32(m, m_eq2, vl);

        if (__riscv_vcpop_m_b32(m, vl) != 0) {
            return 1;
        }

        i += (int)vl;
    }

    return 0;
}
