/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7165
 * Dataset record id: teacher::codenet_ff855f434100b90a_simple_seed::grounded_direct_v1
 * sample_id: codenet_ff855f434100b90a_simple_seed
 * split: val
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
int is_same_value(int n, const int *restrict a, int max) {
    int first = -1;
    for (int i = 0; i < max; ++i) {
        int hit = (a[i] == n);
        first = (first < 0 && hit) ? i : first;
    }
    return first;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_same_value(int n, const int *restrict a, int max)
{
    for (int i = 0; i < max;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(va, n, vl);
        long pos = __riscv_vfirst_m_b32(m, vl);
        if (pos >= 0) {
            return i + (int)pos;
        }

        i += (int)vl;
    }

    return -1;
}
