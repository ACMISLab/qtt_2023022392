/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0660
 * Dataset record id: teacher::codenet_05b0a4d4100e10b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_05b0a4d4100e10b8_simple_seed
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
int search(const int *restrict a, int N, int *restrict s) {
    int first_i = -1;
    int first_gap = 0;
    for (int i = 0; i < N; ++i) {
        int ai = a[i];
        for (int j = i + 1; j < N; ++j) {
            int take = (first_i < 0) & (ai == a[j]);
            first_i = take ? i : first_i;
            first_gap = take ? (j - i) : first_gap;
        }
    }
    if (first_i >= 0) {
        *s = first_gap;
    }
    return first_i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int search(const int *restrict a, int N, int *restrict s)
{
    int first_i = -1;
    int first_gap = 0;

    for (int i = 0; i < N && first_i < 0; ++i) {
        int ai = a[i];

        for (int j = i + 1; j < N;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(N - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + j), vl);
            vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(v, ai, vl);
            long first = __riscv_vfirst_m_b32(eq, vl);
            if (first >= 0) {
                first_i = i;
                first_gap = (j + (int)first) - i;
                break;
            }
            j += (int)vl;
        }
    }

    if (first_i >= 0) {
        *s = first_gap;
    }
    return first_i;
}
