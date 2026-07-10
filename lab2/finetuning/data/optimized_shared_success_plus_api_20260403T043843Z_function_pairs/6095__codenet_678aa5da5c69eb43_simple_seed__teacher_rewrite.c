/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6095
 * Dataset record id: teacher::codenet_678aa5da5c69eb43_simple_seed::whitelist_strict_v1
 * sample_id: codenet_678aa5da5c69eb43_simple_seed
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
void ISortMax(int *a, int L) {
    for (int i = 1; i < L; ++i) {
        int v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] < v) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void ISortMax(int *a, int L)
{
    if (L <= 1) return;

    for (int i = 1; i < L; ++i) {
        int v = a[i];

        int j = i - 1;
        while (j >= 0 && a[j] < v) {
            --j;
        }
        int insert = j + 1;

        int shift_count = i - insert;
        if (shift_count > 0) {
            int src_end = i - 1;
            size_t remaining = (size_t)shift_count;
            while (remaining != 0) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                int ivl = (int)vl;
                int start = src_end - ivl + 1;

                vint32m1_t tmp = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);
                __riscv_vse32_v_i32m1((int32_t *)(a + start + 1), tmp, vl);

                src_end -= ivl;
                remaining -= vl;
            }
        }

        a[insert] = v;
    }
}
