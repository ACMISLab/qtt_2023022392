/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7119
 * Dataset record id: teacher::codenet_d6b0f566ae6eab4b_simple_seed::grounded_direct_v1
 * sample_id: codenet_d6b0f566ae6eab4b_simple_seed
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
void insertion_sort_simple(int *restrict a, int L) {
    int i = 1;
    while (i < L) {
        int j = i - 1;
        int v = a[i];
        while (j >= 0 && a[j] > v) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = v;
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void insertion_sort_simple(int *restrict a, int L) {
    for (int i = 1; i < L; ++i) {
        int v = a[i];

        int remaining = i;
        int pos = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            int start = remaining - (int)vl;

            vint32m1_t vec = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);
            vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vec, (int32_t)v, vl);
            long idx = __riscv_vfirst_m_b32(gt, vl);

            if (idx < 0) {
                pos = remaining;
                break;
            }
            if (idx == 0) {
                remaining = start;
                continue;
            }

            pos = start + (int)idx;
            break;
        }

        if (remaining == 0) {
            pos = 0;
        }

        if (pos < i) {
            int k = i;
            while (k > pos) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(k - pos));
                int start = k - (int)vl;
                vint32m1_t chunk = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);
                __riscv_vse32_v_i32m1((int32_t *)(a + start + 1), chunk, vl);
                k -= (int)vl;
            }
            a[pos] = v;
        }
    }
}
