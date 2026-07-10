/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2277
 * Dataset record id: teacher::codenet_525c30dc2649ffa6_simple_seed::grounded_direct_v1
 * sample_id: codenet_525c30dc2649ffa6_simple_seed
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
void copyArr(const int *chk, const int *arr, const int *arr2, int *tempA, int R, int C) {
    int total = R * C;
    for (int idx = 0; idx < total; ++idx) {
        int row = idx / C;
        tempA[idx] = (chk[row] == 0) ? arr[idx] : arr2[idx];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copyArr(const int *chk, const int *arr, const int *arr2, int *tempA, int R, int C)
{
    int total = R * C;
    if (total <= 0) return;

    if (R <= 0 || C <= 0) {
        for (int idx = 0; idx < total; ++idx) {
            int row = idx / C;
            tempA[idx] = (chk[row] == 0) ? arr[idx] : arr2[idx];
        }
        return;
    }

    for (int r = 0; r < R; ++r) {
        int base = r * C;
        const int *srcp = ((chk[r] == 0) ? arr : arr2) + base;
        int *dstp = tempA + base;

        int remaining = C;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)srcp, vl);
            __riscv_vse32_v_i32m1((int32_t *)dstp, v, vl);
            srcp += (int)vl;
            dstp += (int)vl;
            remaining -= (int)vl;
        }
    }
}
