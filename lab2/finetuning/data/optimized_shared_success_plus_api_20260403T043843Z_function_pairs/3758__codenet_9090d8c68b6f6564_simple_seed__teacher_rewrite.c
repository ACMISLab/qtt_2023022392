/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3758
 * Dataset record id: teacher::codenet_9090d8c68b6f6564_simple_seed::grounded_direct_v1
 * sample_id: codenet_9090d8c68b6f6564_simple_seed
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
void crush_run_row5(int row[restrict static 5], int j) {
    int left = j;
    int right = left;
    int prev = row[left];
    while (right < 5 && row[right] && row[right] == prev) {
        right++;
    }
    if (right - left >= 3) {
        for (int k = left; k < right; k++) {
            row[k] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void crush_run_row5(int row[restrict static 5], int j)
{
    int left = j;
    int right = left;
    int prev = row[left];

    while (right < 5 && row[right] && row[right] == prev) {
        right++;
    }

    if (right - left >= 3) {
        int remaining = right - left;
        int32_t *p = (int32_t *)row + left;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(p, vz, vl);
            p += (int)vl;
            remaining -= (int)vl;
        }
    }
}
