/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4456
 * Dataset record id: teacher::codenet_abff1a6dd2b5994a_simple_seed::grounded_direct_v1
 * sample_id: codenet_abff1a6dd2b5994a_simple_seed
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
int update_row_segment(int *row, int j, int k) {
    int ans = 0;
    if (k - j >= 3) {
        ans += (k - j) * row[j];
        for (int l = j; l < k; ++l) {
            row[l] = 0;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_row_segment(int *row, int j, int k)
{
    int diff = k - j;
    if (diff < 3) {
        return 0;
    }

    int ans = diff * row[j];

    int *p = row + j;
    int remaining = diff;
    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(p, vz, vl);
        p += vl;
        remaining -= (int)vl;
    }

    return ans;
}
