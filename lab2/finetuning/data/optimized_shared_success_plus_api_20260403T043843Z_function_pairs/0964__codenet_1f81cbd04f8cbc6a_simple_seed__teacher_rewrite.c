/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0964
 * Dataset record id: teacher::codenet_1f81cbd04f8cbc6a_simple_seed::grounded_direct_v1
 * sample_id: codenet_1f81cbd04f8cbc6a_simple_seed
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
int seed_simple_zero_tail(int *d, const int *counts, const int *nums, int rows, int cols, int j) {
    int ret = 0;
    int i = 0;
    int done = 0;
    while (i < rows && done == 0) {
        int count = counts[i];
        if (count >= 3) {
            ret += count * nums[i];
            int k = cols;
            while (k > j) {
                --k;
                d[i * cols + k] = 0;
            }
            done = 1;
        }
        ++i;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int seed_simple_zero_tail(int *d, const int *counts, const int *nums, int rows, int cols, int j)
{
    int ret = 0;
    int i = 0;
    int done = 0;

    while (i < rows && done == 0) {
        int count = counts[i];
        if (count >= 3) {
            ret += count * nums[i];

            int idx = i * cols + j;
            int remaining = cols - j;
            int32_t *ptr = (int32_t *)(d + idx);

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
                vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
                __riscv_vse32_v_i32m8(ptr, vz, vl);
                ptr += vl;
                remaining -= (int)vl;
            }

            done = 1;
        }
        ++i;
    }

    return ret;
}
