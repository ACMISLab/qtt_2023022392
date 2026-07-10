/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1418
 * Dataset record id: teacher::codenet_32d30e8a10a113a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_32d30e8a10a113a5_simple_seed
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
void build_min_max_numbers(const int *restrict min_arr, int *restrict max_arr, int digit,
                           long long *restrict ll_min, long long *restrict ll_max) {
    long long min_v = *ll_min;
    long long max_v = *ll_max;

    for (int i = 0; i < digit; ++i) {
        max_arr[digit - i - 1] = min_arr[i];
    }

    for (int i = 0; i < digit; ++i) {
        min_v += min_arr[i];
        max_v += max_arr[i];
        min_v *= 10;
        max_v *= 10;
    }

    *ll_min = min_v / 10;
    *ll_max = max_v / 10;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_min_max_numbers(const int *restrict min_arr, int *restrict max_arr, int digit, long long *restrict ll_min,
                           long long *restrict ll_max)
{
    long long min_v = *ll_min;
    long long max_v = *ll_max;

    for (int i = 0; i < digit; ) {
        int rem = digit - i;
        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(min_arr + i), vl);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t ridx = __riscv_vrsub_vx_u32m1(vid, (uint32_t)(vl - 1), vl);
        vint32m1_t vrev = __riscv_vrgather_vv_i32m1(v, ridx, vl);

        __riscv_vse32_v_i32m1((int32_t *)(max_arr + (digit - i - (int)vl)), vrev, vl);
        i += (int)vl;
    }

    for (int i = 0; i < digit; ++i) {
        min_v += min_arr[i];
        max_v += max_arr[i];
        min_v *= 10;
        max_v *= 10;
    }

    *ll_min = min_v / 10;
    *ll_max = max_v / 10;
}
