/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4020
 * Dataset record id: teacher::codenet_9aefc5477af44416_simple_seed::grounded_direct_v1
 * sample_id: codenet_9aefc5477af44416_simple_seed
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
void simple_seed_retry(const int *d_arr, int *out, int n) {
    for (int y = 0; y < n; ++y) {
        int d = d_arr[y];
        int m = y + 1;
        int cnt = 11 - m;
        cnt = cnt > 0 ? cnt : 0;
        out[y] = (19 - d) + (cnt / 2) * 39 + (cnt & 1) * (19 + ((m & 1) == 0));
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_retry(const int *d_arr, int *out, int n)
{
    int y = 0;
    int limit = n < 10 ? n : 10;
    for (; y < limit; ++y) {
        int d = d_arr[y];
        int m = y + 1;
        int cnt = 11 - m;
        cnt = cnt > 0 ? cnt : 0;
        out[y] = (19 - d) + (cnt / 2) * 39 + (cnt & 1) * (19 + ((m & 1) == 0));
    }

    for (int i = y; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t vd = __riscv_vle32_v_i32m4((const int32_t *)d_arr + i, vl);
        vint32m4_t vneg = __riscv_vmul_vx_i32m4(vd, -1, vl);
        vint32m4_t vout = __riscv_vadd_vx_i32m4(vneg, 19, vl);
        __riscv_vse32_v_i32m4((int32_t *)out + i, vout, vl);
        i += (int)vl;
    }
}
