/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6664
 * Dataset record id: teacher::codenet_0daea411d761fb1a_simple_seed::grounded_direct_v1
 * sample_id: codenet_0daea411d761fb1a_simple_seed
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
int simple_seed(int *restrict row, const int *restrict d_first, const int *restrict d_second, int m) {
    int ret = 0;
    for (int j = 0; j < m; ++j) {
        int start = d_first[j];
        int len = d_second[j];
        int v = row[start];
        if (v != -1 && len >= 3) {
            ret += v * len;
            for (int k = 0; k < len; ++k) {
                row[start + k] = -1;
            }
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int *restrict row, const int *restrict d_first, const int *restrict d_second, int m)
{
    int ret = 0;
    for (int j = 0; j < m; ++j) {
        int start = d_first[j];
        int len = d_second[j];
        int v = row[start];
        if (v != -1 && len >= 3) {
            ret += v * len;
            int32_t *dst = (int32_t *)(row + start);
            int remaining = len;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1((int32_t)-1, vl);
                __riscv_vse32_v_i32m1(dst, vneg1, vl);
                dst += (ptrdiff_t)vl;
                remaining -= (int)vl;
            }
        }
    }
    return ret;
}
