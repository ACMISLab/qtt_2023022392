/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6832
 * Dataset record id: teacher::codenet_62254ebeef87d4d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_62254ebeef87d4d7_simple_seed
 * split: val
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
int count_and_mark_after_half(int n, unsigned char *flg) {
    int sum = 0;
    int head = 2;
    while (head <= n) {
        unsigned char v = (unsigned char)(head > n / 2);
        flg[head - 1] = v;
        sum += (int)v;
        head++;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_and_mark_after_half(int n, unsigned char *flg)
{
    if (n <= 1) {
        return 0;
    }

    int half = n / 2;

    int zero_start = 1;
    int zero_end = half - 1;
    if (zero_end >= zero_start) {
        unsigned char *p = flg + zero_start;
        size_t remaining = (size_t)(zero_end - zero_start + 1);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
            __riscv_vse8_v_u8m8((uint8_t *)p, vz, vl);
            p += vl;
            remaining -= vl;
        }
    }

    int one_start = (half >= 1) ? half : 1;
    int one_end = n - 1;
    if (one_end >= one_start) {
        unsigned char *p = flg + one_start;
        size_t remaining = (size_t)(one_end - one_start + 1);
        int sum = (int)remaining;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vo = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
            __riscv_vse8_v_u8m8((uint8_t *)p, vo, vl);
            p += vl;
            remaining -= vl;
        }
        return sum;
    }

    return 0;
}
