/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4078
 * Dataset record id: teacher::codenet_9d1dd122baca6cc5_simple_seed::grounded_direct_v1
 * sample_id: codenet_9d1dd122baca6cc5_simple_seed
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
int tostr(int num, char *restrict out) {
    int len = 0;
    for (int i = num; i > 0; i /= 10) {
        out[len++] = (char)('0' + (i % 10));
    }
    for (int l = 0, r = len - 1; l < r; ++l, --r) {
        char tmp = out[l];
        out[l] = out[r];
        out[r] = tmp;
    }
    out[len] = '\0';
    return len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tostr(int num, char *restrict out)
{
    if (num <= 0) {
        out[0] = '\0';
        return 0;
    }

    int len = 0;
    int t = num;
    while (t > 0) {
        t /= 10;
        ++len;
    }

    uint8_t digits[16];
    t = num;
    for (int p = len - 1; p >= 0; --p) {
        digits[p] = (uint8_t)(t % 10);
        t /= 10;
    }

    int i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - i));
        vuint8m1_t vd = __riscv_vle8_v_u8m1(digits + i, vl);
        vuint8m1_t va = __riscv_vadd_vx_u8m1(vd, (uint8_t)'0', vl);
        __riscv_vse8_v_u8m1((unsigned char *)(out + i), va, vl);
        i += (int)vl;
    }
    out[len] = '\0';
    return len;
}
