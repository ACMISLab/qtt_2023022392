/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2079
 * Dataset record id: teacher::codenet_4aebffae27065f68_simple_seed::grounded_direct_v1
 * sample_id: codenet_4aebffae27065f68_simple_seed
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
char *simple_seed_to_string(int n, char *out) {
    int len = 0;
    if (n == 1) {
        out[0] = '\0';
        return out;
    }
    while (n > 0) {
        out[len++] = (char)('0' + (n % 10));
        n /= 10;
    }
    out[len] = '\0';
    for (int i = 0, j = len - 1; i < j; ++i, --j) {
        char t = out[i];
        out[i] = out[j];
        out[j] = t;
    }
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * simple_seed_to_string(int n, char *out)
{
    if (n <= 1) {
        out[0] = '\0';
        return out;
    }

    int len = 0;
    while (n > 0) {
        out[len++] = (char)('0' + (n % 10));
        n /= 10;
    }
    out[len] = '\0';

    if (len > 1) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)len);
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)out, vl);
        vuint8m1_t idx = __riscv_vid_v_u8m1(vl);
        vuint8m1_t ridx = __riscv_vrsub_vx_u8m1(idx, (uint8_t)(len - 1), vl);
        vuint8m1_t rev = __riscv_vrgather_vv_u8m1(v, ridx, vl);
        __riscv_vse8_v_u8m1((uint8_t *)out, rev, vl);
    }

    return out;
}
