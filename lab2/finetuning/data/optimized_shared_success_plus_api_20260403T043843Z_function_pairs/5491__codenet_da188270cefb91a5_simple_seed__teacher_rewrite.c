/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5491
 * Dataset record id: teacher::codenet_da188270cefb91a5_simple_seed::grounded_direct_v1
 * sample_id: codenet_da188270cefb91a5_simple_seed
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
char *tostring(int a, char *restrict s) {
    int len = 0;
    while (a) {
        s[len++] = (char)('0' + (a % 10));
        a /= 10;
    }

    int i = 0;
    int j = len - 1;
    while (i < j) {
        char t = s[i];
        s[i] = s[j];
        s[j] = t;
        ++i;
        --j;
    }

    s[len] = '\0';
    return s;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * tostring(int a, char *restrict s)
{
    int len = 0;
    while (a) {
        s[len++] = (char)('0' + (a % 10));
        a /= 10;
    }
    if (len > 1) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)len);
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)s, vl);
        vuint8m1_t idx = __riscv_vid_v_u8m1(vl);
        vuint8m1_t ridx = __riscv_vrsub_vx_u8m1(idx, (uint8_t)(len - 1), vl);
        vuint8m1_t rev = __riscv_vrgather_vv_u8m1(v, ridx, vl);
        __riscv_vse8_v_u8m1((uint8_t *)s, rev, vl);
    }

    s[len] = '\0';
    return s;
}
