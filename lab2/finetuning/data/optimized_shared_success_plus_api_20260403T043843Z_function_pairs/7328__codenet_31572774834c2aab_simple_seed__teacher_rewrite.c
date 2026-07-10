/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7328
 * Dataset record id: teacher::codenet_31572774834c2aab_simple_seed::whitelist_strict_v1
 * sample_id: codenet_31572774834c2aab_simple_seed
 * split: test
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
void rev(char *restrict to, const char *restrict from, int n) {
    for (int i = 0; i < n; ++i) {
        to[i] = from[n - 1 - i];
    }
    to[n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rev(char *restrict to, const char *restrict from, int n)
{
    if (n <= 0) {
        to[0] = '\0';
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        const unsigned char *src =
            (const unsigned char *)from + (size_t)(n - i - (int)vl);
        vuint8m1_t v = __riscv_vle8_v_u8m1(src, vl);

        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t vlenm1 = __riscv_vmv_v_x_u8m1((uint8_t)(vl - 1), vl);
        vuint8m1_t rid = __riscv_vsub_vv_u8m1(vlenm1, vid, vl);

        vuint8m1_t vr = __riscv_vrgather_vv_u8m1(v, rid, vl);
        __riscv_vse8_v_u8m1((unsigned char *)to + (size_t)i, vr, vl);
        i += (int)vl;
    }

    to[n] = '\0';
}
