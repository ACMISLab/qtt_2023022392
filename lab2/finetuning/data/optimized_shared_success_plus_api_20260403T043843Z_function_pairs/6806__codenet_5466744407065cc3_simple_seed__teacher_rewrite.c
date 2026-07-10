/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6806
 * Dataset record id: teacher::codenet_5466744407065cc3_simple_seed::grounded_direct_v1
 * sample_id: codenet_5466744407065cc3_simple_seed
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
char *reverse_string_simple(const char *restrict s, char *restrict ret, int n) {
    for (int i = 0; i < n; ++i) {
        ret[i] = s[n - i - 1];
    }
    ret[n] = '\0';
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * reverse_string_simple(const char *restrict s, char *restrict ret, int n)
{
    const uint8_t *src = (const uint8_t *)(const void *)s;
    uint8_t *dst = (uint8_t *)(void *)ret;
    size_t nn = (size_t)n;

    size_t i = 0;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e8m1(nn - i);
        const uint8_t *sp = src + (nn - i - vl);

        vuint8m1_t v = __riscv_vle8_v_u8m1(sp, vl);
        vuint16m2_t vid = __riscv_vid_v_u16m2(vl);
        vuint16m2_t vlast = __riscv_vmv_v_x_u16m2((uint16_t)(vl - 1), vl);
        vuint16m2_t idx = __riscv_vsub_vv_u16m2(vlast, vid, vl);

        vuint8m1_t vr = __riscv_vrgatherei16_vv_u8m1(v, idx, vl);
        __riscv_vse8_v_u8m1(dst + i, vr, vl);
        i += vl;
    }

    ret[n] = '\0';
    return ret;
}
