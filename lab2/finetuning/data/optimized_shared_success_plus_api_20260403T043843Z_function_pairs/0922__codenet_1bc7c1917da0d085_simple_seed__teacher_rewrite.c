/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0922
 * Dataset record id: teacher::codenet_1bc7c1917da0d085_simple_seed::grounded_direct_v1
 * sample_id: codenet_1bc7c1917da0d085_simple_seed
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
void build_rev_norm_pairs(const char *buf, char *rev_norm_norm, char *rev_rev_rev, int length) {
    for (int k = 0; k < length; ++k) {
        rev_norm_norm[k] = buf[k];
        rev_rev_rev[k] = buf[length - 1 - k];
    }
    rev_norm_norm[length] = '\0';
    rev_rev_rev[length] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_rev_norm_pairs(const char *buf, char *rev_norm_norm, char *rev_rev_rev, int length)
{
    if (length <= 0) {
        rev_norm_norm[0] = '\0';
        rev_rev_rev[0] = '\0';
        return;
    }

    const uint8_t *src = (const uint8_t *)(const void *)buf;
    uint8_t *dst_fwd = (uint8_t *)(void *)rev_norm_norm;
    uint8_t *dst_rev = (uint8_t *)(void *)rev_rev_rev;
    const size_t n = (size_t)length;

    size_t k = 0;
    while (k < n) {
        size_t vl = __riscv_vsetvl_e8m1(n - k);
        vuint8m1_t v = __riscv_vle8_v_u8m1(src + k, vl);
        __riscv_vse8_v_u8m1(dst_fwd + k, v, vl);
        k += vl;
    }

    size_t r = 0;
    size_t vl = __riscv_vsetvl_e8m1(n < 256u ? n : 256u);
    vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
    vuint8m1_t ridx = __riscv_vrsub_vx_u8m1(vid, (uint8_t)(vl - 1u), vl);

    for (; r + vl <= n; r += vl) {
        const uint8_t *sp = src + (n - r - vl);
        vuint8m1_t vin = __riscv_vle8_v_u8m1(sp, vl);
        vuint8m1_t vrev = __riscv_vrgather_vv_u8m1(vin, ridx, vl);
        __riscv_vse8_v_u8m1(dst_rev + r, vrev, vl);
    }

    if (r < n) {
        size_t vl2 = __riscv_vsetvl_e8m1(n - r);
        vuint8m1_t vid2 = __riscv_vid_v_u8m1(vl2);
        vuint8m1_t ridx2 = __riscv_vrsub_vx_u8m1(vid2, (uint8_t)(vl2 - 1u), vl2);
        const uint8_t *sp2 = src + (n - r - vl2);
        vuint8m1_t vin2 = __riscv_vle8_v_u8m1(sp2, vl2);
        vuint8m1_t vrev2 = __riscv_vrgather_vv_u8m1(vin2, ridx2, vl2);
        __riscv_vse8_v_u8m1(dst_rev + r, vrev2, vl2);
    }

    rev_norm_norm[length] = '\0';
    rev_rev_rev[length] = '\0';
}
