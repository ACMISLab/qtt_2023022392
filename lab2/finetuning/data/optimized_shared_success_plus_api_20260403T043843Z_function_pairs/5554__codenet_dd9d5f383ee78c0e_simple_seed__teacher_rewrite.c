/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5554
 * Dataset record id: teacher::codenet_dd9d5f383ee78c0e_simple_seed::grounded_direct_v1
 * sample_id: codenet_dd9d5f383ee78c0e_simple_seed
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
void rev(const char *restrict s, char *restrict ret, int n) {
    for (int i = 0; i < n; ++i) {
        ret[n - 1 - i] = s[i];
    }
    ret[n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rev(const char *restrict s, char *restrict ret, int n)
{
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + i), vl);
        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t ridx = __riscv_vrsub_vx_u8m1(vid, (uint8_t)(vl - 1), vl);
        vuint8m1_t vr = __riscv_vrgather_vv_u8m1(v, ridx, vl);

        __riscv_vse8_v_u8m1((uint8_t *)(ret + (n - i - (int)vl)), vr, vl);
        i += (int)vl;
    }
    ret[n] = '\0';
}
