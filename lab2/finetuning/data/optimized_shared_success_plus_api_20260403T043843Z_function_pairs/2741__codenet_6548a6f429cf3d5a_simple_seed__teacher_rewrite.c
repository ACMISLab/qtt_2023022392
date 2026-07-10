/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2741
 * Dataset record id: teacher::codenet_6548a6f429cf3d5a_simple_seed::grounded_direct_v1
 * sample_id: codenet_6548a6f429cf3d5a_simple_seed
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
void inv(const char *restrict s, char *restrict t, int n) {
    for (int i = 0; i < n; ++i) {
        t[i] = s[n - i - 1];
    }
    t[n] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void inv(const char *restrict s, char *restrict t, int n)
{
    if (n <= 0) {
        t[0] = '\0';
        return;
    }

    size_t i = 0;
    size_t nn = (size_t)n;
    while (i < nn) {
        size_t avl = nn - i;
        if (avl > (size_t)256) {
            avl = (size_t)256;
        }
        size_t vl = __riscv_vsetvl_e8m1(avl);

        const uint8_t *src = (const uint8_t *)(const void *)s + (nn - i - vl);
        vuint8m1_t v = __riscv_vle8_v_u8m1(src, vl);

        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t ridx = __riscv_vrsub_vx_u8m1(vid, (uint8_t)(vl - 1), vl);
        vuint8m1_t vr = __riscv_vrgather_vv_u8m1(v, ridx, vl);

        __riscv_vse8_v_u8m1((uint8_t *)(void *)(t + i), vr, vl);
        i += vl;
    }

    t[n] = '\0';
}
