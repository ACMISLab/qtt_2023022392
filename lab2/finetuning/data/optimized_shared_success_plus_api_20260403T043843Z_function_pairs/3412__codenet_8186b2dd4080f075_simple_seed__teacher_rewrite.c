/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3412
 * Dataset record id: teacher::codenet_8186b2dd4080f075_simple_seed::grounded_direct_v1
 * sample_id: codenet_8186b2dd4080f075_simple_seed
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
char *reverse_copy_simple(const char *restrict in, char *restrict out, int n) {
    int l = 0;
    int r = n - 1;
    while (l <= r) {
        out[l] = in[r];
        out[r] = in[l];
        ++l;
        --r;
    }
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *reverse_copy_simple(const char *restrict in, char *restrict out, int n)
{
    if (n <= 0) {
        return out;
    }

    const uint8_t *src = (const uint8_t *)in;
    uint8_t *dst = (uint8_t *)out;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        if (vl > 255) {
            vl = 255;
            vl = __riscv_vsetvl_e8m1(vl);
        }

        const uint8_t *chunk = src + (n - i - (int)vl);
        vuint8m1_t v = __riscv_vle8_v_u8m1(chunk, vl);

        vuint8m1_t idx = __riscv_vid_v_u8m1(vl);
        vuint8m1_t ridx = __riscv_vrsub_vx_u8m1(idx, (uint8_t)(vl - 1), vl);
        vuint8m1_t vr = __riscv_vrgather_vv_u8m1(v, ridx, vl);

        __riscv_vse8_v_u8m1(dst + i, vr, vl);
        i += (int)vl;
    }

    return out;
}
