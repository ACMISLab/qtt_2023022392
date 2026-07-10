/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5908
 * Dataset record id: teacher::codenet_fb0abaa3f6b9b63c_simple_seed::grounded_direct_v1
 * sample_id: codenet_fb0abaa3f6b9b63c_simple_seed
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
int rotated_char_sum(const unsigned char *restrict s, int n, int i) {
    int temp = 0;
    for (int j = i; j < n; ++j) {
        temp += (int)s[j];
    }
    for (int j = 0; j < i; ++j) {
        temp += (int)s[j];
    }
    return temp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rotated_char_sum(const unsigned char *restrict s, int n, int i)
{
    (void)i;

    if (n <= 0) {
        return 0;
    }

    const size_t len = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e8m2(len);

    vuint32m8_t vacc = __riscv_vmv_v_x_u32m8(0, vlmax);
    const vuint32m8_t vid = __riscv_vid_v_u32m8(vlmax);

    for (size_t offset = 0; offset < len; offset += vlmax) {
        const size_t remaining = len - offset;
        const vbool4_t mask = __riscv_vmsltu_vx_u32m8_b4(vid, remaining, vlmax);

        const vuint8m2_t v8 =
            __riscv_vle8_v_u8m2_m(mask, (const uint8_t *)(s + offset), vlmax);
        const vuint32m8_t v32 = __riscv_vzext_vf4_u32m8(v8, vlmax);
        vacc = __riscv_vadd_vv_u32m8_m(mask, vacc, v32, vlmax);
    }

    const vuint32m1_t zero = __riscv_vmv_v_x_u32m1(0, 1);
    const vuint32m1_t red = __riscv_vredsum_vs_u32m8_u32m1(vacc, zero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(red);
}
