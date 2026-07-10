/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1989
 * Dataset record id: teacher::codenet_47e481ea93638b82_simple_seed::grounded_direct_v1
 * sample_id: codenet_47e481ea93638b82_simple_seed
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
void zerofill(const char *restrict num, char *restrict out, int n, int size) {
    int pad = n - size;
    pad = (pad > 0) ? pad : 0;
    int total = size + pad;
    for (int i = 0; i < total; ++i) {
        out[i] = (i < pad) ? '0' : num[i - pad];
    }
    out[total] = '\0';
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void zerofill(const char *restrict num, char *restrict out, int n, int size)
{
    int pad = n - size;
    if (pad < 0) pad = 0;
    int total = size + pad;

    {
        unsigned char *dst = (unsigned char *)out;
        size_t remaining = (size_t)pad;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vfill = __riscv_vmv_v_x_u8m8((unsigned char)'0', vl);
            __riscv_vse8_v_u8m8(dst, vfill, vl);
            dst += vl;
            remaining -= vl;
        }
    }

    {
        const unsigned char *src = (const unsigned char *)num;
        unsigned char *dst = (unsigned char *)(out + pad);
        size_t remaining = (size_t)size;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t v = __riscv_vle8_v_u8m8(src, vl);
            __riscv_vse8_v_u8m8(dst, v, vl);
            src += vl;
            dst += vl;
            remaining -= vl;
        }
    }

    out[total] = '\0';
}
