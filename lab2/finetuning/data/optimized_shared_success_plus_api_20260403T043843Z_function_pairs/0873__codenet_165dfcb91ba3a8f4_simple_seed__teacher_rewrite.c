/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0873
 * Dataset record id: teacher::codenet_165dfcb91ba3a8f4_simple_seed::grounded_direct_v1
 * sample_id: codenet_165dfcb91ba3a8f4_simple_seed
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
char *simple_seed_pad_zeros(char *restrict str, int len, int l) {
    int tmp = l - len;
    for (int i = 0; i < tmp; ++i) {
        str[len + i] = '0';
    }
    str[len + (tmp > 0 ? tmp : 0)] = '\0';
    return str;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * simple_seed_pad_zeros(char *restrict str, int len, int l)
{
    int tmp = l - len;
    int pad = (tmp > 0) ? tmp : 0;

    if (pad > 0) {
        char *p = str + len;
        int remaining = pad;

        while (remaining > 0 && (((uintptr_t)p) & 3u)) {
            *p++ = '0';
            --remaining;
        }

        int n32 = remaining >> 2;
        if (n32 > 0) {
            int32_t *p32 = (int32_t *)(void *)p;
            int32_t fill = (int32_t)0x30303030;

            while (n32 > 0) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)n32);
                vint32m8_t vfill = __riscv_vmv_v_x_i32m8(fill, vl);
                __riscv_vse32_v_i32m8(p32, vfill, vl);
                p32 += (ptrdiff_t)vl;
                n32 -= (int)vl;
            }

            p = (char *)(void *)p32;
            remaining &= 3;
        }

        while (remaining > 0) {
            *p++ = '0';
            --remaining;
        }
    }

    str[len + pad] = '\0';
    return str;
}
