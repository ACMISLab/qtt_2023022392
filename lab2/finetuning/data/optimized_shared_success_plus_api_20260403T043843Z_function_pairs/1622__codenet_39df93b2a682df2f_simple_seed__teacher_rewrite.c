/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1622
 * Dataset record id: teacher::codenet_39df93b2a682df2f_simple_seed::grounded_direct_v1
 * sample_id: codenet_39df93b2a682df2f_simple_seed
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
char *toS(int in, int L, char *restrict out) {
    int len = 0;
    while (in) {
        out[len++] = (char)(in % 10 + '0');
        in /= 10;
    }
    while (len != L) {
        out[len++] = '0';
    }
    out[len] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * toS(int in, int L, char *restrict out)
{
    int len = 0;
    while (in) {
        out[len++] = (char)(in % 10 + '0');
        in /= 10;
    }

    if (len < L) {
        char *p = out + len;
        size_t remaining = (size_t)(L - len);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t v = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
            __riscv_vse8_v_u8m1((uint8_t *)p, v, vl);
            p += vl;
            remaining -= vl;
        }

        len = L;
    } else {
        while (len != L) {
            out[len++] = '0';
        }
    }

    out[len] = '\0';
    return out;
}
