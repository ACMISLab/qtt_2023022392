/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5310
 * Dataset record id: teacher::codenet_d31b971ffe4f7017_simple_seed::grounded_direct_v1
 * sample_id: codenet_d31b971ffe4f7017_simple_seed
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
char *add_zero(const char *restrict str, int len, int L, char *restrict out) {
    int out_len = (len < L) ? L : len;
    int pad = out_len - len;
    int i = 0;
    while (i < out_len) {
        out[i] = (i < pad) ? '0' : str[i - pad];
        ++i;
    }
    out[out_len] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * add_zero(const char *restrict str, int len, int L, char *restrict out)
{
    int out_len = (len < L) ? L : len;
    int pad = out_len - len;
    int zeros = pad;
    if (zeros > out_len) zeros = out_len;

    if (zeros > 0) {
        int i = 0;
        while (i < zeros) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(zeros - i));
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
            __riscv_vse8_v_u8m1((uint8_t *)(out + i), vz, vl);
            i += (int)vl;
        }
    }

    int copy_len = out_len - zeros;
    if (copy_len > 0) {
        int i = 0;
        while (i < copy_len) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(copy_len - i));
            vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(str + i), vl);
            __riscv_vse8_v_u8m1((uint8_t *)(out + zeros + i), v, vl);
            i += (int)vl;
        }
    }

    out[out_len] = '\0';
    return out;
}
