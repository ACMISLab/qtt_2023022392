/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5542
 * Dataset record id: teacher::codenet_dc7cde8ff4106706_simple_seed::grounded_direct_v1
 * sample_id: codenet_dc7cde8ff4106706_simple_seed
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
void simple_seed(const char *restrict str, char *restrict res, int pos, int check) {
    for (int i = 0; i < 73; ++i) {
        res[i] = 0;
    }
    if (check == 1) {
        for (int i = 0; i <= pos; ++i) {
            res[i] = str[i];
        }
    } else if (check == 0 || check == 2) {
        for (int i = 0; i <= pos; ++i) {
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(const char *restrict str, char *restrict res, int pos, int check)
{
    unsigned char *dst = (unsigned char *)res;

    size_t i = 0;
    while (i < (size_t)73) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)73 - i);
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1(dst + i, vz, vl);
        i += vl;
    }

    if (check == 1) {
        int n = pos + 1;
        if (n > 0) {
            const unsigned char *src = (const unsigned char *)str;
            size_t j = 0;
            size_t nn = (size_t)n;
            while (j < nn) {
                size_t vl = __riscv_vsetvl_e8m1(nn - j);
                vuint8m1_t v = __riscv_vle8_v_u8m1(src + j, vl);
                __riscv_vse8_v_u8m1(dst + j, v, vl);
                j += vl;
            }
        }
    }
}
