/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5000
 * Dataset record id: teacher::codenet_c3daa83dfb34de19_simple_seed::grounded_direct_v1
 * sample_id: codenet_c3daa83dfb34de19_simple_seed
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
char *sort(char *restrict str, int len, int x) {
    int n = 0;
    while (str[n] != '\0') {
        ++n;
    }
    while (n < len) {
        str[n] = '0';
        ++n;
        str[n] = '\0';
    }
    if (x == 1) {
        for (int i = 0; i + 1 < n; ++i) {
            char left = str[i];
            char right = str[i + 1];
            if (left > right) {
                str[i] = right;
                str[i + 1] = left;
            }
        }
    }
    return str;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char * sort(char *restrict str, int len, int x)
{
    int n = 0;
    while (str[n] != '\0') {
        ++n;
    }

    if (len > n) {
        char *p = str + n;
        size_t fill = (size_t)(len - n);
        while (fill) {
            size_t vl = __riscv_vsetvl_e8m8(fill);
            vint8m8_t v = __riscv_vmv_v_x_i8m8('0', vl);
            __riscv_vse8_v_i8m8((int8_t *)p, v, vl);
            p += vl;
            fill -= vl;
        }
        str[len] = '\0';
        n = len;
    }

    if (x == 1) {
        for (int i = 0; i + 1 < n; ++i) {
            char left = str[i];
            char right = str[i + 1];
            if (left > right) {
                str[i] = right;
                str[i + 1] = left;
            }
        }
    }

    return str;
}
