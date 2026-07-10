/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1653
 * Dataset record id: teacher::codenet_3addfdd4489e3439_simple_seed::grounded_direct_v1
 * sample_id: codenet_3addfdd4489e3439_simple_seed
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
int addzero(const char *restrict str, int n, char *restrict out) {
    int len = 0;
    for (; str[len] != '\0'; ++len) {
    }

    int pad = (n > len) ? (n - len) : 0;
    int total = pad + len;

    for (int i = 0; i < total; ++i) {
        out[i] = (i < pad) ? '0' : str[i - pad];
    }
    out[total] = '\0';
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int addzero(const char *restrict str, int n, char *restrict out)
{
    int len = 0;
    while (str[len] != '\0') {
        ++len;
    }

    int pad = (n > len) ? (n - len) : 0;
    int total = pad + len;

    for (int i = 0; i < pad; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(pad - i));
        vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)'0', vl);
        __riscv_vse8_v_u8m1((uint8_t *)(out + i), vz, vl);
        i += (int)vl;
    }

    char *dst = out + pad;
    for (int j = 0; j < len; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(len - j));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(str + j), vl);
        __riscv_vse8_v_u8m1((uint8_t *)(dst + j), v, vl);
        j += (int)vl;
    }

    out[total] = '\0';
    return total;
}
