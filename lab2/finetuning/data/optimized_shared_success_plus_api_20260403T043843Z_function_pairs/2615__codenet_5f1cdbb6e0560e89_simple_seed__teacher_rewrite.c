/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2615
 * Dataset record id: teacher::codenet_5f1cdbb6e0560e89_simple_seed::grounded_direct_v1
 * sample_id: codenet_5f1cdbb6e0560e89_simple_seed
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
char *pad_left_zeros(const char *restrict num, int cnt, char *restrict out) {
    int size = 0;
    while (num[size] != '\0') {
        ++size;
    }

    int out_len = (cnt > size) ? cnt : size;
    int pad = out_len - size;

    for (int i = 0; i < out_len; ++i) {
        out[i] = (i < pad) ? '0' : num[i - pad];
    }
    out[out_len] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *pad_left_zeros(const char *restrict num, int cnt, char *restrict out)
{
    int size = 0;
    while (num[size] != '\0') {
        ++size;
    }

    int out_len = (cnt > size) ? cnt : size;
    int pad = out_len - size;

    int i = 0;
    while (i < pad) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(pad - i));
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8((unsigned char)'0', vl);
        __riscv_vse8_v_u8m8((unsigned char *)out + i, vz, vl);
        i += (int)vl;
    }

    int j = 0;
    while (j < size) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(size - j));
        vuint8m8_t vn = __riscv_vle8_v_u8m8((const unsigned char *)num + j, vl);
        __riscv_vse8_v_u8m8((unsigned char *)out + pad + j, vn, vl);
        j += (int)vl;
    }

    out[out_len] = '\0';
    return out;
}
