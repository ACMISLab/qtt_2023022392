/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4264
 * Dataset record id: teacher::codenet_a3ea6c0d126ed9e8_simple_seed::grounded_direct_v1
 * sample_id: codenet_a3ea6c0d126ed9e8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void pad_left_zeros_copy(const int *src, int src_len, int l, int *dst) {
    int pad = l - src_len;
    for (int i = 0; i < l; ++i) {
        int j = i - pad;
        dst[i] = (j >= 0 && j < src_len) ? src[j] : 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void pad_left_zeros_copy(const int *src, int src_len, int l, int *dst)
{
    if (l <= 0) return;

    int32_t *dst32 = (int32_t *)dst;
    const int32_t *src32 = (const int32_t *)src;

    if (src_len <= 0) {
        int i = 0;
        while (i < l) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst32 + i, vz, vl);
            i += (int)vl;
        }
        return;
    }

    int pad = l - src_len;

    if (pad >= 0) {
        int i = 0;
        while (i < pad) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pad - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(dst32 + i, vz, vl);
            i += (int)vl;
        }

        int k = 0;
        while (k < src_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(src_len - k));
            vint32m1_t v = __riscv_vle32_v_i32m1(src32 + k, vl);
            __riscv_vse32_v_i32m1(dst32 + pad + k, v, vl);
            k += (int)vl;
        }
    } else {
        int start = -pad; /* src_len - l */
        int i = 0;
        while (i < l) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(src32 + start + i, vl);
            __riscv_vse32_v_i32m1(dst32 + i, v, vl);
            i += (int)vl;
        }
    }
}
