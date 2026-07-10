/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3013
 * Dataset record id: teacher::codenet_6fc48e3355a603a4_simple_seed::grounded_direct_v1
 * sample_id: codenet_6fc48e3355a603a4_simple_seed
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
void move_segment_to_end(int *data, int n, int pos, int c, int *tmp) {
    for (int i = 0; i < c; ++i) {
        tmp[i] = data[pos + i];
    }
    for (int i = pos; i < n - c; ++i) {
        data[i] = data[i + c];
    }
    for (int i = 0; i < c; ++i) {
        data[n - c + i] = tmp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_segment_to_end(int *data, int n, int pos, int c, int *tmp)
{
    int32_t *data32 = (int32_t *)data;
    int32_t *tmp32 = (int32_t *)tmp;

    {
        const int32_t *src = data32 + pos;
        int32_t *dst = tmp32;
        int i = 0;
        while (i < c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
            __riscv_vse32_v_i32m1(dst + i, v, vl);
            i += (int)vl;
        }
    }

    {
        const int len2 = (n - c) - pos;
        const int32_t *src = data32 + pos + c;
        int32_t *dst = data32 + pos;
        int i = 0;
        while (i < len2) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len2 - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
            __riscv_vse32_v_i32m1(dst + i, v, vl);
            i += (int)vl;
        }
    }

    {
        const int32_t *src = tmp32;
        int32_t *dst = data32 + (n - c);
        int i = 0;
        while (i < c) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
            vint32m1_t v = __riscv_vle32_v_i32m1(src + i, vl);
            __riscv_vse32_v_i32m1(dst + i, v, vl);
            i += (int)vl;
        }
    }
}
