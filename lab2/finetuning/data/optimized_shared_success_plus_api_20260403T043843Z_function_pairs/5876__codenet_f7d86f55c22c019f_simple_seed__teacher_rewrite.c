/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5876
 * Dataset record id: teacher::codenet_f7d86f55c22c019f_simple_seed::grounded_direct_v1
 * sample_id: codenet_f7d86f55c22c019f_simple_seed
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
void split_char_sums(const char *str, int size, int split, int *first_sum, int *second_sum) {
    int first = 0;
    int second = 0;
    for (int j = 0; j < size; ++j) {
        int v = (unsigned char)str[j];
        if (j < split) {
            first += v;
        } else {
            second += v;
        }
    }
    *first_sum = first;
    *second_sum = second;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_char_sums(const char *str, int size, int split, int *first_sum, int *second_sum)
{
    int first = 0;
    int second = 0;

    int n = size;
    if (n < 0) {
        n = 0;
    }

    int split_idx = split;
    if (split_idx < 0) {
        split_idx = 0;
    }
    if (split_idx > n) {
        split_idx = n;
    }

    const uint8_t *s = (const uint8_t *)str;
    const size_t vlmax = __riscv_vsetvl_e8m1((size_t)-1);
    const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, (size_t)1);

    if (split_idx > 0) {
        vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);
        int j = 0;
        while (j < split_idx) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(split_idx - j));
            vuint8m1_t v8 = __riscv_vle8_v_u8m1(s + j, vl);
            vuint16m2_t v16 = __riscv_vwaddu_vx_u16m2(v8, 0, vl);
            vuint32m4_t v32 = __riscv_vwaddu_vx_u32m4(v16, 0, vl);
            vacc = __riscv_vadd_vv_u32m4(vacc, v32, vl);
            j += (int)vl;
        }

        vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero, vlmax);
        uint32_t partial = 0;
        __riscv_vse32_v_u32m1(&partial, vred, (size_t)1);
        first = (int)partial;
    }

    if (split_idx < n) {
        vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);
        int j = split_idx;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - j));
            vuint8m1_t v8 = __riscv_vle8_v_u8m1(s + j, vl);
            vuint16m2_t v16 = __riscv_vwaddu_vx_u16m2(v8, 0, vl);
            vuint32m4_t v32 = __riscv_vwaddu_vx_u32m4(v16, 0, vl);
            vacc = __riscv_vadd_vv_u32m4(vacc, v32, vl);
            j += (int)vl;
        }

        vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero, vlmax);
        uint32_t partial = 0;
        __riscv_vse32_v_u32m1(&partial, vred, (size_t)1);
        second = (int)partial;
    }

    *first_sum = first;
    *second_sum = second;
}
