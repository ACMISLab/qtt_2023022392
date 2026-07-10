/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1615
 * Dataset record id: teacher::codenet_39807a5eb657dd43_simple_seed::grounded_direct_v1
 * sample_id: codenet_39807a5eb657dd43_simple_seed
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
void era(unsigned char *restrict array, int max) {
    if (max > 0) array[0] = 0;
    if (max > 1) array[1] = 0;

    for (int i = 2; i < max; ++i) {
        array[i] = 1;
    }

    for (int i = 2; i <= max / i; ++i) {
        unsigned char is_prime = array[i];
        for (int j = i * i; j < max; j += i) {
            array[j] = is_prime ? 0 : array[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void era(unsigned char *restrict array, int max)
{
    if (max <= 0) return;
    array[0] = 0;
    if (max > 1) array[1] = 0;

    int i = 2;
    while (i < max) {
        unsigned long vl = __riscv_vsetvl_e8m1((unsigned long)(max - i));
        vuint8m1_t vones = __riscv_vmv_v_x_u8m1((unsigned char)1, vl);
        __riscv_vse8_v_u8m1(array + i, vones, vl);
        i += (int)vl;
    }

    for (int p = 2; p <= max / p; ++p) {
        if (array[p] == 0) continue;

        int j = p * p;
        while (j < max) {
            int remain = max - j;
            unsigned long cnt = (unsigned long)((remain + p - 1) / p);
            unsigned long vl = __riscv_vsetvl_e8m1(cnt);
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((unsigned char)0, vl);
            __riscv_vsse8_v_u8m1(array + j, (long)p, vzero, vl);
            j += (int)(vl * (unsigned long)p);
        }
    }
}
