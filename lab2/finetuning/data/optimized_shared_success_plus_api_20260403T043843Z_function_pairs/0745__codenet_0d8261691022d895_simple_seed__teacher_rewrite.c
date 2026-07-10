/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0745
 * Dataset record id: teacher::codenet_0d8261691022d895_simple_seed::grounded_direct_v1
 * sample_id: codenet_0d8261691022d895_simple_seed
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
void sieve_mark(unsigned char *restrict pr, int MAX) {
    for (int i = 0; i * i < MAX; ++i) {
        if (i > 1 && pr[i]) {
            for (int j = i * i; j <= MAX; j += i) {
                pr[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(unsigned char *restrict pr, int MAX)
{
    for (int i = 0; (int64_t)i * (int64_t)i < (int64_t)MAX; ++i) {
        if (i > 1 && pr[i]) {
            uint8_t *pr8 = (uint8_t *)pr;
            const ptrdiff_t stride = (ptrdiff_t)i;
            int j = i * i;
            int rem = (MAX - j) / i + 1;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)rem);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1(pr8 + j, stride, vz, vl);
                j += (int)vl * i;
                rem -= (int)vl;
            }
        }
    }
}
