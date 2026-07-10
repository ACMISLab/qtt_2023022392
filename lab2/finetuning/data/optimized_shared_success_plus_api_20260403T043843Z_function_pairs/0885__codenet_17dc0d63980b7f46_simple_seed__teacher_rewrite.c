/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0885
 * Dataset record id: teacher::codenet_17dc0d63980b7f46_simple_seed::grounded_direct_v1
 * sample_id: codenet_17dc0d63980b7f46_simple_seed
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
void sieve_mark(long num, unsigned char *Prime) {
    for (long i = 2; i <= num / i; ++i) {
        if (Prime[i]) {
            for (long j = i + i; j <= num; j += i) {
                Prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(long num, unsigned char *Prime)
{
    for (long i = 2; i <= num / i; ++i) {
        if (Prime[i]) {
            const ptrdiff_t stride = (ptrdiff_t)i;
            long j = i + i;
            while (j <= num) {
                size_t remaining = (size_t)((num - j) / i + 1);
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)(Prime + j), stride, vz, vl);
                j += (long)vl * i;
            }
        }
    }
}
