/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4292
 * Dataset record id: teacher::codenet_a4c4db2b9b84d033_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4c4db2b9b84d033_simple_seed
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
void mark_composites(int max, _Bool *restrict prime) {
    for (int i = 2; i < max; ++i) {
        if (prime[i]) {
            for (int j = i + i; j < max; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int max, _Bool *restrict prime)
{
    unsigned char *p = (unsigned char *)prime;

    for (int i = 2; i < max; ++i) {
        if (prime[i]) {
            const __PTRDIFF_TYPE__ byte_stride = (__PTRDIFF_TYPE__)i;
            int j = i + i;
            while (j < max) {
                int rem = max - j;
                __SIZE_TYPE__ avl = (((__SIZE_TYPE__)rem) + (__SIZE_TYPE__)i - 1) / (__SIZE_TYPE__)i;
                __SIZE_TYPE__ vl = __riscv_vsetvl_e8m1(avl);

                vuint8m1_t vz = __riscv_vmv_v_x_u8m1((unsigned char)0, vl);
                __riscv_vsse8_v_u8m1(p + j, byte_stride, vz, vl);

                __SIZE_TYPE__ step = vl * (__SIZE_TYPE__)i;
                j += (int)step;
            }
        }
    }
}
