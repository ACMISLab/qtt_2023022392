/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6753
 * Dataset record id: teacher::codenet_3cde7309442a636d_simple_seed::grounded_direct_v1
 * sample_id: codenet_3cde7309442a636d_simple_seed
 * split: val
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
void clear_multiples(int *p, int max) {
    int i = 2;
    int limit = max * 2;
    while (i <= max) {
        if (p[i] != 0) {
            int j = i + i;
            while (j <= limit) {
                p[j] = 0;
                j += i;
            }
        }
        ++i;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_multiples(int *p, int max)
{
    int i = 2;
    int limit = max * 2;

    while (i <= max) {
        if (p[i] != 0) {
            int j = i + i;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

            while (j <= limit) {
                size_t avl = (size_t)((limit - j) / i + 1);
                size_t vl = __riscv_vsetvl_e32m1(avl);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(p + j), stride_bytes, vz, vl);
                j += (int)vl * i;
            }
        }
        ++i;
    }
}
