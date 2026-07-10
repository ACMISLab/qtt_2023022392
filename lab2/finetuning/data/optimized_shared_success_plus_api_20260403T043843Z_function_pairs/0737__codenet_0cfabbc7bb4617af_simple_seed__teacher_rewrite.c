/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0737
 * Dataset record id: teacher::codenet_0cfabbc7bb4617af_simple_seed::grounded_direct_v1
 * sample_id: codenet_0cfabbc7bb4617af_simple_seed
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
void set(int max, int *ifnprime) {
    ifnprime[0] = 1;
    ifnprime[1] = 1;
    for (int i = 2; i * i <= max; ++i) {
        if (!ifnprime[i]) {
            int j = i * i;
            while (j <= max) {
                ifnprime[j] = 1;
                j += i;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void set(int max, int *ifnprime)
{
    ifnprime[0] = 1;
    ifnprime[1] = 1;

    for (int i = 2; i * i <= max; ++i) {
        if (!ifnprime[i]) {
            int j = i * i;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(*ifnprime);

            while (j <= max) {
                size_t remaining = (size_t)((max - j) / i + 1);
                size_t vl = __riscv_vsetvl_e32m1(remaining);

                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(ifnprime + j), stride_bytes, ones, vl);

                j += (int)(vl * (size_t)i);
            }
        }
    }
}
