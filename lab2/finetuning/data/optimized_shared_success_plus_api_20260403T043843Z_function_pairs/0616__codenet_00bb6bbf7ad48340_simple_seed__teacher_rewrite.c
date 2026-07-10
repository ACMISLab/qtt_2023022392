/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0616
 * Dataset record id: teacher::codenet_00bb6bbf7ad48340_simple_seed::grounded_direct_v1
 * sample_id: codenet_00bb6bbf7ad48340_simple_seed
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
void banishRightN(int *restrict field, int width, int i, int j, int n) {
    int base = i * width + j;
    for (int k = 0; k < n; ++k) {
        field[base + k] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void banishRightN(int *restrict field, int width, int i, int j, int n)
{
    int base = i * width + j;
    int32_t *ptr = (int32_t *)field + base;
    int k = 0;

    while (k < n) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - k));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(ptr + k, vz, vl);
        k += (int)vl;
    }
}
