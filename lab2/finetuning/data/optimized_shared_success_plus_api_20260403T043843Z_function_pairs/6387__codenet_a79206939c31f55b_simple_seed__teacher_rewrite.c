/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6387
 * Dataset record id: teacher::codenet_a79206939c31f55b_simple_seed::skeleton_first_v1
 * sample_id: codenet_a79206939c31f55b_simple_seed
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
void eratos(int n, _Bool *restrict array) {
    for (int i = 2; i * i < n; ++i) {
        _Bool active = array[i];
        for (int k = i * 2; k < n; k += i) {
            array[k] = active ? (_Bool)0 : array[k];
        }
    }
    array[1] = (_Bool)0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, _Bool *restrict array)
{
    if (n <= 0) {
        return;
    }

    unsigned char *restrict bytes = (unsigned char *)array;

    for (int i = 2; (int64_t)i * (int64_t)i < (int64_t)n; ++i) {
        if (!bytes[i]) {
            continue;
        }

        int k = i * 2;
        ptrdiff_t stride_bytes = (ptrdiff_t)i;

        while (k < n) {
            size_t remaining = (size_t)(n - k);
            size_t avl = (remaining + (size_t)i - 1u) / (size_t)i;
            size_t vl = __riscv_vsetvl_e8m1(avl);

            vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)(bytes + k), stride_bytes, vz, vl);

            k += (int)(vl * (size_t)i);
        }
    }

    if (n > 1) {
        bytes[1] = (unsigned char)0;
    }
}
