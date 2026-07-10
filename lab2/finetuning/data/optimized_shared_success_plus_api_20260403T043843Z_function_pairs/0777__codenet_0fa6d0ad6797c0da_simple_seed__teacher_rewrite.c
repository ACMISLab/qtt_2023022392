/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0777
 * Dataset record id: teacher::codenet_0fa6d0ad6797c0da_simple_seed::grounded_direct_v1
 * sample_id: codenet_0fa6d0ad6797c0da_simple_seed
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
void mark_composites(int pMAX, unsigned char *restrict is_prim) {
    if (pMAX > 1) {
        is_prim[1] = 0;
    }
    for (int i = 2; i < pMAX; ++i) {
        if (is_prim[i]) {
            for (int j = i + i; j < pMAX; j += i) {
                is_prim[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int pMAX, unsigned char *restrict is_prim)
{
    if (pMAX > 1) {
        is_prim[1] = 0;
    }

    for (int i = 2; i < pMAX; ++i) {
        if (is_prim[i]) {
            int j = i + i;
            if (j >= pMAX) {
                continue;
            }

            uint8_t *base = (uint8_t *)is_prim + (ptrdiff_t)j;
            ptrdiff_t stride = (ptrdiff_t)i;
            size_t remaining = (size_t)(((pMAX - 1) - j) / i + 1);

            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(base, stride, vz, vl);

                base += stride * (ptrdiff_t)vl;
                remaining -= vl;
            }
        }
    }
}
