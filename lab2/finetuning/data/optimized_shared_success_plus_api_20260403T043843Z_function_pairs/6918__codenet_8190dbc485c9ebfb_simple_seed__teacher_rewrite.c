/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6918
 * Dataset record id: teacher::codenet_8190dbc485c9ebfb_simple_seed::grounded_direct_v1
 * sample_id: codenet_8190dbc485c9ebfb_simple_seed
 * split: val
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
void update_path_step(int *restrict map, int width, int *restrict X, int *restrict Y, int l, char d) {
    if (d == 'N') {
        *Y -= l;
    }
    if (d == 'E') {
        int row_base = (*Y) * width + *X;
        for (int i = 0; i <= l; ++i) {
            map[row_base + i] = 1;
        }
        *X += l;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_path_step(int *restrict map, int width, int *restrict X, int *restrict Y, int l, char d)
{
    if (d == 'N') {
        *Y -= l;
    }
    if (d == 'E') {
        int row_base = (*Y) * width + *X;
        int *dst = map + row_base;

        if (l >= 0) {
            size_t remaining = (size_t)l + 1u;
            size_t idx = 0;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m8(remaining);
                vint32m8_t vone = __riscv_vmv_v_x_i32m8(1, vl);
                __riscv_vse32_v_i32m8((int32_t *)(dst + idx), vone, vl);
                idx += vl;
                remaining -= vl;
            }
        }

        *X += l;
    }
}
