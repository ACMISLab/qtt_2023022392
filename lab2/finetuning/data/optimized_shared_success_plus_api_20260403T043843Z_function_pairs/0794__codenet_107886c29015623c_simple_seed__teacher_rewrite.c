/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0794
 * Dataset record id: teacher::codenet_107886c29015623c_simple_seed::grounded_direct_v1
 * sample_id: codenet_107886c29015623c_simple_seed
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
_Bool *simple_seed(_Bool *restrict vec, int size, int max_size)
{
    vec[1] = 0;
    vec[2] = 1;

    for (int i = 3; i < max_size; i += 2) {
        if (vec[i]) {
            for (int j = 2; i * j < size; ++j) {
                vec[i * j] = 0;
            }
        }
    }

    return vec;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool* simple_seed(_Bool *restrict vec, int size, int max_size)
{
    vec[1] = 0;
    vec[2] = 1;

    for (int i = 3; i < max_size; i += 2) {
        if (vec[i]) {
            int64_t s = (int64_t)size;
            int64_t il = (int64_t)i;
            int64_t j_limit64 = (s - 1) / il;
            if (j_limit64 < 2) {
                continue;
            }
            int j_limit = (int)j_limit64;

            int j = 2;
            while (j <= j_limit) {
                size_t avl = (size_t)(j_limit - j + 1);
                size_t vl = __riscv_vsetvl_e8m1(avl);

                vuint32m4_t vj = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), (uint32_t)j, vl);
                vuint32m4_t vidx = __riscv_vmul_vx_u32m4(vj, (uint32_t)i, vl);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsuxei32_v_u8m1((uint8_t *)vec, vidx, vzero, vl);

                j += (int)vl;
            }
        }
    }

    return vec;
}
