/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1962
 * Dataset record id: teacher::codenet_46d0ba4ea1a24456_simple_seed::grounded_direct_v1
 * sample_id: codenet_46d0ba4ea1a24456_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int simple_seed(const int *maze, int R, int C) {
    int sum = 0;
    for (int i = 0; i < C; i++) {
        int cnt = 0;
        for (int j = 0; j < R; j++) {
            cnt += maze[j * C + i];
        }
        sum += (cnt > (R - cnt)) ? cnt : (R - cnt);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *maze, int R, int C)
{
    if (C <= 0) return 0;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = vzero;

    for (int i = 0; i < C; i += (int)vlmax) {
        size_t rem = (size_t)(C - i);
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        vint32m1_t vcnt = vzero;
        for (int j = 0; j < R; j++) {
            const int32_t *row_ptr = (const int32_t *)(maze + j * C + i);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m, row_ptr, vlmax);
            v = __riscv_vmerge_vvm_i32m1(vzero, v, m, vlmax);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, v, vlmax);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vcnt, (int32_t)R, vlmax);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, vother, vlmax);
        vsum = __riscv_vadd_vv_i32m1_m(m, vsum, vmax, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
