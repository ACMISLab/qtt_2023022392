/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5756
 * Dataset record id: teacher::codenet_ed14e3d630fd0d4c_simple_seed::grounded_direct_v1
 * sample_id: codenet_ed14e3d630fd0d4c_simple_seed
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
int simple_seed(const int *check_reverse, const int *cook_space, int height, int width) {
    int ret = 0;
    for (int x = 0; x < width; ++x) {
        int not_reverse = 0;
        for (int y = 0; y < height; ++y) {
            int cr = check_reverse[y] != 0;
            int cs = cook_space[y * width + x] != 0;
            if (cr != cs) {
                not_reverse++;
            }
        }
        int reversed = height - not_reverse;
        ret += (reversed > not_reverse) ? reversed : not_reverse;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const int *check_reverse, const int *cook_space, int height, int width)
{
    if (width <= 0 || height <= 0) return 0;

    int ret = 0;

    int x = 0;
    while (x < width) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(width - x));

        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);
        for (int y = 0; y < height; ++y) {
            const int *rowp = cook_space + (size_t)y * (size_t)width + (size_t)x;
            vint32m1_t v = __riscv_vle32_v_i32m1(rowp, vl);

            vbool32_t mm;
            if (check_reverse[y] != 0) {
                mm = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
            } else {
                mm = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            }
            vcnt = __riscv_vadd_vx_i32m1_m(mm, vcnt, 1, vl);
        }

        vint32m1_t vh = __riscv_vmv_v_x_i32m1(height, vl);
        vint32m1_t vreversed = __riscv_vsub_vv_i32m1(vh, vcnt, vl);
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(vcnt, vreversed, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vmax, vzero, vl);
        ret += __riscv_vmv_x_s_i32m1_i32(vsum);

        x += (int)vl;
    }

    return ret;
}
