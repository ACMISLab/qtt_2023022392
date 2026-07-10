/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1722
 * Dataset record id: teacher::codenet_3d84b8436b7a7b73_simple_seed::grounded_direct_v1
 * sample_id: codenet_3d84b8436b7a7b73_simple_seed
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
int check(int x, int h, int w, const int *a, int ans) {
    if (x == h) {
        int vo = 0;
        for (int i = 0; i < w; i++) {
            int co = 0;
            for (int j = 0; j < h; j++) {
                co += a[j * w + i];
            }
            int other = h - co;
            vo += (co < other) ? co : other;
        }
        ans = (ans < vo) ? ans : vo;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(int x, int h, int w, const int *a, int ans)
{
    if (x == h) {
        int vo = 0;

        if (w > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)w);
            vint32m1_t vo_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

            for (int i = 0; i < w; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(w - i));
                vint32m1_t vco = __riscv_vmv_v_x_i32m1(0, vl);

                for (int j = 0; j < h; j++) {
                    const int *rowp = a + (size_t)j * (size_t)w + i;
                    vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)rowp, vl);
                    vco = __riscv_vadd_vv_i32m1(vco, vrow, vl);
                }

                vint32m1_t vh = __riscv_vmv_v_x_i32m1(h, vl);
                vint32m1_t vother = __riscv_vsub_vv_i32m1(vh, vco, vl);
                vint32m1_t vmin = __riscv_vmin_vv_i32m1(vco, vother, vl);

                vo_acc = __riscv_vadd_vv_i32m1(vo_acc, vmin, vl);
                i += (int)vl;
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(vo_acc, vzero, vlmax);
            vo = __riscv_vmv_x_s_i32m1_i32(v_red);
        }

        ans = (ans < vo) ? ans : vo;
    }
    return ans;
}
