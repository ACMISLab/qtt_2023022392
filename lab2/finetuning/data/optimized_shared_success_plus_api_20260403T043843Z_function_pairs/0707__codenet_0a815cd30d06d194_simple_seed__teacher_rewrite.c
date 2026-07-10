/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0707
 * Dataset record id: teacher::codenet_0a815cd30d06d194_simple_seed::grounded_direct_v1
 * sample_id: codenet_0a815cd30d06d194_simple_seed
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
int simple_seed(int step, int r, int c, const int *s) {
    int ret = 0;
    if (step == r) {
        for (int j = 0; j < c; j++) {
            int t = 0;
            for (int i = 0; i < r; i++) {
                t += s[i * c + j];
            }
            ret += (t > (r - t)) ? t : (r - t);
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int step, int r, int c, const int *s)
{
    if (step != r || r <= 0 || c <= 0) return 0;

    const size_t c_u = (size_t)c;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vret = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (size_t j = 0; j < c_u; ) {
        const size_t vl = __riscv_vsetvl_e32m1(c_u - j);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        const size_t row_stride = c_u;
        const int32_t *row = (const int32_t *)s + j;
        for (int i = 0; i < r; ++i) {
            const vint32m1_t vrow = __riscv_vle32_v_i32m1(row, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
            row += row_stride;
        }

        const vint32m1_t vr = __riscv_vmv_v_x_i32m1(r, vl);
        const vint32m1_t vrt = __riscv_vsub_vv_i32m1(vr, vsum, vl);
        const vint32m1_t vmax = __riscv_vmax_vv_i32m1(vsum, vrt, vl);
        vret = __riscv_vadd_vv_i32m1(vret, vmax, vl);

        j += vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vret, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
