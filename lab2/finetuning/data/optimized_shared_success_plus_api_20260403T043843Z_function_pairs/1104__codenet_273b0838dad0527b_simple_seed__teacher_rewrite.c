/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1104
 * Dataset record id: teacher::codenet_273b0838dad0527b_simple_seed::grounded_direct_v1
 * sample_id: codenet_273b0838dad0527b_simple_seed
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
int column_majority_sum(int r, int c, const int a[r][c]) {
    int result = 0;
    for (int j = 0; j < c; j++) {
        int number = 0;
        for (int i = 0; i < r; i++) {
            if (a[i][j]) {
                number++;
            }
        }
        if (number < r - number) {
            number = r - number;
        }
        result += number;
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int column_majority_sum(int r, int c, const int a[r][c])
{
    if (r <= 0 || c <= 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int j = 0;
    while (j < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < r; ++i) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&a[i][j], vl);
            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vcount = __riscv_vadd_vx_i32m1_m(m, vcount, 1, vl);
        }

        vint32m1_t vother = __riscv_vrsub_vx_i32m1(vcount, r, vl);
        vint32m1_t vmaj = __riscv_vmax_vv_i32m1(vcount, vother, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vmaj, vl);
        j += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vres = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
