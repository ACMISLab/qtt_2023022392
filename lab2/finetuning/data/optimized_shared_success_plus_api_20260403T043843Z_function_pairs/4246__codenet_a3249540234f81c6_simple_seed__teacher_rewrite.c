/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4246
 * Dataset record id: teacher::codenet_a3249540234f81c6_simple_seed::grounded_direct_v1
 * sample_id: codenet_a3249540234f81c6_simple_seed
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
int count_zeros(int r, int c, const int data[r][c]) {
    int res = 0;
    for (int i = 0; i < r; i++) {
        for (int j = 0; j < c; j++) {
            if (data[i][j] == 0) {
                res++;
            }
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_zeros(int r, int c, const int data[r][c])
{
    if (r <= 0 || c <= 0) {
        return 0;
    }

    const int *p = &data[0][0];
    size_t n = (size_t)r * (size_t)c;

    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - idx);
        vint32m1_t v = __riscv_vle32_v_i32m1(p + idx, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, inc, vl);

        idx += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
