/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5768
 * Dataset record id: teacher::codenet_eee66a8b13a2222d_simple_seed::grounded_direct_v1
 * sample_id: codenet_eee66a8b13a2222d_simple_seed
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
void simple_seed(int g[restrict static 5][5], int i, int j, int *restrict score, int *restrict ret)
{
    int num = g[i][j];
    int same = 0;
    int jj = j;
    while (jj < 5 && g[i][jj] == num) {
        same += 1;
        g[i][jj] = -1;
        jj += 1;
    }
    *score += num * same;
    *ret += 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int g[restrict static 5][5], int i, int j, int *restrict score, int *restrict ret)
{
    int num = g[i][j];
    int same = 0;

    if (j < 5) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(5 - j));
        int32_t *row = (int32_t *)&g[i][j];

        vint32m1_t v = __riscv_vle32_v_i32m1(row, vl);
        vbool32_t mism = __riscv_vmsne_vx_i32m1_b32(v, (int32_t)num, vl);

        long first_mism = __riscv_vfirst_m_b32(mism, vl);
        size_t k = (first_mism < 0) ? vl : (size_t)first_mism;
        same = (int)k;

        if (k) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vbool32_t mprefix = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)k, vl);

            vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1_m(mprefix, row, vneg1, vl);
        }
    }

    *score += num * same;
    *ret += 1;
}
