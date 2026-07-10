/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0724
 * Dataset record id: teacher::codenet_0baff6abd87bb865_simple_seed::grounded_direct_v1
 * sample_id: codenet_0baff6abd87bb865_simple_seed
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
int process_chain4_columns(int n, int puzzle[restrict static 4][n]) {
    int ret = 0;
    for (int j = 0; j < n; ++j) {
        const int v0 = puzzle[0][j];
        const int v1 = puzzle[1][j];
        if (v0 == v1) {
            ret += 4 * v0;
            puzzle[0][j] = -1;
            puzzle[1][j] = -1;
            puzzle[2][j] = -1;
            puzzle[3][j] = -1;
        } else {
            ret += 4 * v1;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int process_chain4_columns(int n, int puzzle[restrict static 4][n])
{
    if (n <= 0) return 0;

    const size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);

    int j = 0;
    for (; j + (int)vl <= n; j += (int)vl) {
        const int32_t *p0 = (const int32_t *)(puzzle[0] + j);
        const int32_t *p1 = (const int32_t *)(puzzle[1] + j);

        const vint32m1_t v0 = __riscv_vle32_v_i32m1(p0, vl);
        const vint32m1_t v1 = __riscv_vle32_v_i32m1(p1, vl);
        const vbool32_t eq = __riscv_vmseq_vv_i32m1_b32(v0, v1, vl);

        const vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(v1, v0, eq, vl);
        const vint32m1_t vcontrib = __riscv_vsll_vx_i32m1(vsel, 2, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vcontrib, vl);

        __riscv_vse32_v_i32m1_m(eq, (int32_t *)(puzzle[0] + j), vneg1, vl);
        __riscv_vse32_v_i32m1_m(eq, (int32_t *)(puzzle[1] + j), vneg1, vl);
        __riscv_vse32_v_i32m1_m(eq, (int32_t *)(puzzle[2] + j), vneg1, vl);
        __riscv_vse32_v_i32m1_m(eq, (int32_t *)(puzzle[3] + j), vneg1, vl);
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
    const size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t partial = 0;
    __riscv_vse32_v_i32m1(&partial, vred, vl1);
    int ret = (int)partial;

    for (; j < n; ++j) {
        const int v0s = puzzle[0][j];
        const int v1s = puzzle[1][j];
        if (v0s == v1s) {
            ret += 4 * v0s;
            puzzle[0][j] = -1;
            puzzle[1][j] = -1;
            puzzle[2][j] = -1;
            puzzle[3][j] = -1;
        } else {
            ret += 4 * v1s;
        }
    }

    return ret;
}
