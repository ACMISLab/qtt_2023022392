/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6901
 * Dataset record id: teacher::codenet_7e0be498757b6b7e_simple_seed::grounded_direct_v1
 * sample_id: codenet_7e0be498757b6b7e_simple_seed
 * split: val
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
void dfs_leaf_update(int k, int R, int C, const int *a, int *ans) {
    if (k != R) return;

    int res = 0;
    for (int j = 0; j < C; ++j) {
        int upNum = 0;
        for (int i = 0; i < R; ++i) {
            if (a[i * C + j]) {
                ++upNum;
            }
        }
        int downNum = R - upNum;
        res += (upNum > downNum) ? upNum : downNum;
    }

    if (res > *ans) {
        *ans = res;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dfs_leaf_update(int k, int R, int C, const int *a, int *ans)
{
    if (k != R) return;

    size_t vlmax = __riscv_vsetvl_e32m4((size_t)C);
    vint32m4_t vres = __riscv_vmv_v_x_i32m4(0, vlmax);

    for (int j = 0; j < C;) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(C - j));
        vint32m4_t vcnt = __riscv_vmv_v_x_i32m4(0, vl);

        for (int i = 0; i < R; ++i) {
            const int32_t *row = (const int32_t *)(a + (size_t)i * (size_t)C + (size_t)j);
            vint32m4_t v = __riscv_vle32_v_i32m4(row, vl);
            vbool8_t nz = __riscv_vmsne_vx_i32m4_b8(v, 0, vl);
            vint32m4_t zero = __riscv_vmv_v_x_i32m4(0, vl);
            vint32m4_t inc = __riscv_vmerge_vxm_i32m4(zero, 1, nz, vl);
            vcnt = __riscv_vadd_vv_i32m4(vcnt, inc, vl);
        }

        vint32m4_t vr = __riscv_vmv_v_x_i32m4(R, vl);
        vint32m4_t vdown = __riscv_vsub_vv_i32m4(vr, vcnt, vl);
        vint32m4_t vbest = __riscv_vmax_vv_i32m4(vcnt, vdown, vl);
        vres = __riscv_vadd_vv_i32m4(vres, vbest, vl);
        j += (int)vl;
    }

    __riscv_vsetvl_e32m4(vlmax);
    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vres, z, vlmax);
    int res = __riscv_vmv_x_s_i32m1_i32(red);

    if (res > *ans) {
        *ans = res;
    }
}
