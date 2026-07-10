/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6345
 * Dataset record id: teacher::codenet_6a711116caf2d3a7_simple_seed::skeleton_first_v1
 * sample_id: codenet_6a711116caf2d3a7_simple_seed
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
int simple_seed(int m, int n, const int maps[n][m]) {
    int tmp = 0;
    for (int i = 0; i < m; i++) {
        int rownum = 0;
        for (int j = 0; j < n; j++) {
            if (maps[j][i]) {
                rownum++;
            }
        }
        rownum = (rownum > (n - rownum)) ? rownum : (n - rownum);
        tmp += rownum;
    }
    return tmp;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(int m, int n, const int maps[n][m]) {
    int tmp = 0;
    for (int i = 0; i < m;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t cnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int j = 0; j < n; ++j) {
            const int32_t *rowp = (const int32_t *)&maps[j][i];
            vint32m1_t x = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(x, 0, vl);
            vint32m1_t inc =
                __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, nz, vl);
            cnt = __riscv_vadd_vv_i32m1(cnt, inc, vl);
        }

        vint32m1_t other = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(cnt, -1, vl), (int32_t)n, vl);
        vint32m1_t rownum = __riscv_vmax_vv_i32m1(cnt, other, vl);
        vint32m1_t red =
            __riscv_vredsum_vs_i32m1_i32m1(rownum, __riscv_vmv_v_x_i32m1(0, vl), vl);
        int32_t red0 = 0;
        __riscv_vse32_v_i32m1(&red0, red, __riscv_vsetvl_e32m1(1));
        tmp += (int)red0;

        i += (int)vl;
    }
    return tmp;
}
