/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3193
 * Dataset record id: teacher::codenet_78f9ef394ff97827_simple_seed::grounded_direct_v1
 * sample_id: codenet_78f9ef394ff97827_simple_seed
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
void normalize_columns(int r, int c, int mp[r][c]) {
    for (int j = 0; j < c; j++) {
        int step = 0;
        for (int i = 0; i < r; i++) {
            if (mp[i][j]) {
                step++;
            }
        }
        if (step < r - step) {
            for (int i = 0; i < r; i++) {
                mp[i][j] = !mp[i][j];
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void normalize_columns(int r, int c, int mp[r][c])
{
    if (r <= 0 || c <= 0) return;

    for (int j = 0; j < c; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vl);

        for (int i = 0; i < r; i++) {
            const int32_t *rowp = (const int32_t *)&mp[i][j];
            vint32m1_t vx = __riscv_vle32_v_i32m1(rowp, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vx, 0, vl);
            vcnt = __riscv_vadd_vx_i32m1_m(m_nz, vcnt, 1, vl);
        }

        vint32m1_t v2cnt = __riscv_vadd_vv_i32m1(vcnt, vcnt, vl);
        vbool32_t m_inv = __riscv_vmslt_vx_i32m1_b32(v2cnt, r, vl);
        if (__riscv_vcpop_m_b32(m_inv, vl) != 0) {
            for (int i = 0; i < r; i++) {
                int32_t *rowp = (int32_t *)&mp[i][j];
                vint32m1_t vx = __riscv_vle32_v_i32m1(rowp, vl);
                vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vx, 0, vl);
                vint32m1_t vnot = __riscv_vmv_v_x_i32m1(0, vl);
                vnot = __riscv_vadd_vx_i32m1_m(m_zero, vnot, 1, vl);
                __riscv_vse32_v_i32m1_m(m_inv, rowp, vnot, vl);
            }
        }

        j += (int)vl;
    }
}
