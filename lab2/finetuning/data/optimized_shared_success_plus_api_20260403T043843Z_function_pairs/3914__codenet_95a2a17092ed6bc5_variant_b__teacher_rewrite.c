/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3914
 * Dataset record id: teacher::codenet_95a2a17092ed6bc5_variant_b::grounded_direct_v1
 * sample_id: codenet_95a2a17092ed6bc5_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int mark_dense_cells_3x3(const int *matrix, int rows, int cols, int threshold, int *flags) {
    if (!matrix || !flags || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        flags[i] = 0;
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    sum += matrix[base + c + dc];
                }
            }

            int center = matrix[r * cols + c];
            if (sum - center >= threshold) {
                flags[r * cols + c] = 1;
            }
        }
    }

    int ret = 0;
    for (int i = 0; i < total; ++i) {
        if (flags[i]) {
            ret++;
        }
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_dense_cells_3x3(const int *matrix, int rows, int cols, int threshold, int *flags) {
    if (!matrix || !flags || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    int z = 0;
    while (z < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - z));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(flags + z), vzero, vl);
        z += (int)vl;
    }

    int inner_cols = cols - 2;

    for (int r = 1; r < rows - 1; ++r) {
        int done = 0;
        int c = 1;

        while (done < inner_cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - done));

            const int32_t *row0 = (const int32_t *)(matrix + (r - 1) * cols + (c - 1));
            const int32_t *row1 = (const int32_t *)(matrix + r * cols + (c - 1));
            const int32_t *row2 = (const int32_t *)(matrix + (r + 1) * cols + (c - 1));

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row0, vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + 1, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + 2, vl);

            vint32m1_t v10 = __riscv_vle32_v_i32m1(row1, vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + 1, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + 2, vl);

            vint32m1_t v20 = __riscv_vle32_v_i32m1(row2, vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + 1, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + 2, vl);

            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v00, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v01, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

            int base_idx = r * cols + c;
            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vsum, v11, vl);
            vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vdiff, threshold, vl);
            vbool32_t m_ge = __riscv_vmnot_m_b32(m_lt, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vzero, 1, m_ge, vl);
            __riscv_vse32_v_i32m1((int32_t *)(flags + base_idx), vflag, vl);

            done += (int)vl;
            c += (int)vl;
        }
    }

    int ret = 0;
    int idx = 0;
    size_t vlc = __riscv_vsetvl_e32m1((size_t)total);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlc);

    for (; idx + (int)vlc <= total; idx += (int)vlc) {
        vint32m1_t vf = __riscv_vle32_v_i32m1((const int32_t *)(flags + idx), vlc);
        vacc = __riscv_vadd_vv_i32m1(vacc, vf, vlc);
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlc);
    ret = __riscv_vmv_x_s_i32m1_i32(vsum);

    for (; idx < total; ++idx) {
        ret += flags[idx];
    }
    return ret;
}
