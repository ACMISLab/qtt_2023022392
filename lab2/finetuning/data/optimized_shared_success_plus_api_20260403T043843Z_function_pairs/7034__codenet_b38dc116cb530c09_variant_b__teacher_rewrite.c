/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7034
 * Dataset record id: teacher::codenet_b38dc116cb530c09_variant_b::grounded_direct_v1
 * sample_id: codenet_b38dc116cb530c09_variant_b
 * split: val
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
int accumulate_block_2x2_histogram(const int *matrix, int rows, int cols,
                                   int block_rows, int block_cols,
                                   int *hist, int hist_size) {
    if (!matrix || !hist || rows < 2 || cols < 2 || hist_size <= 0) {
        return 0;
    }
    if (block_rows <= 0) {
        block_rows = 1;
    }
    if (block_cols <= 0) {
        block_cols = 1;
    }

    int updates = 0;
    for (int br = 0; br < rows - 1; br += block_rows) {
        int r_limit = br + block_rows;
        if (r_limit > rows) {
            r_limit = rows;
        }

        for (int bc = 0; bc < cols - 1; bc += block_cols) {
            int c_limit = bc + block_cols;
            if (c_limit > cols) {
                c_limit = cols;
            }

            for (int r = br; r + 1 < r_limit; ++r) {
                const int *row0 = matrix + r * cols;
                const int *row1 = row0 + cols;

                for (int c = bc; c + 1 < c_limit; ++c) {
                    int total = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
                    long long mag = (long long)total;
                    if (mag < 0) {
                        mag = -mag;
                    }
                    int bin = (int)(mag % hist_size);
                    hist[bin] += 1;
                    updates += 1;
                }
            }
        }
    }

    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_block_2x2_histogram(const int *matrix, int rows, int cols, int block_rows, int block_cols, int *hist, int hist_size)
{
    if (!matrix || !hist || rows < 2 || cols < 2 || hist_size <= 0) {
        return 0;
    }
    if (block_rows <= 0) {
        block_rows = 1;
    }
    if (block_cols <= 0) {
        block_cols = 1;
    }

    int updates = 0;

    for (int br = 0; br < rows - 1; br += block_rows) {
        int r_limit = br + block_rows;
        if (r_limit > rows) {
            r_limit = rows;
        }

        for (int bc = 0; bc < cols - 1; bc += block_cols) {
            int c_limit = bc + block_cols;
            if (c_limit > cols) {
                c_limit = cols;
            }

            for (int r = br; r + 1 < r_limit; ++r) {
                const int *row0 = matrix + r * cols;
                const int *row1 = row0 + cols;

                int c = bc;
                int remaining = (c_limit - 1) - c;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                    vint32m1_t v00 = __riscv_vle32_v_i32m1(row0 + c, vl);
                    vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + c + 1, vl);
                    vint32m1_t v10 = __riscv_vle32_v_i32m1(row1 + c, vl);
                    vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + c + 1, vl);

                    vint32m1_t vs = __riscv_vadd_vv_i32m1(v00, v01, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, v10, vl);
                    vs = __riscv_vadd_vv_i32m1(vs, v11, vl);

                    vbool32_t neg_mask = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
                    vint32m1_t neg = __riscv_vrsub_vx_i32m1(vs, 0, vl);
                    vint32m1_t mag_i = __riscv_vmerge_vvm_i32m1(vs, neg, neg_mask, vl);
                    vuint32m1_t mag_u = __riscv_vreinterpret_v_i32m1_u32m1(mag_i);
                    vuint32m1_t bins = __riscv_vremu_vx_u32m1(mag_u, (uint32_t)hist_size, vl);

                    vuint32m1_t ones = __riscv_vmv_v_x_u32m1(1, vl);
                    vbool32_t active = __riscv_vmsne_vx_u32m1_b32(ones, 0, vl);

                    while (__riscv_vcpop_m_b32(active, vl) != 0) {
                        size_t first = (size_t)__riscv_vfirst_m_b32(active, vl);
                        vuint32m1_t slid = __riscv_vslidedown_vx_u32m1(bins, first, vl);
                        uint32_t key = __riscv_vmv_x_s_u32m1_u32(slid);

                        vbool32_t eq = __riscv_vmseq_vx_u32m1_b32(bins, key, vl);
                        vbool32_t same = __riscv_vmand_mm_b32(active, eq, vl);
                        unsigned long cnt = __riscv_vcpop_m_b32(same, vl);

                        hist[(int)key] += (int)cnt;
                        active = __riscv_vmandn_mm_b32(active, same, vl);
                    }

                    updates += (int)vl;
                    c += (int)vl;
                    remaining -= (int)vl;
                }
            }
        }
    }

    return updates;
}
