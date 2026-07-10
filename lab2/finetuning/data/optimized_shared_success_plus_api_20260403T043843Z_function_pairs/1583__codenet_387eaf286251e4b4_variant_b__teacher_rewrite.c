/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1583
 * Dataset record id: teacher::codenet_387eaf286251e4b4_variant_b::grounded_direct_v1
 * sample_id: codenet_387eaf286251e4b4_variant_b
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
void prune_block_multiples(const int *matrix, unsigned char *keep, int rows, int cols, int block_rows, int block_cols) {
    if (matrix == 0 || keep == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        keep[i] = matrix[i] > 1 ? 1u : 0u;
    }

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int pivot_idx = r * cols + c;
                    if (keep[pivot_idx] == 0u) {
                        continue;
                    }

                    int pivot = matrix[pivot_idx];
                    int rr = r;
                    while (rr < r_end) {
                        int cc = (rr == r) ? (c + 1) : bc;
                        while (cc < c_end) {
                            int idx = rr * cols + cc;
                            if (keep[idx] != 0u) {
                                int value = matrix[idx];
                                if (value > pivot && value % pivot == 0) {
                                    keep[idx] = 0u;
                                }
                            }
                            ++cc;
                        }
                        ++rr;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prune_block_multiples(const int *matrix, unsigned char *keep, int rows, int cols, int block_rows, int block_cols)
{
    if (matrix == 0 || keep == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        return;
    }

    int total = rows * cols;
    if (total > 0) {
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(total - i));
            vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(matrix + i), vl);
            vbool8_t m_gt1 = __riscv_vmsgt_vx_i32m4_b8(v, 1, vl);
            vuint8m1_t vkeep =
                __riscv_vmerge_vxm_u8m1(__riscv_vmv_v_x_u8m1(0, vl), 1, m_gt1, vl);
            __riscv_vse8_v_u8m1((uint8_t *)(keep + i), vkeep, vl);
            i += (int)vl;
        }
    }

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int pivot_idx = r * cols + c;
                    if (keep[pivot_idx] == 0u) {
                        continue;
                    }

                    int pivot = matrix[pivot_idx];
                    int rr = r;
                    while (rr < r_end) {
                        int cc = (rr == r) ? (c + 1) : bc;
                        int row_base = rr * cols;
                        while (cc < c_end) {
                            int idx = row_base + cc;
                            size_t vl = __riscv_vsetvl_e32m4((size_t)(c_end - cc));

                            vuint8m1_t vkeep = __riscv_vle8_v_u8m1((const uint8_t *)(keep + idx), vl);
                            vbool8_t m_keep = __riscv_vmsne_vx_u8m1_b8(vkeep, 0, vl);

                            vint32m4_t vval =
                                __riscv_vle32_v_i32m4((const int32_t *)(matrix + idx), vl);
                            vbool8_t m_gt = __riscv_vmsgt_vx_i32m4_b8(vval, pivot, vl);
                            vint32m4_t vrem = __riscv_vrem_vx_i32m4(vval, pivot, vl);
                            vbool8_t m_rem0 = __riscv_vmseq_vx_i32m4_b8(vrem, 0, vl);

                            vbool8_t m_kill = __riscv_vmand_mm_b8(m_keep, m_gt, vl);
                            m_kill = __riscv_vmand_mm_b8(m_kill, m_rem0, vl);

                            vkeep = __riscv_vmerge_vxm_u8m1(vkeep, 0, m_kill, vl);
                            __riscv_vse8_v_u8m1((uint8_t *)(keep + idx), vkeep, vl);

                            cc += (int)vl;
                        }
                        ++rr;
                    }
                }
            }
        }
    }
}
