/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4005
 * Dataset record id: teacher::codenet_9a2f45eae123f039_variant_b::grounded_direct_v1
 * sample_id: codenet_9a2f45eae123f039_variant_b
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
void fuse_signed_patches(const int *grid, int *out, int rows, int cols) {
    if (!grid || !out || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int center = grid[idx];
            if (center == 0) {
                out[idx] = 0;
                continue;
            }

            int sum = center;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (dr == 0 && dc == 0) {
                        continue;
                    }
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int v = grid[nr * cols + nc];
                    if ((center > 0 && v > 0) || (center < 0 && v < 0)) {
                        sum += v;
                    }
                }
            }
            out[idx] = sum;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int anchor_col = -1;
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = out[idx];

            if (v == 0) {
                anchor_col = -1;
                continue;
            }

            if (anchor_col < 0) {
                anchor_col = c;
                continue;
            }

            int anchor_idx = r * cols + anchor_col;
            if ((out[anchor_idx] > 0 && v > 0) || (out[anchor_idx] < 0 && v < 0)) {
                out[anchor_idx] += v;
                out[idx] = 0;
            } else {
                anchor_col = c;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fuse_signed_patches(const int *grid, int *out, int rows, int cols)
{
    if (!grid || !out || rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int idx = r * cols + c;
                int center = grid[idx];
                if (center == 0) {
                    out[idx] = 0;
                    continue;
                }

                int sum = center;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if ((unsigned)nr >= (unsigned)rows) {
                        continue;
                    }
                    int nbase = nr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if (dr == 0 && dc == 0) {
                            continue;
                        }
                        if ((unsigned)nc >= (unsigned)cols) {
                            continue;
                        }

                        int v = grid[nbase + nc];
                        if ((center > 0 && v > 0) || (center < 0 && v < 0)) {
                            sum += v;
                        }
                    }
                }
                out[idx] = sum;
            }
        }
    } else {
        for (int r = 0; r < rows; ++r) {
            const int row_base = r * cols;

            if (r == 0 || r == rows - 1) {
                for (int c = 0; c < cols; ++c) {
                    int idx = row_base + c;
                    int center = grid[idx];
                    if (center == 0) {
                        out[idx] = 0;
                        continue;
                    }

                    int sum = center;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if ((unsigned)nr >= (unsigned)rows) {
                            continue;
                        }
                        int nbase = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (dr == 0 && dc == 0) {
                                continue;
                            }
                            if ((unsigned)nc >= (unsigned)cols) {
                                continue;
                            }
                            int v = grid[nbase + nc];
                            if ((center > 0 && v > 0) || (center < 0 && v < 0)) {
                                sum += v;
                            }
                        }
                    }
                    out[idx] = sum;
                }
                continue;
            }

            {
                int c = 0;
                for (; c < cols; c += cols - 1) {
                    int idx = row_base + c;
                    int center = grid[idx];
                    if (center == 0) {
                        out[idx] = 0;
                        continue;
                    }

                    int sum = center;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        int nbase = nr * cols;
                        for (int dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (dr == 0 && dc == 0) {
                                continue;
                            }
                            if ((unsigned)nc >= (unsigned)cols) {
                                continue;
                            }
                            int v = grid[nbase + nc];
                            if ((center > 0 && v > 0) || (center < 0 && v < 0)) {
                                sum += v;
                            }
                        }
                    }
                    out[idx] = sum;
                }
            }

            const int32_t *row_up = (const int32_t *)(grid + row_base - cols);
            const int32_t *row_mid = (const int32_t *)(grid + row_base);
            const int32_t *row_dn = (const int32_t *)(grid + row_base + cols);

            for (int c = 1; c < cols - 1;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

                vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_mid + c, vl);
                vint32m1_t vsum = vcenter;

                vbool32_t cpos = __riscv_vmsgt_vx_i32m1_b32(vcenter, 0, vl);
                vbool32_t cneg = __riscv_vmslt_vx_i32m1_b32(vcenter, 0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                const vint32m1_t vt_l = __riscv_vle32_v_i32m1(row_up + c - 1, vl);
                const vint32m1_t vt_c = __riscv_vle32_v_i32m1(row_up + c, vl);
                const vint32m1_t vt_r = __riscv_vle32_v_i32m1(row_up + c + 1, vl);
                const vint32m1_t vm_l = __riscv_vle32_v_i32m1(row_mid + c - 1, vl);
                const vint32m1_t vm_r = __riscv_vle32_v_i32m1(row_mid + c + 1, vl);
                const vint32m1_t vb_l = __riscv_vle32_v_i32m1(row_dn + c - 1, vl);
                const vint32m1_t vb_c = __riscv_vle32_v_i32m1(row_dn + c, vl);
                const vint32m1_t vb_r = __riscv_vle32_v_i32m1(row_dn + c + 1, vl);

                {
                    const vint32m1_t vnb = vt_l;
                    vbool32_t npos = __riscv_vmsgt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t nneg = __riscv_vmslt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t mpos = __riscv_vmand_mm_b32(cpos, npos, vl);
                    vbool32_t mneg = __riscv_vmand_mm_b32(cneg, nneg, vl);
                    vbool32_t mmatch = __riscv_vmor_mm_b32(mpos, mneg, vl);
                    vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vnb, mmatch, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vl);
                }
                {
                    const vint32m1_t vnb = vt_c;
                    vbool32_t npos = __riscv_vmsgt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t nneg = __riscv_vmslt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t mpos = __riscv_vmand_mm_b32(cpos, npos, vl);
                    vbool32_t mneg = __riscv_vmand_mm_b32(cneg, nneg, vl);
                    vbool32_t mmatch = __riscv_vmor_mm_b32(mpos, mneg, vl);
                    vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vnb, mmatch, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vl);
                }
                {
                    const vint32m1_t vnb = vt_r;
                    vbool32_t npos = __riscv_vmsgt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t nneg = __riscv_vmslt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t mpos = __riscv_vmand_mm_b32(cpos, npos, vl);
                    vbool32_t mneg = __riscv_vmand_mm_b32(cneg, nneg, vl);
                    vbool32_t mmatch = __riscv_vmor_mm_b32(mpos, mneg, vl);
                    vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vnb, mmatch, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vl);
                }
                {
                    const vint32m1_t vnb = vm_l;
                    vbool32_t npos = __riscv_vmsgt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t nneg = __riscv_vmslt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t mpos = __riscv_vmand_mm_b32(cpos, npos, vl);
                    vbool32_t mneg = __riscv_vmand_mm_b32(cneg, nneg, vl);
                    vbool32_t mmatch = __riscv_vmor_mm_b32(mpos, mneg, vl);
                    vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vnb, mmatch, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vl);
                }
                {
                    const vint32m1_t vnb = vm_r;
                    vbool32_t npos = __riscv_vmsgt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t nneg = __riscv_vmslt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t mpos = __riscv_vmand_mm_b32(cpos, npos, vl);
                    vbool32_t mneg = __riscv_vmand_mm_b32(cneg, nneg, vl);
                    vbool32_t mmatch = __riscv_vmor_mm_b32(mpos, mneg, vl);
                    vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vnb, mmatch, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vl);
                }
                {
                    const vint32m1_t vnb = vb_l;
                    vbool32_t npos = __riscv_vmsgt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t nneg = __riscv_vmslt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t mpos = __riscv_vmand_mm_b32(cpos, npos, vl);
                    vbool32_t mneg = __riscv_vmand_mm_b32(cneg, nneg, vl);
                    vbool32_t mmatch = __riscv_vmor_mm_b32(mpos, mneg, vl);
                    vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vnb, mmatch, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vl);
                }
                {
                    const vint32m1_t vnb = vb_c;
                    vbool32_t npos = __riscv_vmsgt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t nneg = __riscv_vmslt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t mpos = __riscv_vmand_mm_b32(cpos, npos, vl);
                    vbool32_t mneg = __riscv_vmand_mm_b32(cneg, nneg, vl);
                    vbool32_t mmatch = __riscv_vmor_mm_b32(mpos, mneg, vl);
                    vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vnb, mmatch, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vl);
                }
                {
                    const vint32m1_t vnb = vb_r;
                    vbool32_t npos = __riscv_vmsgt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t nneg = __riscv_vmslt_vx_i32m1_b32(vnb, 0, vl);
                    vbool32_t mpos = __riscv_vmand_mm_b32(cpos, npos, vl);
                    vbool32_t mneg = __riscv_vmand_mm_b32(cneg, nneg, vl);
                    vbool32_t mmatch = __riscv_vmor_mm_b32(mpos, mneg, vl);
                    vint32m1_t vadd = __riscv_vmerge_vvm_i32m1(vzero, vnb, mmatch, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vadd, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(out + row_base + c), vsum, vl);
                c += (int)vl;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        int anchor_col = -1;
        int anchor_val = 0;

        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            int v = out[idx];

            if (v == 0) {
                anchor_col = -1;
                continue;
            }

            if (anchor_col < 0) {
                anchor_col = c;
                anchor_val = v;
                continue;
            }

            if ((anchor_val > 0 && v > 0) || (anchor_val < 0 && v < 0)) {
                anchor_val += v;
                out[row_base + anchor_col] = anchor_val;
                out[idx] = 0;
            } else {
                anchor_col = c;
                anchor_val = v;
            }
        }
    }
}
