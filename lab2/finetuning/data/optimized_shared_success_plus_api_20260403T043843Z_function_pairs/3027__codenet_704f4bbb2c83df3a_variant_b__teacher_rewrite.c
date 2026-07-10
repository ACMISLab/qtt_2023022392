/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3027
 * Dataset record id: teacher::codenet_704f4bbb2c83df3a_variant_b::grounded_direct_v1
 * sample_id: codenet_704f4bbb2c83df3a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
int evolve_blocked_grid(float *grid, float *scratch, int rows, int cols, int depth) {
    if (grid == 0 || scratch == 0 || rows < 3 || cols < 3 || depth <= 0) {
        return 0;
    }

    for (int level = 0; level < depth; ++level) {
        float *src = (level & 1) ? scratch : grid;
        float *dst = (level & 1) ? grid : scratch;

        for (int r = 0; r < rows; ++r) {
            int left = r * cols;
            int right = left + cols - 1;
            dst[left] = src[left];
            dst[right] = src[right];
        }
        for (int c = 0; c < cols; ++c) {
            dst[c] = src[c];
            dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
        }

        for (int br = 1; br < rows - 1; br += 4) {
            int r_end = br + 4;
            if (r_end > rows - 1) {
                r_end = rows - 1;
            }
            for (int bc = 1; bc < cols - 1; bc += 4) {
                int c_end = bc + 4;
                if (c_end > cols - 1) {
                    c_end = cols - 1;
                }
                for (int r = br; r < r_end; ++r) {
                    int base = r * cols;
                    for (int c = bc; c < c_end; ++c) {
                        int idx = base + c;
                        float nsum = src[idx - cols] + src[idx + cols] + src[idx - 1] + src[idx + 1];
                        if (level < 3) {
                            dst[idx] = 0.5f * src[idx] + 0.125f * nsum;
                        } else if (level == 3) {
                            dst[idx] = src[idx] + 0.05f * (src[idx - 1] - src[idx + 1]);
                        } else {
                            dst[idx] = 0.7f * src[idx] + 0.075f * nsum;
                        }
                    }
                }
            }
        }
    }

    if (depth & 1) {
        int total = rows * cols;
        for (int i = 0; i < total; ++i) {
            grid[i] = scratch[i];
        }
    }

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evolve_blocked_grid(float *grid, float *scratch, int rows, int cols, int depth)
{
    if (grid == 0 || scratch == 0 || rows < 3 || cols < 3 || depth <= 0) {
        return 0;
    }

    int last_row = (rows - 1) * cols;

    for (int level = 0; level < depth; ++level) {
        float *src = (level & 1) ? scratch : grid;
        float *dst = (level & 1) ? grid : scratch;

        for (int r = 0; r < rows; ++r) {
            int left = r * cols;
            int right = left + cols - 1;
            dst[left] = src[left];
            dst[right] = src[right];
        }

        int c_top = 0;
        while (c_top < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c_top));
            vfloat32m1_t vtop = __riscv_vle32_v_f32m1(src + c_top, vl);
            vfloat32m1_t vbot = __riscv_vle32_v_f32m1(src + last_row + c_top, vl);
            __riscv_vse32_v_f32m1(dst + c_top, vtop, vl);
            __riscv_vse32_v_f32m1(dst + last_row + c_top, vbot, vl);
            c_top += (int)vl;
        }

        if (level < 3) {
            for (int r = 1; r < rows - 1; ++r) {
                float *src_row = src + r * cols;
                float *dst_row = dst + r * cols;
                float *src_up = src_row - cols;
                float *src_dn = src_row + cols;

                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                    vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(src_row + c, vl);
                    vfloat32m1_t vup = __riscv_vle32_v_f32m1(src_up + c, vl);
                    vfloat32m1_t vdn = __riscv_vle32_v_f32m1(src_dn + c, vl);
                    vfloat32m1_t vleft = __riscv_vle32_v_f32m1(src_row + c - 1, vl);
                    vfloat32m1_t vright = __riscv_vle32_v_f32m1(src_row + c + 1, vl);

                    vfloat32m1_t nsum = __riscv_vfadd_vv_f32m1(vup, vdn, vl);
                    nsum = __riscv_vfadd_vv_f32m1(nsum, vleft, vl);
                    nsum = __riscv_vfadd_vv_f32m1(nsum, vright, vl);

                    vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vcenter, 0.5f, vl);
                    vout = __riscv_vfmacc_vf_f32m1(vout, 0.125f, nsum, vl);
                    __riscv_vse32_v_f32m1(dst_row + c, vout, vl);

                    c += (int)vl;
                }
            }
        } else if (level == 3) {
            for (int r = 1; r < rows - 1; ++r) {
                float *src_row = src + r * cols;
                float *dst_row = dst + r * cols;

                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                    vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(src_row + c, vl);
                    vfloat32m1_t vleft = __riscv_vle32_v_f32m1(src_row + c - 1, vl);
                    vfloat32m1_t vright = __riscv_vle32_v_f32m1(src_row + c + 1, vl);

                    vfloat32m1_t vdiff = __riscv_vfmacc_vf_f32m1(vleft, -1.0f, vright, vl);
                    vfloat32m1_t vout = __riscv_vfmacc_vf_f32m1(vcenter, 0.05f, vdiff, vl);

                    __riscv_vse32_v_f32m1(dst_row + c, vout, vl);
                    c += (int)vl;
                }
            }
        } else {
            for (int r = 1; r < rows - 1; ++r) {
                float *src_row = src + r * cols;
                float *dst_row = dst + r * cols;
                float *src_up = src_row - cols;
                float *src_dn = src_row + cols;

                int c = 1;
                while (c < cols - 1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                    vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(src_row + c, vl);
                    vfloat32m1_t vup = __riscv_vle32_v_f32m1(src_up + c, vl);
                    vfloat32m1_t vdn = __riscv_vle32_v_f32m1(src_dn + c, vl);
                    vfloat32m1_t vleft = __riscv_vle32_v_f32m1(src_row + c - 1, vl);
                    vfloat32m1_t vright = __riscv_vle32_v_f32m1(src_row + c + 1, vl);

                    vfloat32m1_t nsum = __riscv_vfadd_vv_f32m1(vup, vdn, vl);
                    nsum = __riscv_vfadd_vv_f32m1(nsum, vleft, vl);
                    nsum = __riscv_vfadd_vv_f32m1(nsum, vright, vl);

                    vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(vcenter, 0.7f, vl);
                    vout = __riscv_vfmacc_vf_f32m1(vout, 0.075f, nsum, vl);
                    __riscv_vse32_v_f32m1(dst_row + c, vout, vl);

                    c += (int)vl;
                }
            }
        }
    }

    if (depth & 1) {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(scratch + i, vl);
            __riscv_vse32_v_f32m1(grid + i, v, vl);
            i += (int)vl;
        }
    }

    return rows * cols;
}
