/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2532
 * Dataset record id: teacher::codenet_5b32b3ecb36f3e9a_variant_b::grounded_direct_v1
 * sample_id: codenet_5b32b3ecb36f3e9a_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int checkerboard_block_relax(float *grid, int rows, int cols, int max_iter, float tol)
{
    if (grid == 0 || rows < 3 || cols < 3 || max_iter <= 0) {
        return 0;
    }

    int iter = 0;
    while (iter < max_iter) {
        int converged = 1;
        int phase = 0;

        while (phase < 2) {
            int br = 1;
            while (br < rows - 1) {
                int bc = 1;
                int r_stop = br + 8;
                if (r_stop > rows - 1) {
                    r_stop = rows - 1;
                }

                while (bc < cols - 1) {
                    int c_stop = bc + 8;
                    if (c_stop > cols - 1) {
                        c_stop = cols - 1;
                    }

                    int r = br;
                    while (r < r_stop) {
                        int c = bc;
                        while (c < c_stop) {
                            if (((r + c) & 1) == phase) {
                                int idx = r * cols + c;
                                float updated =
                                    0.25f * (grid[idx - cols] + grid[idx + cols] +
                                             grid[idx - 1] + grid[idx + 1]);
                                float diff = updated - grid[idx];
                                if (diff < 0.0f) {
                                    diff = -diff;
                                }
                                if (diff > tol) {
                                    converged = 0;
                                }
                                grid[idx] = updated;
                            }
                            c++;
                        }
                        r++;
                    }
                    bc += 8;
                }
                br += 8;
            }
            phase++;
        }

        iter++;
        if (converged) {
            break;
        }
    }

    return iter;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int checkerboard_block_relax(float *grid, int rows, int cols, int max_iter, float tol)
{
    if (grid == 0 || rows < 3 || cols < 3 || max_iter <= 0) {
        return 0;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)2 * (ptrdiff_t)sizeof(float);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    const vint32m1_t vzero_i32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    int iter = 0;
    while (iter < max_iter) {
        vint32m1_t vviol = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int phase = 0; phase < 2; ++phase) {
            for (int r = 1; r < rows - 1; ++r) {
                int c_start = (((phase ^ (r & 1)) == 0) ? 2 : 1);
                if (c_start >= cols - 1) {
                    continue;
                }

                int count = ((cols - 2 - c_start) >> 1) + 1;
                float *row = grid + (size_t)r * (size_t)cols + (size_t)c_start;

                for (int idx = 0; idx < count; idx += (int)vlmax) {
                    int remaining = count - idx;
                    size_t chunk = (remaining < (int)vlmax) ? (size_t)remaining : vlmax;
                    vbool32_t mvalid = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);

                    float *base = row + (size_t)(idx * 2);

                    vfloat32m1_t v_center = __riscv_vlse32_v_f32m1_m(mvalid, base, stride_bytes, vlmax);
                    vfloat32m1_t v_up = __riscv_vlse32_v_f32m1_m(mvalid, base - cols, stride_bytes, vlmax);
                    vfloat32m1_t v_down = __riscv_vlse32_v_f32m1_m(mvalid, base + cols, stride_bytes, vlmax);
                    vfloat32m1_t v_left = __riscv_vlse32_v_f32m1_m(mvalid, base - 1, stride_bytes, vlmax);
                    vfloat32m1_t v_right = __riscv_vlse32_v_f32m1_m(mvalid, base + 1, stride_bytes, vlmax);

                    vfloat32m1_t vsum = __riscv_vfadd_vv_f32m1(v_up, v_down, vlmax);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, v_left, vlmax);
                    vsum = __riscv_vfadd_vv_f32m1(vsum, v_right, vlmax);
                    vfloat32m1_t v_updated = __riscv_vfmul_vf_f32m1(vsum, 0.25f, vlmax);

                    vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(v_updated, v_center, vlmax);
                    vfloat32m1_t vabs = __riscv_vfsgnjx_vv_f32m1(vdiff, vdiff, vlmax);

                    vbool32_t mviol = __riscv_vmfgt_vf_f32m1_b32(vabs, tol, vlmax);
                    mviol = __riscv_vmand_mm_b32(mvalid, mviol, vlmax);

                    __riscv_vsse32_v_f32m1_m(mvalid, base, stride_bytes, v_updated, vlmax);

                    vint32m1_t vincr = __riscv_vmerge_vvm_i32m1(vzero_i32, vone, mviol, vlmax);
                    vviol = __riscv_vadd_vv_i32m1(vviol, vincr, vlmax);
                }
            }
        }

        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vviol, vzero_i32, vlmax);
        int32_t lane0[1];
        __riscv_vse32_v_i32m1(lane0, vred, 1);

        int converged = (lane0[0] == 0);
        iter++;
        if (converged) {
            break;
        }
    }

    return iter;
}
