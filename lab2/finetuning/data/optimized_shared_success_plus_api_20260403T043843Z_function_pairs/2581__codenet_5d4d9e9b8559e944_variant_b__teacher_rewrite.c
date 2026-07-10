/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2581
 * Dataset record id: teacher::codenet_5d4d9e9b8559e944_variant_b::grounded_direct_v1
 * sample_id: codenet_5d4d9e9b8559e944_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int partition_block_positions_by_sum(const float *matrix, int rows, int cols,
                                     int block_h, int block_w,
                                     int *positions, int low, int high) {
    if (!matrix || !positions || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return low;
    }
    if (low < 0) {
        low = 0;
    }
    if (high < low) {
        return low;
    }

    int pivot_pos = positions[high];
    int pivot_r = pivot_pos / cols;
    int pivot_c = pivot_pos % cols;
    float pivot_sum = 1.0e30f;

    if (pivot_r >= 0 && pivot_c >= 0 && pivot_r + block_h <= rows && pivot_c + block_w <= cols) {
        pivot_sum = 0.0f;
        for (int br = 0; br < block_h; ++br) {
            int base = (pivot_r + br) * cols + pivot_c;
            for (int bc = 0; bc < block_w; ++bc) {
                pivot_sum += matrix[base + bc];
            }
        }
    }

    int i = low - 1;
    for (int j = low; j < high; ++j) {
        int pos = positions[j];
        int r = pos / cols;
        int c = pos % cols;
        float block_sum = 1.0e30f;

        if (r >= 0 && c >= 0 && r + block_h <= rows && c + block_w <= cols) {
            block_sum = 0.0f;
            for (int br = 0; br < block_h; ++br) {
                int base = (r + br) * cols + c;
                for (int bc = 0; bc < block_w; ++bc) {
                    block_sum += matrix[base + bc];
                }
            }
        }

        if (block_sum <= pivot_sum) {
            ++i;
            int tmp2 = positions[i];
            positions[i] = positions[j];
            positions[j] = tmp2;
        }
    }

    int tmp = positions[i + 1];
    positions[i + 1] = positions[high];
    positions[high] = tmp;
    return i + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int partition_block_positions_by_sum(const float *matrix, int rows, int cols, int block_h, int block_w, int *positions, int low, int high)
{
    if (!matrix || !positions || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return low;
    }
    if (low < 0) {
        low = 0;
    }
    if (high < low) {
        return low;
    }

    int pivot_pos = positions[high];
    int pivot_r = pivot_pos / cols;
    int pivot_c = pivot_pos % cols;
    float pivot_sum = 1.0e30f;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    if (pivot_r >= 0 && pivot_c >= 0 && pivot_r + block_h <= rows && pivot_c + block_w <= cols) {
        vfloat32m1_t vacc = vzero;
        for (int br = 0; br < block_h; ++br) {
            int base = (pivot_r + br) * cols + pivot_c;
            for (int bc = 0; bc < block_w; bc += (int)vlmax) {
                int rem = block_w - bc;
                vfloat32m1_t v;
                if (rem >= (int)vlmax) {
                    v = __riscv_vle32_v_f32m1(matrix + base + bc, vlmax);
                } else {
                    vbool32_t mtail = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                    v = __riscv_vle32_v_f32m1_m(mtail, matrix + base + bc, vlmax);
                    v = __riscv_vmerge_vvm_f32m1(vzero, v, mtail, vlmax);
                }
                vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
            }
        }
        vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        pivot_sum = __riscv_vfmv_f_s_f32m1_f32(vred);
    }

    int i = low - 1;
    for (int j = low; j < high; ++j) {
        int pos = positions[j];
        int r = pos / cols;
        int c = pos % cols;
        float block_sum = 1.0e30f;

        if (r >= 0 && c >= 0 && r + block_h <= rows && c + block_w <= cols) {
            vfloat32m1_t vacc = vzero;
            for (int br = 0; br < block_h; ++br) {
                int base = (r + br) * cols + c;
                for (int bc = 0; bc < block_w; bc += (int)vlmax) {
                    int rem = block_w - bc;
                    vfloat32m1_t v;
                    if (rem >= (int)vlmax) {
                        v = __riscv_vle32_v_f32m1(matrix + base + bc, vlmax);
                    } else {
                        vbool32_t mtail = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
                        v = __riscv_vle32_v_f32m1_m(mtail, matrix + base + bc, vlmax);
                        v = __riscv_vmerge_vvm_f32m1(vzero, v, mtail, vlmax);
                    }
                    vacc = __riscv_vfadd_vv_f32m1(vacc, v, vlmax);
                }
            }
            vfloat32m1_t vred = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
            block_sum = __riscv_vfmv_f_s_f32m1_f32(vred);
        }

        if (block_sum <= pivot_sum) {
            ++i;
            int tmp2 = positions[i];
            positions[i] = positions[j];
            positions[j] = tmp2;
        }
    }

    int tmp = positions[i + 1];
    positions[i + 1] = positions[high];
    positions[high] = tmp;
    return i + 1;
}
