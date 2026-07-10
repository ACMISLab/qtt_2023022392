/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3226
 * Dataset record id: teacher::codenet_7a576b9afe5623a4_variant_b::grounded_direct_v1
 * sample_id: codenet_7a576b9afe5623a4_variant_b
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
int sieve_like_peak_filter(const int *matrix, int rows, int cols, int suppression_gap, unsigned char *keep_mask) {
    if (matrix == 0 || keep_mask == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        keep_mask[i] = 1;
    }

    for (int c = 0; c < cols; ++c) {
        keep_mask[c] = 0;
        keep_mask[(rows - 1) * cols + c] = 0;
    }
    for (int r = 0; r < rows; ++r) {
        keep_mask[r * cols] = 0;
        keep_mask[r * cols + (cols - 1)] = 0;
    }

    int kept = 0;
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int idx = r * cols + c;
            if (keep_mask[idx]) {
                int center = matrix[idx];
                int neighbor_sum = 0;

                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (rr != r || cc != c) {
                            neighbor_sum += matrix[base + cc];
                        }
                    }
                }

                if (center * 8 < neighbor_sum) {
                    keep_mask[idx] = 0;
                    continue;
                }

                ++kept;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    int base = rr * cols;
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        int nidx = base + cc;
                        if (nidx != idx && matrix[nidx] + suppression_gap <= center) {
                            keep_mask[nidx] = 0;
                        }
                    }
                }
            }
        }
    }

    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_like_peak_filter(const int *matrix, int rows, int cols, int suppression_gap, unsigned char *keep_mask)
{
    if (matrix == 0 || keep_mask == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
        vuint8m1_t ones = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(keep_mask + i), ones, vl);
        i += (int)vl;
    }

    for (int c = 0; c < cols; ++c) {
        keep_mask[c] = 0;
        keep_mask[(rows - 1) * cols + c] = 0;
    }
    for (int r = 0; r < rows; ++r) {
        keep_mask[r * cols] = 0;
        keep_mask[r * cols + (cols - 1)] = 0;
    }

    int kept = 0;
    size_t vl3 = __riscv_vsetvl_e32m1(3);
    size_t vl2 = __riscv_vsetvl_e32m1(2);
    vint32m1_t vzero3 = __riscv_vmv_v_x_i32m1(0, vl3);
    vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vl2);

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * cols;
        for (int c = 1; c < cols - 1; ++c) {
            int idx = row_base + c;
            if (!keep_mask[idx]) {
                continue;
            }

            int center = matrix[idx];
            int neighbor_sum =
                matrix[idx - cols - 1] + matrix[idx - cols] + matrix[idx - cols + 1] +
                matrix[idx - 1] + matrix[idx + 1] +
                matrix[idx + cols - 1] + matrix[idx + cols] + matrix[idx + cols + 1];

            if (center * 8 < neighbor_sum) {
                keep_mask[idx] = 0;
                continue;
            }

            ++kept;

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                int base = rr * cols + (c - 1);
                if (rr == r) {
                    vint32m1_t v = __riscv_vlse32_v_i32m1(
                        (const int32_t *)(matrix + base), (ptrdiff_t)(2 * (int)sizeof(int)), vl2);
                    v = __riscv_vadd_vx_i32m1(v, suppression_gap, vl2);
                    vbool32_t m = __riscv_vmsle_vx_i32m1_b32(v, center, vl2);
                    vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vzero2, 1, m, vl2);
                    int f0 = __riscv_vmv_x_s_i32m1_i32(vflag);
                    int f1 = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vflag, 1, vl2));
                    if (f0) {
                        keep_mask[base] = 0;
                    }
                    if (f1) {
                        keep_mask[base + 2] = 0;
                    }
                } else {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(matrix + base), vl3);
                    v = __riscv_vadd_vx_i32m1(v, suppression_gap, vl3);
                    vbool32_t m = __riscv_vmsle_vx_i32m1_b32(v, center, vl3);
                    vint32m1_t vflag = __riscv_vmerge_vxm_i32m1(vzero3, 1, m, vl3);
                    int f0 = __riscv_vmv_x_s_i32m1_i32(vflag);
                    int f1 = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vflag, 1, vl3));
                    int f2 = __riscv_vmv_x_s_i32m1_i32(__riscv_vslidedown_vx_i32m1(vflag, 2, vl3));
                    if (f0) {
                        keep_mask[base] = 0;
                    }
                    if (f1) {
                        keep_mask[base + 1] = 0;
                    }
                    if (f2) {
                        keep_mask[base + 2] = 0;
                    }
                }
            }
        }
    }

    return kept;
}
