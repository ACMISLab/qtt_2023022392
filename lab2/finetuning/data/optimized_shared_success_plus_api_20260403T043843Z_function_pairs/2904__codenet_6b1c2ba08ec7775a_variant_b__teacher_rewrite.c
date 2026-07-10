/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2904
 * Dataset record id: teacher::codenet_6b1c2ba08ec7775a_variant_b::grounded_direct_v1
 * sample_id: codenet_6b1c2ba08ec7775a_variant_b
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
int matrix_reverse_neighborhood_accumulate(const int *src, int *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int checksum = 0;
    int r = rows - 1;

    while (r >= 0) {
        int c = cols - 1;

        while (c >= 0) {
            int sum = 0;
            int dr = -1;

            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = c + dc;
                        if (cc >= 0 && cc < cols) {
                            sum += src[rr * cols + cc];
                        }
                        dc++;
                    }
                }
                dr++;
            }

            int mr = rows - 1 - r;
            int mc = cols - 1 - c;
            dst[mr * cols + mc] = sum;
            checksum += sum;
            c--;
        }

        r--;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_reverse_neighborhood_accumulate(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return 0;
    }

    int checksum = 0;

    for (int r = rows - 1; r >= 0; --r) {
        int mr = rows - 1 - r;
        int *dst_row = dst + mr * cols;

        int rr_start = (r > 0) ? (r - 1) : 0;
        int rr_end = (r + 1 < rows) ? (r + 1) : (rows - 1);

        if (cols == 1) {
            int sum = 0;
            for (int rr = rr_start; rr <= rr_end; ++rr) {
                sum += src[rr * cols];
            }
            dst_row[0] = sum;
            checksum += sum;
            continue;
        }

        int sum0 = 0;
        int sum_last = 0;
        for (int rr = rr_start; rr <= rr_end; ++rr) {
            const int *row = src + rr * cols;
            sum0 += row[0] + row[1];
            sum_last += row[cols - 2] + row[cols - 1];
        }
        dst_row[cols - 1] = sum0;
        dst_row[0] = sum_last;
        checksum += sum0 + sum_last;

        int interior = cols - 2;
        if (interior > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
            vint32m1_t checksum_v = __riscv_vmv_v_x_i32m1(0, vlmax);

            int c = 1;
            int rem = interior;
            for (; rem >= (int)vlmax; c += (int)vlmax, rem -= (int)vlmax) {
                vint32m1_t tmp_v = __riscv_vmv_v_x_i32m1(0, vlmax);
                for (int rr = rr_start; rr <= rr_end; ++rr) {
                    const int *row = src + rr * cols;
                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vlmax);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vlmax);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vlmax);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vlft, vmid, vlmax);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrgt, vlmax);
                    tmp_v = __riscv_vadd_vv_i32m1(tmp_v, vsum, vlmax);
                }

                __riscv_vsse32_v_i32m1(
                    (int32_t *)(dst_row + (cols - 1 - c)), (ptrdiff_t)(-4), tmp_v, vlmax);
                checksum_v = __riscv_vadd_vv_i32m1(checksum_v, tmp_v, vlmax);
            }

            for (int t = 0; t < rem; ++t) {
                int col = c + t;
                int sum = 0;
                for (int rr = rr_start; rr <= rr_end; ++rr) {
                    const int *row = src + rr * cols;
                    sum += row[col - 1] + row[col] + row[col + 1];
                }
                dst_row[cols - 1 - col] = sum;
                checksum += sum;
            }

            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(checksum_v, z, vlmax);
            checksum += __riscv_vmv_x_s_i32m1_i32(red);
        }
    }

    return checksum;
}
