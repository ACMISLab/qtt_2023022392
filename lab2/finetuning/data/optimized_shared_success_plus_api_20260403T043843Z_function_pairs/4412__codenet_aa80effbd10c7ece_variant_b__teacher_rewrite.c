/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4412
 * Dataset record id: teacher::codenet_aa80effbd10c7ece_variant_b::grounded_direct_v1
 * sample_id: codenet_aa80effbd10c7ece_variant_b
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
int block_neighbor_residual(const int *src, int *dst, int rows, int cols, int stride, int block_size) {
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_size <= 0) {
        return 0;
    }

    long long checksum = 0;
    int br = 0;
    while (br < rows) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            long long block_sum = 0;
            int count = 0;

            int r = br;
            while (r < r_end) {
                const int *row_ptr = src + r * stride;
                int c = bc;
                while (c < c_end) {
                    block_sum += row_ptr[c];
                    count++;
                    c++;
                }
                r++;
            }

            int mean = count > 0 ? (int)(block_sum / count) : 0;

            r = br;
            while (r < r_end) {
                int c = bc;
                while (c < c_end) {
                    int idx = r * stride + c;
                    int nsum = src[idx];

                    if (r > 0) {
                        nsum += src[(r - 1) * stride + c];
                    }
                    if (r + 1 < rows) {
                        nsum += src[(r + 1) * stride + c];
                    }
                    if (c > 0) {
                        nsum += src[r * stride + (c - 1)];
                    }
                    if (c + 1 < cols) {
                        nsum += src[r * stride + (c + 1)];
                    }

                    dst[idx] = nsum - mean;
                    checksum += dst[idx];
                    c++;
                }
                r++;
            }

            bc += block_size;
        }

        br += block_size;
    }

    if (checksum > 2147483647LL) {
        return 2147483647;
    }
    if (checksum < -2147483648LL) {
        return -2147483648LL;
    }
    return (int)checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighbor_residual(const int *src, int *dst, int rows, int cols, int stride, int block_size)
{
    if (!src || !dst || rows <= 0 || cols <= 0 || stride < cols || block_size <= 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vcksum = __riscv_vmv_v_x_i64m2(0, vlmax);
    long long checksum = 0;
    int br = 0;
    while (br < rows) {
        int r_end = br + block_size;
        if (r_end > rows) {
            r_end = rows;
        }

        int bc = 0;
        while (bc < cols) {
            int c_end = bc + block_size;
            if (c_end > cols) {
                c_end = cols;
            }

            long long block_sum = 0;
            int count = 0;

            int r = br;
            while (r < r_end) {
                const int *row_ptr = src + r * stride;
                int c = bc;
                while (c < c_end) {
                    block_sum += row_ptr[c];
                    count++;
                    c++;
                }
                r++;
            }

            int mean = count > 0 ? (int)(block_sum / count) : 0;

            r = br;
            while (r < r_end) {
                const int *row_src = src + r * stride;
                int *row_dst = dst + r * stride;

                if (bc < c_end && bc == 0) {
                    int c = 0;
                    int nsum = row_src[c];
                    if (r > 0) {
                        nsum += src[(r - 1) * stride + c];
                    }
                    if (r + 1 < rows) {
                        nsum += src[(r + 1) * stride + c];
                    }
                    if (c + 1 < cols) {
                        nsum += row_src[c + 1];
                    }
                    row_dst[c] = nsum - mean;
                    checksum += row_dst[c];
                }

                if (bc < c_end && (cols - 1) != 0 && (cols - 1) >= bc && (cols - 1) < c_end) {
                    int c = cols - 1;
                    int nsum = row_src[c];
                    if (r > 0) {
                        nsum += src[(r - 1) * stride + c];
                    }
                    if (r + 1 < rows) {
                        nsum += src[(r + 1) * stride + c];
                    }
                    if (c > 0) {
                        nsum += row_src[c - 1];
                    }
                    row_dst[c] = nsum - mean;
                    checksum += row_dst[c];
                }

                int interior_begin = bc < 1 ? 1 : bc;
                int interior_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                int c = interior_begin;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(row_src + c, vl);
                    vint32m1_t vsum = vcenter;

                    if (r > 0) {
                        const int *row_up = src + (r - 1) * stride;
                        vint32m1_t vup = __riscv_vle32_v_i32m1(row_up + c, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                    }
                    if (r + 1 < rows) {
                        const int *row_down = src + (r + 1) * stride;
                        vint32m1_t vdown = __riscv_vle32_v_i32m1(row_down + c, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
                    }

                    vint32m1_t vleft = __riscv_vle32_v_i32m1(row_src + (c - 1), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1(row_src + (c + 1), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                    vint32m1_t vout = __riscv_vsub_vx_i32m1(vsum, mean, vl);
                    __riscv_vse32_v_i32m1(row_dst + c, vout, vl);
                    vcksum = __riscv_vadd_vv_i64m2_tu(vcksum, vcksum, __riscv_vsext_vf2_i64m2(vout, vl), vl);

                    c += (int)vl;
                }

                r++;
            }

            bc += block_size;
        }

        br += block_size;
    }

    checksum += __riscv_vmv_x_s_i64m1_i64(
        __riscv_vredsum_vs_i64m2_i64m1(vcksum, __riscv_vmv_v_x_i64m1(0, 1), vlmax));

    if (checksum > 2147483647LL) {
        return 2147483647;
    }
    if (checksum < -2147483648LL) {
        return -2147483648LL;
    }
    return (int)checksum;
}
