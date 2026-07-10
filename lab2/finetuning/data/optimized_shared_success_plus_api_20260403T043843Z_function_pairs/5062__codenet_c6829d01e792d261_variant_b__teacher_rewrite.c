/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5062
 * Dataset record id: teacher::codenet_c6829d01e792d261_variant_b::grounded_direct_v1
 * sample_id: codenet_c6829d01e792d261_variant_b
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
void block_weighted_neighborhood(const int *src, long long *dst, int rows, int cols, int stride) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    long long scale[12];
    scale[0] = 1;
    for (int i = 1; i < 12; ++i) {
        scale[i] = scale[i - 1] * (long long)(i + 1);
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    long long sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + rr * stride;
                        int c0 = (c > 0) ? (c - 1) : c;
                        int c1 = (c + 1 < cols) ? (c + 1) : c;
                        for (int cc = c0; cc <= c1; ++cc) {
                            sum += (long long)row_ptr[cc];
                        }
                    }

                    int phase = (r - br + c - bc + 1) % 12;
                    dst[r * stride + c] = sum * scale[phase];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_weighted_neighborhood(const int *src, long long *dst, int rows, int cols, int stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return;
    }

    int64_t scale[12];
    scale[0] = 1;
    for (int i = 1; i < 12; ++i) {
        scale[i] = scale[i - 1] * (int64_t)(i + 1);
    }

    const int block = 8;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                while (c < c_end) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(c_end - c));
                    vint64m1_t vsum = __riscv_vmv_v_x_i64m1(0, vl);

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }

                        const int *row_ptr = src + rr * stride;
                        int64_t neigh_buf[10];
                        for (size_t i = 0; i < vl + 2; ++i) {
                            int cc = c + (int)i - 1;
                            if (cc < 0 || cc >= cols) {
                                neigh_buf[i] = 0;
                            } else {
                                neigh_buf[i] = (int64_t)row_ptr[cc];
                            }
                        }

                        vint64m1_t vleft = __riscv_vle64_v_i64m1(neigh_buf, vl);
                        vint64m1_t vmid = __riscv_vle64_v_i64m1(neigh_buf + 1, vl);
                        vint64m1_t vright = __riscv_vle64_v_i64m1(neigh_buf + 2, vl);
                        vint64m1_t vrow = __riscv_vadd_vv_i64m1(vleft, vmid, vl);
                        vrow = __riscv_vadd_vv_i64m1(vrow, vright, vl);
                        vsum = __riscv_vadd_vv_i64m1(vsum, vrow, vl);
                    }

                    int base_phase = (r - br + c - bc + 1) % 12;
                    int64_t scale_buf[8];
                    for (size_t i = 0; i < vl; ++i) {
                        int phase = base_phase + (int)i;
                        if (phase >= 12) phase -= 12;
                        scale_buf[i] = scale[phase];
                    }

                    vint64m1_t vscale = __riscv_vle64_v_i64m1(scale_buf, vl);
                    vint64m1_t vout = __riscv_vmul_vv_i64m1(vsum, vscale, vl);
                    __riscv_vse64_v_i64m1((int64_t *)(dst + (ptrdiff_t)r * stride + c), vout, vl);

                    c += (int)vl;
                }
            }
        }
    }
}
