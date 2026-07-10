/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2314
 * Dataset record id: teacher::codenet_53f5a78bdd947df9_variant_b::grounded_direct_v1
 * sample_id: codenet_53f5a78bdd947df9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_fission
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
int blocked_neighborhood_accumulate(const int *matrix, int *out, int rows, int cols, int block_h, int block_w) {
    int blocks_r = (rows + block_h - 1) / block_h;
    int blocks_c = (cols + block_w - 1) / block_w;
    int total = 0;
    for (int br = 0; br < blocks_r; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }
        for (int bc = 0; bc < blocks_c; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }
            for (int r = r0; r < r1; ++r) {
                for (int c = c0; c < c1; ++c) {
                    int local = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            local += matrix[rr * cols + cc];
                        }
                    }
                    out[r * cols + c] = local;
                    total += local;
                }
            }
        }
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blocked_neighborhood_accumulate(const int *matrix, int *out, int rows, int cols, int block_h, int block_w)
{
    int blocks_r = (rows + block_h - 1) / block_h;
    int blocks_c = (cols + block_w - 1) / block_w;
    int total = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 0; br < blocks_r; ++br) {
        int r0 = br * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int bc = 0; bc < blocks_c; ++bc) {
            int c0 = bc * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            for (int r = r0; r < r1; ++r) {
                int interior_c0 = c0 < 1 ? 1 : c0;
                int interior_c1 = c1 > (cols - 1) ? (cols - 1) : c1;

                for (int c = c0; c < interior_c0; ++c) {
                    int local = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            local += matrix[rr * cols + cc];
                        }
                    }
                    out[r * cols + c] = local;
                    total += local;
                }

                int c = interior_c0;
                while (c < interior_c1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_c1 - c));
                    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        const int *base = matrix + rr * cols + c;
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1(base, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);

                        vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vmid, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
                    }

                    __riscv_vse32_v_i32m1(out + r * cols + c, vsum, vl);

                    vtotal = __riscv_vadd_vv_i32m1(vtotal, vsum, vl);

                    c += (int)vl;
                }

                for (int c_tail = interior_c1; c_tail < c1; ++c_tail) {
                    int local = 0;
                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int cc = c_tail - 1; cc <= c_tail + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            local += matrix[rr * cols + cc];
                        }
                    }
                    out[r * cols + c_tail] = local;
                    total += local;
                }
            }
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    total += __riscv_vmv_x_s_i32m1_i32(vred);

    return total;
}
