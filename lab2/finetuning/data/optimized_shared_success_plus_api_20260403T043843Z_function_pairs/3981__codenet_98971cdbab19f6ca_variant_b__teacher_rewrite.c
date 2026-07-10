/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3981
 * Dataset record id: teacher::codenet_98971cdbab19f6ca_variant_b::grounded_direct_v1
 * sample_id: codenet_98971cdbab19f6ca_variant_b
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
unsigned long block_neighborhood_signature(const int *matrix, int rows, int cols, int stride, int block_h, int block_w) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0UL;
    }
    if (block_h <= 0) {
        block_h = 1;
    }
    if (block_w <= 0) {
        block_w = 1;
    }

    unsigned long total = 0UL;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            unsigned long weight = 1UL;
            unsigned long cells = (unsigned long)(r_end - br) * (unsigned long)(c_end - bc);
            for (unsigned long i = cells; i > 1UL; --i) {
                weight *= i;
            }

            for (int r = br; r < r_end; ++r) {
                int r0 = r - 1;
                int r1 = r + 1;
                if (r0 < 0) {
                    r0 = 0;
                }
                if (r1 >= rows) {
                    r1 = rows - 1;
                }

                for (int c = bc; c < c_end; ++c) {
                    int c0 = c - 1;
                    int c1 = c + 1;
                    if (c0 < 0) {
                        c0 = 0;
                    }
                    if (c1 >= cols) {
                        c1 = cols - 1;
                    }

                    long neigh_sum = 0L;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = matrix + rr * stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            neigh_sum += (long)row_ptr[cc];
                        }
                    }

                    unsigned long mag;
                    if (neigh_sum >= 0L) {
                        mag = (unsigned long)neigh_sum;
                    } else {
                        mag = (unsigned long)(-(neigh_sum + 1L)) + 1UL;
                    }

                    total += (mag + 1UL) * ((weight & 127UL) + 1UL);
                    if (weight > 1UL) {
                        weight /= 2UL;
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long block_neighborhood_signature(const int *matrix, int rows, int cols, int stride, int block_h, int block_w)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0UL;
    }
    if (block_h <= 0) {
        block_h = 1;
    }
    if (block_w <= 0) {
        block_w = 1;
    }

    unsigned long total = 0UL;

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            unsigned long weight = 1UL;
            unsigned long cells = (unsigned long)(r_end - br) * (unsigned long)(c_end - bc);
            for (unsigned long i = cells; i > 1UL; --i) {
                weight *= i;
            }

            size_t vlmax = __riscv_vsetvlmax_e64m2();
            vuint64m2_t vtotal = __riscv_vmv_v_x_u64m2(0UL, vlmax);

            for (int r = br; r < r_end; ++r) {
                int r0 = r - 1;
                int r1 = r + 1;
                if (r0 < 0) {
                    r0 = 0;
                }
                if (r1 >= rows) {
                    r1 = rows - 1;
                }

                int c = bc;

                while (c < c_end && ((c - 1) < 0 || (c + 1) >= cols)) {
                    int c0 = c - 1;
                    int c1 = c + 1;
                    if (c0 < 0) {
                        c0 = 0;
                    }
                    if (c1 >= cols) {
                        c1 = cols - 1;
                    }

                    long neigh_sum = 0L;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = matrix + rr * stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            neigh_sum += (long)row_ptr[cc];
                        }
                    }

                    unsigned long mag;
                    if (neigh_sum >= 0L) {
                        mag = (unsigned long)neigh_sum;
                    } else {
                        mag = (unsigned long)(-(neigh_sum + 1L)) + 1UL;
                    }

                    total += (mag + 1UL) * ((weight & 127UL) + 1UL);
                    if (weight > 1UL) {
                        weight /= 2UL;
                    }
                    ++c;
                }

                int interior_end = c_end;
                if (interior_end > (cols - 1)) {
                    interior_end = cols - 1;
                }

                while (c < interior_end) {
                    size_t span = (size_t)(interior_end - c);
                    size_t vl = __riscv_vsetvl_e64m2(span);

                    vint64m2_t neigh = __riscv_vmv_v_x_i64m2(0L, vl);
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = matrix + rr * stride + c;

                        vint32m1_t left32 = __riscv_vle32_v_i32m1(row_ptr - 1, vl);
                        vint32m1_t mid32 = __riscv_vle32_v_i32m1(row_ptr, vl);
                        vint32m1_t right32 = __riscv_vle32_v_i32m1(row_ptr + 1, vl);

                        vint64m2_t left64 = __riscv_vsext_vf2_i64m2(left32, vl);
                        vint64m2_t mid64 = __riscv_vsext_vf2_i64m2(mid32, vl);
                        vint64m2_t right64 = __riscv_vsext_vf2_i64m2(right32, vl);

                        vint64m2_t row_sum = __riscv_vadd_vv_i64m2(left64, mid64, vl);
                        row_sum = __riscv_vadd_vv_i64m2(row_sum, right64, vl);
                        neigh = __riscv_vadd_vv_i64m2(neigh, row_sum, vl);
                    }

                    vint64m2_t sign = __riscv_vsra_vx_i64m2(neigh, 63, vl);
                    vint64m2_t x = __riscv_vxor_vv_i64m2(neigh, sign, vl);
                    vint64m2_t absv = __riscv_vsub_vv_i64m2(x, sign, vl);
                    vuint64m2_t mag = __riscv_vreinterpret_v_i64m2_u64m2(absv);

                    vuint64m2_t mult;
                    if (weight == 0UL) {
                        mult = __riscv_vmv_v_x_u64m2(1UL, vl);
                    } else if (weight == 1UL) {
                        mult = __riscv_vmv_v_x_u64m2(2UL, vl);
                    } else {
                        vuint64m2_t idx = __riscv_vid_v_u64m2(vl);
                        vuint64m2_t idxc = __riscv_vminu_vx_u64m2(idx, 63UL, vl);
                        vuint64m2_t wv = __riscv_vmv_v_x_u64m2(weight, vl);
                        vuint64m2_t wshift = __riscv_vsrl_vv_u64m2(wv, idxc, vl);
                        wshift = __riscv_vmaxu_vx_u64m2(wshift, 1UL, vl);
                        mult = __riscv_vand_vx_u64m2(wshift, 127UL, vl);
                        mult = __riscv_vadd_vx_u64m2(mult, 1UL, vl);
                    }

                    vuint64m2_t magp1 = __riscv_vadd_vx_u64m2(mag, 1UL, vl);
                    vuint64m2_t contrib = __riscv_vmul_vv_u64m2(magp1, mult, vl);
                    vtotal = __riscv_vadd_vv_u64m2(vtotal, contrib, vl);

                    if (weight > 1UL) {
                        if (vl >= 63) {
                            weight = 1UL;
                        } else {
                            weight >>= vl;
                            if (weight == 0UL) {
                                weight = 1UL;
                            }
                        }
                    }

                    c += (int)vl;
                }

                while (c < c_end) {
                    int c0 = c - 1;
                    int c1 = c + 1;
                    if (c0 < 0) {
                        c0 = 0;
                    }
                    if (c1 >= cols) {
                        c1 = cols - 1;
                    }

                    long neigh_sum = 0L;
                    for (int rr = r0; rr <= r1; ++rr) {
                        const int *row_ptr = matrix + rr * stride;
                        for (int cc = c0; cc <= c1; ++cc) {
                            neigh_sum += (long)row_ptr[cc];
                        }
                    }

                    unsigned long mag;
                    if (neigh_sum >= 0L) {
                        mag = (unsigned long)neigh_sum;
                    } else {
                        mag = (unsigned long)(-(neigh_sum + 1L)) + 1UL;
                    }

                    total += (mag + 1UL) * ((weight & 127UL) + 1UL);
                    if (weight > 1UL) {
                        weight /= 2UL;
                    }
                    ++c;
                }
            }

            vuint64m1_t red = __riscv_vredsum_vs_u64m2_u64m1(vtotal, __riscv_vmv_s_x_u64m1(0UL, vlmax), vlmax);
            total += (unsigned long)__riscv_vmv_x_s_u64m1_u64(red);
        }
    }

    return total;
}
