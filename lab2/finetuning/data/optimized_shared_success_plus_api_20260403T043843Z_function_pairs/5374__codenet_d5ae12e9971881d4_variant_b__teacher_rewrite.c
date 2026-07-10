/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5374
 * Dataset record id: teacher::codenet_d5ae12e9971881d4_variant_b::grounded_direct_v1
 * sample_id: codenet_d5ae12e9971881d4_variant_b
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
void accumulate_blocked_divisor_neighbors(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int max_val = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = src[idx];
            if (v > max_val) {
                max_val = v;
            }
            dst[idx] = 0;
        }
    }

    if (max_val < 2) {
        return;
    }

    int limit = 1;
    while ((limit + 1) <= max_val / (limit + 1)) {
        ++limit;
    }

    for (int d = 2; d <= limit + 1; ++d) {
        int found = 0;
        for (int r = 0; r < rows && !found; ++r) {
            for (int c = 0; c < cols; ++c) {
                int v = src[r * cols + c];
                if (v > d && v % d == 0) {
                    found = 1;
                    break;
                }
            }
        }
        if (!found) {
            continue;
        }

        for (int br = 0; br < rows; br += 3) {
            int r_end = br + 3;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += 3) {
                int c_end = bc + 3;
                if (c_end > cols) {
                    c_end = cols;
                }

                int block_hits = 0;
                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        int v = src[r * cols + c];
                        if (v > d && v % d == 0) {
                            ++block_hits;
                        }
                    }
                }

                if (block_hits == 0) {
                    continue;
                }

                for (int r = br; r < r_end; ++r) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;

                    for (int c = bc; c < c_end; ++c) {
                        int c0 = (c > 0) ? (c - 1) : c;
                        int c1 = (c + 1 < cols) ? (c + 1) : c;
                        int neighborhood_hits = 0;

                        for (int rr = r0; rr <= r1; ++rr) {
                            for (int cc = c0; cc <= c1; ++cc) {
                                int n = src[rr * cols + cc];
                                if (n > d && n % d == 0) {
                                    ++neighborhood_hits;
                                }
                            }
                        }

                        dst[r * cols + c] += neighborhood_hits + block_hits;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_blocked_divisor_neighbors(const int *src, int rows, int cols, int *dst)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int max_val = 0;
    size_t n = (size_t)rows * (size_t)cols;
    size_t vlmax = __riscv_vsetvl_e32m1(n);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - idx);
        vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + idx), vl);
        vmax = __riscv_vmax_vv_i32m1(vmax, vsrc, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + idx), vzero, vl);
        idx += vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red = __riscv_vredmax_vs_i32m1_i32m1(vmax, vzero, vlmax);
    max_val = __riscv_vmv_x_s_i32m1_i32(red);

    if (max_val < 2) {
        return;
    }

    int limit = 1;
    while ((limit + 1) <= max_val / (limit + 1)) {
        ++limit;
    }

    for (int d = 2; d <= limit + 1; ++d) {
        int found = 0;
        for (int r = 0; r < rows && !found; ++r) {
            int base = r * cols;
            for (int c = 0; c < cols; ++c) {
                int v = src[base + c];
                if (v > d && v % d == 0) {
                    found = 1;
                    break;
                }
            }
        }

        if (!found) {
            continue;
        }

        for (int br = 0; br < rows; br += 3) {
            int r_end = br + 3;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += 3) {
                int c_end = bc + 3;
                if (c_end > cols) {
                    c_end = cols;
                }

                int block_hits = 0;
                for (int r = br; r < r_end; ++r) {
                    int base = r * cols;
                    for (int c = bc; c < c_end; ++c) {
                        int v = src[base + c];
                        if (v > d && v % d == 0) {
                            ++block_hits;
                        }
                    }
                }

                if (block_hits == 0) {
                    continue;
                }

                for (int r = br; r < r_end; ++r) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int neighborhood_buf[3];
                    int width = c_end - bc;

                    for (int c = bc; c < c_end; ++c) {
                        int c0 = (c > 0) ? (c - 1) : c;
                        int c1 = (c + 1 < cols) ? (c + 1) : c;
                        int neighborhood_hits = 0;

                        for (int rr = r0; rr <= r1; ++rr) {
                            int nbase = rr * cols;
                            for (int cc = c0; cc <= c1; ++cc) {
                                int n = src[nbase + cc];
                                if (n > d && n % d == 0) {
                                    ++neighborhood_hits;
                                }
                            }
                        }

                        neighborhood_buf[c - bc] = neighborhood_hits;
                    }

                    int out_base = r * cols + bc;
                    int offset = 0;
                    while (offset < width) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(width - offset));
                        vint32m1_t vdst = __riscv_vle32_v_i32m1(dst + out_base + offset, vl);
                        vint32m1_t vnh = __riscv_vle32_v_i32m1(neighborhood_buf + offset, vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vnh, vl);
                        vsum = __riscv_vadd_vx_i32m1(vsum, block_hits, vl);
                        __riscv_vse32_v_i32m1(dst + out_base + offset, vsum, vl);
                        offset += (int)vl;
                    }
                }
            }
        }
    }
}
