/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4683
 * Dataset record id: teacher::codenet_b59b86ad81b27c58_variant_b::grounded_direct_v1
 * sample_id: codenet_b59b86ad81b27c58_variant_b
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
int block_neighborhood_filter(const int *src, int *dst, int rows, int cols, int block, int m, int s, int t)
{
    int c = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || block <= 0) {
        return 0;
    }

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

            int bh = r_end - br;
            int bw = c_end - bc;

            for (int r = br; r < r_end; ++r) {
                for (int col = bc; col < c_end; ++col) {
                    int sum = 0;
                    int cnt = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = col + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr * cols + cc];
                            ++cnt;
                        }
                    }

                    int avg = cnt > 0 ? sum / cnt : src[r * cols + col];
                    int state = avg + s + (r - br) - (col - bc);

                    if (state == t) {
                        dst[r * cols + col] = avg;
                        ++c;
                    } else {
                        int adjust = 0;
                        for (int i = m + 1; i < 10; ++i) {
                            int rr = br + (i % bh);
                            int cc = bc + ((t + i) % bw);
                            adjust += src[rr * cols + cc];
                        }
                        dst[r * cols + col] = avg + adjust / 16;
                    }
                }
            }
        }
    }

    return c;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int block_neighborhood_filter(const int *src, int *dst, int rows, int cols, int block, int m, int s, int t)
{
    int c = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || block <= 0) {
        return 0;
    }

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

            int bh = r_end - br;
            int bw = c_end - bc;

            int adjust = 0;
            for (int i = m + 1; i < 10; ++i) {
                int rr = br + (i % bh);
                int cc = bc + ((t + i) % bw);
                adjust += src[rr * cols + cc];
            }
            int adjust_div16 = adjust / 16;

            for (int r = br; r < r_end; ++r) {
                int vec_start = bc;
                int vec_end = bc;

                if (r > 0 && r < rows - 1) {
                    if (vec_start < 1) {
                        vec_start = 1;
                    }
                    vec_end = c_end;
                    if (vec_end > cols - 1) {
                        vec_end = cols - 1;
                    }
                    if (vec_end < vec_start) {
                        vec_end = vec_start;
                    }
                }

                for (int col = bc; col < vec_start; ++col) {
                    int sum = 0;
                    int cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int cc = col + dc;
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr * cols + cc];
                            ++cnt;
                        }
                    }

                    int avg = cnt > 0 ? sum / cnt : src[r * cols + col];
                    int state = avg + s + (r - br) - (col - bc);
                    if (state == t) {
                        dst[r * cols + col] = avg;
                        ++c;
                    } else {
                        dst[r * cols + col] = avg + adjust_div16;
                    }
                }

                int col = vec_start;
                if (col < vec_end) {
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(vec_end - vec_start));
                    vuint32m1_t vid_u = __riscv_vid_v_u32m1(vlmax);
                    vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);
                    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);

                    for (; col + (int)vlmax <= vec_end; col += (int)vlmax) {
                        const int *row_m1 = src + (r - 1) * cols + col;
                        const int *row_0 = src + r * cols + col;
                        const int *row_p1 = src + (r + 1) * cols + col;

                        vint32m1_t t0 = __riscv_vle32_v_i32m1(row_m1 - 1, vlmax);
                        vint32m1_t t1 = __riscv_vle32_v_i32m1(row_m1, vlmax);
                        vint32m1_t t2 = __riscv_vle32_v_i32m1(row_m1 + 1, vlmax);
                        vint32m1_t m0 = __riscv_vle32_v_i32m1(row_0 - 1, vlmax);
                        vint32m1_t m1 = __riscv_vle32_v_i32m1(row_0, vlmax);
                        vint32m1_t m2 = __riscv_vle32_v_i32m1(row_0 + 1, vlmax);
                        vint32m1_t b0 = __riscv_vle32_v_i32m1(row_p1 - 1, vlmax);
                        vint32m1_t b1 = __riscv_vle32_v_i32m1(row_p1, vlmax);
                        vint32m1_t b2 = __riscv_vle32_v_i32m1(row_p1 + 1, vlmax);

                        vint32m1_t sumv = __riscv_vadd_vv_i32m1(t0, t1, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, t2, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m0, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m1, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, m2, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b0, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b1, vlmax);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b2, vlmax);

                        vint32m1_t avg = __riscv_vdiv_vx_i32m1(sumv, 9, vlmax);

                        int base_term = s + (r - br) - (col - bc);
                        vint32m1_t state = __riscv_vadd_vx_i32m1(avg, base_term, vlmax);
                        state = __riscv_vsub_vv_i32m1(state, vid, vlmax);

                        vbool32_t match = __riscv_vmseq_vx_i32m1_b32(state, t, vlmax);
                        vint32m1_t adj = __riscv_vadd_vx_i32m1(avg, adjust_div16, vlmax);
                        vint32m1_t outv = __riscv_vmerge_vvm_i32m1(adj, avg, match, vlmax);
                        __riscv_vse32_v_i32m1(dst + r * cols + col, outv, vlmax);

                        vint32m1_t inc = __riscv_vmerge_vvm_i32m1(vzero, vone, match, vlmax);
                        vcount = __riscv_vadd_vv_i32m1(vcount, inc, vlmax);
                    }

                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vlmax);
                    c += __riscv_vmv_x_s_i32m1_i32(red);

                    for (; col < vec_end; ++col) {
                        int sum = 0;
                        int cnt = 0;
                        for (int dr = -1; dr <= 1; ++dr) {
                            int rr = r + dr;
                            if (rr < 0 || rr >= rows) {
                                continue;
                            }
                            for (int dc = -1; dc <= 1; ++dc) {
                                int cc = col + dc;
                                if (cc < 0 || cc >= cols) {
                                    continue;
                                }
                                sum += src[rr * cols + cc];
                                ++cnt;
                            }
                        }

                        int avg = cnt > 0 ? sum / cnt : src[r * cols + col];
                        int state = avg + s + (r - br) - (col - bc);
                        if (state == t) {
                            dst[r * cols + col] = avg;
                            ++c;
                        } else {
                            dst[r * cols + col] = avg + adjust_div16;
                        }
                    }
                }

                for (int cc = vec_end; cc < c_end; ++cc) {
                    int sum = 0;
                    int cnt = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int rr = r + dr;
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int dc = -1; dc <= 1; ++dc) {
                            int ccc = cc + dc;
                            if (ccc < 0 || ccc >= cols) {
                                continue;
                            }
                            sum += src[rr * cols + ccc];
                            ++cnt;
                        }
                    }

                    int avg = cnt > 0 ? sum / cnt : src[r * cols + cc];
                    int state = avg + s + (r - br) - (cc - bc);
                    if (state == t) {
                        dst[r * cols + cc] = avg;
                        ++c;
                    } else {
                        dst[r * cols + cc] = avg + adjust_div16;
                    }
                }
            }
        }
    }

    return c;
}
