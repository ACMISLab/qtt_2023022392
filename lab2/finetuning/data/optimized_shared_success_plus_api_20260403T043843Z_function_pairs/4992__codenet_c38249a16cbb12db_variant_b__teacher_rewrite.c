/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4992
 * Dataset record id: teacher::codenet_c38249a16cbb12db_variant_b::grounded_direct_v1
 * sample_id: codenet_c38249a16cbb12db_variant_b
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
void blockwise_neighbor_divscore(const int *src, int *dst, int rows, int cols) {
    for (int br = 0; br < rows; br += 8) {
        int r_end = br + 8;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int center = src[r * cols + c];
                    int sum = 0;
                    int cnt = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) {
                            continue;
                        }
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) {
                                continue;
                            }
                            sum += src[rr * cols + cc];
                            ++cnt;
                        }
                    }

                    int div_hits = 0;
                    for (int cc = bc + 1; cc < c; cc += 2) {
                        int v = src[r * cols + cc];
                        int d = v < 0 ? -v : v;
                        if (d != 0 && center % d == 0) {
                            ++div_hits;
                            if (div_hits == 4) {
                                break;
                            }
                        }
                    }

                    dst[r * cols + c] = (sum / cnt) + div_hits;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blockwise_neighbor_divscore(const int *src, int *dst, int rows, int cols)
{
    for (int br = 0; br < rows; br += 8) {
        int r_end = br + 8;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += 8) {
            int c_end = bc + 8;
            if (c_end > cols) c_end = cols;

            for (int r = br; r < r_end; ++r) {
                int c = bc;
                int interior_start = bc < 1 ? 1 : bc;
                int interior_end = c_end > (cols - 1) ? (cols - 1) : c_end;

                for (; c < interior_start; ++c) {
                    int center = src[r * cols + c];
                    int sum = 0;
                    int cnt = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) continue;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) continue;
                            sum += src[rr * cols + cc];
                            ++cnt;
                        }
                    }

                    int div_hits = 0;
                    for (int cc = bc + 1; cc < c; cc += 2) {
                        int v = src[r * cols + cc];
                        int d = v < 0 ? -v : v;
                        if (d != 0 && center % d == 0) {
                            ++div_hits;
                            if (div_hits == 4) break;
                        }
                    }

                    dst[r * cols + c] = (sum / cnt) + div_hits;
                }

                if (r > 0 && r < rows - 1 && interior_start < interior_end) {
                    int cvec = c;
                    while (cvec < interior_end) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - cvec));

                        const int32_t *row_m1 = (const int32_t *)(src + (r - 1) * cols + cvec);
                        const int32_t *row_0 = (const int32_t *)(src + r * cols + cvec);
                        const int32_t *row_p1 = (const int32_t *)(src + (r + 1) * cols + cvec);

                        vint32m1_t a0 = __riscv_vle32_v_i32m1(row_m1 - 1, vl);
                        vint32m1_t a1 = __riscv_vle32_v_i32m1(row_m1, vl);
                        vint32m1_t a2 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
                        vint32m1_t b0 = __riscv_vle32_v_i32m1(row_0 - 1, vl);
                        vint32m1_t b1 = __riscv_vle32_v_i32m1(row_0, vl);
                        vint32m1_t b2 = __riscv_vle32_v_i32m1(row_0 + 1, vl);
                        vint32m1_t c0 = __riscv_vle32_v_i32m1(row_p1 - 1, vl);
                        vint32m1_t c1 = __riscv_vle32_v_i32m1(row_p1, vl);
                        vint32m1_t c2 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);

                        vint32m1_t sumv = __riscv_vadd_vv_i32m1(a0, a1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, a2, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b0, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, b2, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, c0, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, c1, vl);
                        sumv = __riscv_vadd_vv_i32m1(sumv, c2, vl);

                        vint32m1_t mean = __riscv_vdiv_vx_i32m1(sumv, 9, vl);

                        vuint32m1_t vhits = __riscv_vmv_v_x_u32m1(0u, vl);
                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vuint32m1_t vcol = __riscv_vadd_vx_u32m1(vid, (uint32_t)cvec, vl);
                        vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0u, vl);

                        for (int cc = bc + 1; cc < c_end; cc += 2) {
                            int v = src[r * cols + cc];
                            int d = v < 0 ? -v : v;
                            if (d == 0) {
                                continue;
                            }

                            vbool32_t m_before = __riscv_vmsgeu_vx_u32m1_b32(vcol, (uint32_t)(cc + 1), vl);
                            vint32m1_t rem = __riscv_vrem_vx_i32m1(b1, d, vl);
                            vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
                            vbool32_t m = __riscv_vmand_mm_b32(m_before, m_div, vl);
                            vuint32m1_t vadd = __riscv_vmerge_vxm_u32m1(vzero_u32, 1u, m, vl);
                            vhits = __riscv_vadd_vv_u32m1(vhits, vadd, vl);
                        }

                        vint32m1_t vhits_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vhits);
                        vint32m1_t vout = __riscv_vadd_vv_i32m1(mean, vhits_i32, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + cvec), vout, vl);

                        cvec += (int)vl;
                    }
                    c = cvec;
                }

                for (; c < c_end; ++c) {
                    int center = src[r * cols + c];
                    int sum = 0;
                    int cnt = 0;

                    for (int rr = r - 1; rr <= r + 1; ++rr) {
                        if (rr < 0 || rr >= rows) continue;
                        for (int cc = c - 1; cc <= c + 1; ++cc) {
                            if (cc < 0 || cc >= cols) continue;
                            sum += src[rr * cols + cc];
                            ++cnt;
                        }
                    }

                    int div_hits = 0;
                    for (int cc = bc + 1; cc < c; cc += 2) {
                        int v = src[r * cols + cc];
                        int d = v < 0 ? -v : v;
                        if (d != 0 && center % d == 0) {
                            ++div_hits;
                            if (div_hits == 4) break;
                        }
                    }

                    dst[r * cols + c] = (sum / cnt) + div_hits;
                }
            }
        }
    }
}
