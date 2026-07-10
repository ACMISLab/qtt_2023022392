/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1668
 * Dataset record id: teacher::codenet_3b84320e97950bc8_variant_b::grounded_direct_v1
 * sample_id: codenet_3b84320e97950bc8_variant_b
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
int count_neighbor_sum_cross_matches(int rows, int cols, const int a[rows][cols], const int b[rows][cols]) {
    int matches = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    sum += a[nr][nc];
                }
            }

            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = c - 1;
            int c1 = c + 1;
            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    if (b[rr][cc] == sum) {
                        ++matches;
                    }
                }
            }
        }
    }
    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighbor_sum_cross_matches(int rows, int cols, const int a[rows][cols], const int b[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int matches = 0;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int r0 = (r > 0) ? (r - 1) : 0;
                int r1 = (r + 1 < rows) ? (r + 1) : (rows - 1);
                int c0 = (c > 0) ? (c - 1) : 0;
                int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);

                int sum = 0;
                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        sum += a[rr][cc];
                    }
                }

                for (int rr = r0; rr <= r1; ++rr) {
                    for (int cc = c0; cc <= c1; ++cc) {
                        if (rr == r && cc == c) {
                            continue;
                        }
                        if (b[rr][cc] == sum) {
                            ++matches;
                        }
                    }
                }
            }
        }
        return matches;
    }

    for (int c = 0; c < cols; ++c) {
        int r = 0;
        int r0 = 0;
        int r1 = 1;
        int c0 = (c > 0) ? (c - 1) : 0;
        int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);

        int sum = 0;
        for (int rr = r0; rr <= r1; ++rr) {
            for (int cc = c0; cc <= c1; ++cc) {
                sum += a[rr][cc];
            }
        }

        for (int rr = r0; rr <= r1; ++rr) {
            for (int cc = c0; cc <= c1; ++cc) {
                if (rr == r && cc == c) {
                    continue;
                }
                if (b[rr][cc] == sum) {
                    ++matches;
                }
            }
        }
    }

    for (int r = 1; r <= rows - 2; ++r) {
        {
            int c = 0;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = 0;
            int c1 = 1;

            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += a[rr][cc];
                }
            }

            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    if (b[rr][cc] == sum) {
                        ++matches;
                    }
                }
            }
        }

        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 2));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vrow = vzero;

        int c = 1;
        for (; c + (int)vl <= cols - 1; c += (int)vl) {
            const int32_t *am1_l = (const int32_t *)&a[r - 1][c - 1];
            const int32_t *am1_c = (const int32_t *)&a[r - 1][c];
            const int32_t *am1_r = (const int32_t *)&a[r - 1][c + 1];

            const int32_t *a0_l = (const int32_t *)&a[r][c - 1];
            const int32_t *a0_c = (const int32_t *)&a[r][c];
            const int32_t *a0_r = (const int32_t *)&a[r][c + 1];

            const int32_t *ap1_l = (const int32_t *)&a[r + 1][c - 1];
            const int32_t *ap1_c = (const int32_t *)&a[r + 1][c];
            const int32_t *ap1_r = (const int32_t *)&a[r + 1][c + 1];

            vint32m1_t vm1_l = __riscv_vle32_v_i32m1(am1_l, vl);
            vint32m1_t vm1_c = __riscv_vle32_v_i32m1(am1_c, vl);
            vint32m1_t vm1_r = __riscv_vle32_v_i32m1(am1_r, vl);

            vint32m1_t v0_l = __riscv_vle32_v_i32m1(a0_l, vl);
            vint32m1_t v0_c = __riscv_vle32_v_i32m1(a0_c, vl);
            vint32m1_t v0_r = __riscv_vle32_v_i32m1(a0_r, vl);

            vint32m1_t vp1_l = __riscv_vle32_v_i32m1(ap1_l, vl);
            vint32m1_t vp1_c = __riscv_vle32_v_i32m1(ap1_c, vl);
            vint32m1_t vp1_r = __riscv_vle32_v_i32m1(ap1_r, vl);

            vint32m1_t s_m1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vm1_l, vm1_c, vl), vm1_r, vl);
            vint32m1_t s_0 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v0_l, v0_c, vl), v0_r, vl);
            vint32m1_t s_p1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vp1_l, vp1_c, vl), vp1_r, vl);
            vint32m1_t sumv = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(s_m1, s_0, vl), s_p1, vl);

            const int32_t *bm1_l = (const int32_t *)&b[r - 1][c - 1];
            const int32_t *bm1_c = (const int32_t *)&b[r - 1][c];
            const int32_t *bm1_r = (const int32_t *)&b[r - 1][c + 1];

            const int32_t *b0_l = (const int32_t *)&b[r][c - 1];
            const int32_t *b0_r = (const int32_t *)&b[r][c + 1];

            const int32_t *bp1_l = (const int32_t *)&b[r + 1][c - 1];
            const int32_t *bp1_c = (const int32_t *)&b[r + 1][c];
            const int32_t *bp1_r = (const int32_t *)&b[r + 1][c + 1];

            vint32m1_t vb;
            vbool32_t m;
            vint32m1_t vinc;

            vb = __riscv_vle32_v_i32m1(bm1_l, vl);
            m = __riscv_vmseq_vv_i32m1_b32(vb, sumv, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vrow = __riscv_vadd_vv_i32m1(vrow, vinc, vl);

            vb = __riscv_vle32_v_i32m1(bm1_c, vl);
            m = __riscv_vmseq_vv_i32m1_b32(vb, sumv, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vrow = __riscv_vadd_vv_i32m1(vrow, vinc, vl);

            vb = __riscv_vle32_v_i32m1(bm1_r, vl);
            m = __riscv_vmseq_vv_i32m1_b32(vb, sumv, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vrow = __riscv_vadd_vv_i32m1(vrow, vinc, vl);

            vb = __riscv_vle32_v_i32m1(b0_l, vl);
            m = __riscv_vmseq_vv_i32m1_b32(vb, sumv, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vrow = __riscv_vadd_vv_i32m1(vrow, vinc, vl);

            vb = __riscv_vle32_v_i32m1(b0_r, vl);
            m = __riscv_vmseq_vv_i32m1_b32(vb, sumv, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vrow = __riscv_vadd_vv_i32m1(vrow, vinc, vl);

            vb = __riscv_vle32_v_i32m1(bp1_l, vl);
            m = __riscv_vmseq_vv_i32m1_b32(vb, sumv, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vrow = __riscv_vadd_vv_i32m1(vrow, vinc, vl);

            vb = __riscv_vle32_v_i32m1(bp1_c, vl);
            m = __riscv_vmseq_vv_i32m1_b32(vb, sumv, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vrow = __riscv_vadd_vv_i32m1(vrow, vinc, vl);

            vb = __riscv_vle32_v_i32m1(bp1_r, vl);
            m = __riscv_vmseq_vv_i32m1_b32(vb, sumv, vl);
            vinc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
            vrow = __riscv_vadd_vv_i32m1(vrow, vinc, vl);
        }

        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vrow, vzero, vl);
        matches += __riscv_vmv_x_s_i32m1_i32(vsum);

        for (int cc = c; cc <= cols - 2; ++cc) {
            int sum = 0;
            sum += a[r - 1][cc - 1];
            sum += a[r - 1][cc];
            sum += a[r - 1][cc + 1];
            sum += a[r][cc - 1];
            sum += a[r][cc];
            sum += a[r][cc + 1];
            sum += a[r + 1][cc - 1];
            sum += a[r + 1][cc];
            sum += a[r + 1][cc + 1];

            if (b[r - 1][cc - 1] == sum) ++matches;
            if (b[r - 1][cc] == sum) ++matches;
            if (b[r - 1][cc + 1] == sum) ++matches;
            if (b[r][cc - 1] == sum) ++matches;
            if (b[r][cc + 1] == sum) ++matches;
            if (b[r + 1][cc - 1] == sum) ++matches;
            if (b[r + 1][cc] == sum) ++matches;
            if (b[r + 1][cc + 1] == sum) ++matches;
        }

        {
            int c_last = cols - 1;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = cols - 2;
            int c1 = cols - 1;

            int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += a[rr][cc];
                }
            }
            for (int rr = r0; rr <= r1; ++rr) {
                for (int cc = c0; cc <= c1; ++cc) {
                    if (rr == r && cc == c_last) {
                        continue;
                    }
                    if (b[rr][cc] == sum) {
                        ++matches;
                    }
                }
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        int r = rows - 1;
        int r0 = rows - 2;
        int r1 = rows - 1;
        int c0 = (c > 0) ? (c - 1) : 0;
        int c1 = (c + 1 < cols) ? (c + 1) : (cols - 1);

        int sum = 0;
        for (int rr = r0; rr <= r1; ++rr) {
            for (int cc = c0; cc <= c1; ++cc) {
                sum += a[rr][cc];
            }
        }

        for (int rr = r0; rr <= r1; ++rr) {
            for (int cc = c0; cc <= c1; ++cc) {
                if (rr == r && cc == c) {
                    continue;
                }
                if (b[rr][cc] == sum) {
                    ++matches;
                }
            }
        }
    }

    return matches;
}
