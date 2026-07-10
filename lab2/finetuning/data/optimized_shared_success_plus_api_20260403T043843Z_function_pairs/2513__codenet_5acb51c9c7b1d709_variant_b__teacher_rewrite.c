/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2513
 * Dataset record id: teacher::codenet_5acb51c9c7b1d709_variant_b::grounded_direct_v1
 * sample_id: codenet_5acb51c9c7b1d709_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int neighborhood_block_delta(const int *a, const int *b, int rows, int cols) {
    long long score_a = 0;
    long long score_b = 0;
    int br, bc, r, c, dr, dc;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        for (bc = 0; bc < cols; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols) {
                c_end = cols;
            }

            for (r = br; r < r_end; ++r) {
                for (c = bc; c < c_end; ++c) {
                    int idx = r * cols + c;
                    int local_a = 0;
                    int local_b = 0;

                    for (dr = -1; dr <= 1; ++dr) {
                        int nr = r + dr;
                        if (nr < 0 || nr >= rows) {
                            continue;
                        }
                        for (dc = -1; dc <= 1; ++dc) {
                            int nc = c + dc;
                            if (nc < 0 || nc >= cols) {
                                continue;
                            }
                            int nidx = nr * cols + nc;
                            local_a += a[nidx];
                            local_b += b[nidx];
                        }
                    }

                    score_a += (long long)local_a * a[idx];
                    score_b += (long long)local_b * b[idx];
                }
            }
        }
    }

    return (int)(score_b - score_a);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_block_delta(const int *a, const int *b, int rows, int cols)
{
    long long score_a_scalar = 0;
    long long score_b_scalar = 0;

    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    const int32_t *pa = (const int32_t *)a;
    const int32_t *pb = (const int32_t *)b;

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc_a = __riscv_vmv_v_x_i64m2(0, vl);
    vint64m2_t vacc_b = __riscv_vmv_v_x_i64m2(0, vl);

    for (int r = 0; r < rows; ++r) {
        const int32_t *a_up = (r > 0) ? (pa + (r - 1) * cols) : (const int32_t *)0;
        const int32_t *a_mid = pa + r * cols;
        const int32_t *a_dn = (r + 1 < rows) ? (pa + (r + 1) * cols) : (const int32_t *)0;

        const int32_t *b_up = (r > 0) ? (pb + (r - 1) * cols) : (const int32_t *)0;
        const int32_t *b_mid = pb + r * cols;
        const int32_t *b_dn = (r + 1 < rows) ? (pb + (r + 1) * cols) : (const int32_t *)0;

        int c = 1;
        int vec_limit = (int)(cols - 1 - (int)vl);
        for (; c <= vec_limit; c += (int)vl) {
            vint32m1_t local_a = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t local_b = __riscv_vmv_v_x_i32m1(0, vl);

            if (a_up != (const int32_t *)0) {
                vint32m1_t ua_l = __riscv_vle32_v_i32m1(a_up + c - 1, vl);
                vint32m1_t ua_m = __riscv_vle32_v_i32m1(a_up + c, vl);
                vint32m1_t ua_r = __riscv_vle32_v_i32m1(a_up + c + 1, vl);
                vint32m1_t ub_l = __riscv_vle32_v_i32m1(b_up + c - 1, vl);
                vint32m1_t ub_m = __riscv_vle32_v_i32m1(b_up + c, vl);
                vint32m1_t ub_r = __riscv_vle32_v_i32m1(b_up + c + 1, vl);

                vint32m1_t ua_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(ua_l, ua_m, vl), ua_r, vl);
                vint32m1_t ub_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(ub_l, ub_m, vl), ub_r, vl);

                local_a = __riscv_vadd_vv_i32m1(local_a, ua_sum, vl);
                local_b = __riscv_vadd_vv_i32m1(local_b, ub_sum, vl);
            }

            {
                vint32m1_t ma_l = __riscv_vle32_v_i32m1(a_mid + c - 1, vl);
                vint32m1_t ma_m = __riscv_vle32_v_i32m1(a_mid + c, vl);
                vint32m1_t ma_r = __riscv_vle32_v_i32m1(a_mid + c + 1, vl);
                vint32m1_t mb_l = __riscv_vle32_v_i32m1(b_mid + c - 1, vl);
                vint32m1_t mb_m = __riscv_vle32_v_i32m1(b_mid + c, vl);
                vint32m1_t mb_r = __riscv_vle32_v_i32m1(b_mid + c + 1, vl);

                vint32m1_t ma_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(ma_l, ma_m, vl), ma_r, vl);
                vint32m1_t mb_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(mb_l, mb_m, vl), mb_r, vl);

                local_a = __riscv_vadd_vv_i32m1(local_a, ma_sum, vl);
                local_b = __riscv_vadd_vv_i32m1(local_b, mb_sum, vl);

                if (a_dn != (const int32_t *)0) {
                    vint32m1_t da_l = __riscv_vle32_v_i32m1(a_dn + c - 1, vl);
                    vint32m1_t da_m = __riscv_vle32_v_i32m1(a_dn + c, vl);
                    vint32m1_t da_r = __riscv_vle32_v_i32m1(a_dn + c + 1, vl);
                    vint32m1_t db_l = __riscv_vle32_v_i32m1(b_dn + c - 1, vl);
                    vint32m1_t db_m = __riscv_vle32_v_i32m1(b_dn + c, vl);
                    vint32m1_t db_r = __riscv_vle32_v_i32m1(b_dn + c + 1, vl);

                    vint32m1_t da_sum =
                        __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(da_l, da_m, vl),
                                              da_r, vl);
                    vint32m1_t db_sum =
                        __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(db_l, db_m, vl),
                                              db_r, vl);

                    local_a = __riscv_vadd_vv_i32m1(local_a, da_sum, vl);
                    local_b = __riscv_vadd_vv_i32m1(local_b, db_sum, vl);
                }

                vint64m2_t prod_a = __riscv_vwmul_vv_i64m2(local_a, ma_m, vl);
                vint64m2_t prod_b = __riscv_vwmul_vv_i64m2(local_b, mb_m, vl);

                vacc_a = __riscv_vadd_vv_i64m2(vacc_a, prod_a, vl);
                vacc_b = __riscv_vadd_vv_i64m2(vacc_b, prod_b, vl);
            }
        }

        for (; c < cols - 1; ++c) {
            int local_a = a_mid[c - 1] + a_mid[c] + a_mid[c + 1];
            int local_b = b_mid[c - 1] + b_mid[c] + b_mid[c + 1];
            if (a_up != (const int32_t *)0) {
                local_a += a_up[c - 1] + a_up[c] + a_up[c + 1];
                local_b += b_up[c - 1] + b_up[c] + b_up[c + 1];
            }
            if (a_dn != (const int32_t *)0) {
                local_a += a_dn[c - 1] + a_dn[c] + a_dn[c + 1];
                local_b += b_dn[c - 1] + b_dn[c] + b_dn[c + 1];
            }

            score_a_scalar += (long long)local_a * (long long)a_mid[c];
            score_b_scalar += (long long)local_b * (long long)b_mid[c];
        }

        {
            int cc = 0;
            int local_a = 0;
            int local_b = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = cc + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int nidx = nr * cols + nc;
                    local_a += a[nidx];
                    local_b += b[nidx];
                }
            }
            int idx = r * cols + cc;
            score_a_scalar += (long long)local_a * (long long)a[idx];
            score_b_scalar += (long long)local_b * (long long)b[idx];
        }

        if (cols > 1) {
            int cc = cols - 1;
            int local_a = 0;
            int local_b = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = cc + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }
                    int nidx = nr * cols + nc;
                    local_a += a[nidx];
                    local_b += b[nidx];
                }
            }
            int idx = r * cols + cc;
            score_a_scalar += (long long)local_a * (long long)a[idx];
            score_b_scalar += (long long)local_b * (long long)b[idx];
        }
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red_a = __riscv_vredsum_vs_i64m2_i64m1(vacc_a, v0, vl);
    vint64m1_t red_b = __riscv_vredsum_vs_i64m2_i64m1(vacc_b, v0, vl);

    int64_t vec_sum_a = 0;
    int64_t vec_sum_b = 0;
    size_t vl1 = __riscv_vsetvl_e64m1(1);
    __riscv_vse64_v_i64m1(&vec_sum_a, red_a, vl1);
    __riscv_vse64_v_i64m1(&vec_sum_b, red_b, vl1);

    long long score_a = score_a_scalar + (long long)vec_sum_a;
    long long score_b = score_b_scalar + (long long)vec_sum_b;
    return (int)(score_b - score_a);
}
