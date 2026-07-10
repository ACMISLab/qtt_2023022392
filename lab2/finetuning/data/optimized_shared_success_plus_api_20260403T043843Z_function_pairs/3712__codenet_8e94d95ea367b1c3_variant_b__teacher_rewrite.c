/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3712
 * Dataset record id: teacher::codenet_8e94d95ea367b1c3_variant_b::grounded_direct_v1
 * sample_id: codenet_8e94d95ea367b1c3_variant_b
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
long long max_future_neighborhood_delta(const int *matrix, int rows, int cols, int radius) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    long long best = 0;
    int has_pair = 0;
    int total = rows * cols;

    for (int idx1 = 0; idx1 < total; ++idx1) {
        int r1 = idx1 / cols;
        int c1 = idx1 % cols;
        long long sum1 = 0;

        for (int dr = -radius; dr <= radius; ++dr) {
            int rr = r1 + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -radius; dc <= radius; ++dc) {
                int cc = c1 + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                sum1 += matrix[rr * cols + cc];
            }
        }

        for (int idx2 = idx1 + 1; idx2 < total; ++idx2) {
            int r2 = idx2 / cols;
            int c2 = idx2 % cols;
            long long sum2 = 0;

            for (int dr = -radius; dr <= radius; ++dr) {
                int rr = r2 + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -radius; dc <= radius; ++dc) {
                    int cc = c2 + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum2 += matrix[rr * cols + cc];
                }
            }

            long long delta = sum2 - sum1;
            if (!has_pair || delta > best) {
                best = delta;
                has_pair = 1;
            }
        }
    }

    return has_pair ? best : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long max_future_neighborhood_delta(const int *matrix, int rows, int cols, int radius)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int total = rows * cols;
    if (total < 2) {
        return 0;
    }

    const int ps_stride = cols + 1;
    const size_t ps_elems = (size_t)(rows + 1) * (size_t)ps_stride;

    long long *ps = (long long *)calloc(ps_elems, sizeof(long long));
    if (ps == 0) {
        return 0;
    }

    long long *row_ps = (long long *)malloc((size_t)ps_stride * sizeof(long long));
    if (row_ps == 0) {
        free(ps);
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;
        long long running = 0;
        row_ps[0] = 0;
        for (int c = 0; c < cols; ++c) {
            running += (long long)row[c];
            row_ps[c + 1] = running;
        }

        const long long *ps_prev = ps + (size_t)r * (size_t)ps_stride + 1;
        long long *ps_cur = ps + (size_t)(r + 1) * (size_t)ps_stride + 1;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            vint64m1_t vprev = __riscv_vle64_v_i64m1((const int64_t *)(ps_prev + c), vl);
            vint64m1_t vrow = __riscv_vle64_v_i64m1((const int64_t *)(row_ps + 1 + c), vl);
            vint64m1_t vcur = __riscv_vadd_vv_i64m1(vprev, vrow, vl);
            __riscv_vse64_v_i64m1((int64_t *)(ps_cur + c), vcur, vl);
            c += (int)vl;
        }
    }

    int r1_00 = radius;
    if (r1_00 >= rows) {
        r1_00 = rows - 1;
    }
    int c1_00 = radius;
    if (c1_00 >= cols) {
        c1_00 = cols - 1;
    }

    const long long *ps_top00 = ps;
    const long long *ps_bot00 = ps + (size_t)(r1_00 + 1) * (size_t)ps_stride;
    long long sum0 = ps_bot00[c1_00 + 1] - ps_top00[c1_00 + 1] - ps_bot00[0] + ps_top00[0];

    long long min_seen = sum0;
    long long best_scalar = (-9223372036854775807LL - 1);

    const int interior_start = radius;
    const int interior_end = cols - radius;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)cols);
    const vuint64m1_t vid = __riscv_vid_v_u64m1(vlmax);
    vint64m1_t best_acc = __riscv_vmv_v_x_i64m1((-9223372036854775807LL - 1), vlmax);
    const vbool64_t mask0 = __riscv_vmseq_vx_u64m1_b64(vid, 0, vlmax);

    for (int r = 0; r < rows; ++r) {
        int r0 = r - radius;
        if (r0 < 0) {
            r0 = 0;
        }
        int r1 = r + radius;
        if (r1 >= rows) {
            r1 = rows - 1;
        }

        const long long *ps_top = ps + (size_t)r0 * (size_t)ps_stride;
        const long long *ps_bot = ps + (size_t)(r1 + 1) * (size_t)ps_stride;

        int c = (r == 0) ? 1 : 0;
        int left_end = interior_start;
        if (left_end > cols) {
            left_end = cols;
        }

        for (; c < left_end; ++c) {
            int c0 = c - radius;
            if (c0 < 0) {
                c0 = 0;
            }
            int c1 = c + radius;
            if (c1 >= cols) {
                c1 = cols - 1;
            }
            long long sum = ps_bot[c1 + 1] - ps_top[c1 + 1] - ps_bot[c0] + ps_top[c0];
            long long delta = sum - min_seen;
            if (delta > best_scalar) {
                best_scalar = delta;
            }
            if (sum < min_seen) {
                min_seen = sum;
            }
        }

        if (interior_end > interior_start && c < interior_end) {
            int vec_cols = interior_end - c;
            for (int step = 0; step < vec_cols; step += (int)vlmax) {
                int rem = vec_cols - step;
                vbool64_t active = __riscv_vmsltu_vx_u64m1_b64(vid, (uint64_t)rem, vlmax);
                vbool64_t inactive = __riscv_vmnot_m_b64(active, vlmax);

                int cb = c + step;

                const long long *A = ps_bot + (cb + radius + 1);
                const long long *B = ps_top + (cb + radius + 1);
                const long long *C = ps_bot + (cb - radius);
                const long long *D = ps_top + (cb - radius);

                vint64m1_t vA = __riscv_vle64_v_i64m1_m(active, (const int64_t *)A, vlmax);
                vint64m1_t vB = __riscv_vle64_v_i64m1_m(active, (const int64_t *)B, vlmax);
                vint64m1_t vC = __riscv_vle64_v_i64m1_m(active, (const int64_t *)C, vlmax);
                vint64m1_t vD = __riscv_vle64_v_i64m1_m(active, (const int64_t *)D, vlmax);

                vint64m1_t vSum = __riscv_vadd_vv_i64m1(__riscv_vsub_vv_i64m1(vA, vB, vlmax),
                                                       __riscv_vsub_vv_i64m1(vD, vC, vlmax), vlmax);
                vSum = __riscv_vmerge_vxm_i64m1(vSum, 9223372036854775807LL, inactive, vlmax);

                vint64m1_t vprefix = vSum;
                for (size_t off = 1; off < vlmax; off <<= 1) {
                    vint64m1_t vsh = __riscv_vslideup_vx_i64m1(vprefix, vprefix, off, vlmax);
                    vprefix = __riscv_vmin_vv_i64m1(vprefix, vsh, vlmax);
                }

                vint64m1_t vprev = __riscv_vslideup_vx_i64m1(vprefix, vprefix, 1, vlmax);
                vprev = __riscv_vmerge_vxm_i64m1(vprev, 9223372036854775807LL, mask0, vlmax);

                vint64m1_t vminprev = __riscv_vmv_v_x_i64m1(min_seen, vlmax);
                vminprev = __riscv_vmin_vv_i64m1(vminprev, vprev, vlmax);

                vint64m1_t vgain = __riscv_vsub_vv_i64m1(vSum, vminprev, vlmax);
                vgain = __riscv_vmerge_vxm_i64m1(vgain, (-9223372036854775807LL - 1), inactive, vlmax);
                best_acc = __riscv_vmax_vv_i64m1(best_acc, vgain, vlmax);

                vint64m1_t vlast = __riscv_vslidedown_vx_i64m1(vprefix, (size_t)(rem - 1), vlmax);
                long long block_min = __riscv_vmv_x_s_i64m1_i64(vlast);
                if (block_min < min_seen) {
                    min_seen = block_min;
                }
            }
            c = interior_end;
        }

        for (; c < cols; ++c) {
            int c0 = c - radius;
            if (c0 < 0) {
                c0 = 0;
            }
            int c1 = c + radius;
            if (c1 >= cols) {
                c1 = cols - 1;
            }
            long long sum = ps_bot[c1 + 1] - ps_top[c1 + 1] - ps_bot[c0] + ps_top[c0];
            long long delta = sum - min_seen;
            if (delta > best_scalar) {
                best_scalar = delta;
            }
            if (sum < min_seen) {
                min_seen = sum;
            }
        }
    }

    vint64m1_t init = __riscv_vmv_v_x_i64m1((-9223372036854775807LL - 1), vlmax);
    vint64m1_t red = __riscv_vredmax_vs_i64m1_i64m1(best_acc, init, vlmax);
    long long best_vec = __riscv_vmv_x_s_i64m1_i64(red);
    if (best_vec > best_scalar) {
        best_scalar = best_vec;
    }

    free(row_ps);
    free(ps);
    return best_scalar;
}
