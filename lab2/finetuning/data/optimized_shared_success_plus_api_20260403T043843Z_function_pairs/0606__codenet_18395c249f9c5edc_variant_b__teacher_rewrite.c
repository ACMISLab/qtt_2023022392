/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0606
 * Dataset record id: teacher::codenet_18395c249f9c5edc_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_18395c249f9c5edc_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
double compute_waiting_heatmap_score(const int *turnaround, const int *burst, int rows, int cols, int stride)
{
    if (turnaround == 0 || burst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0.0;
    }

    long long sum = 0;
    long long n = 0;
    int block_r = 0;

    while (block_r < rows) {
        int block_c = 0;
        int r_end = block_r + 2;
        if (r_end > rows) r_end = rows;

        while (block_c < cols) {
            int c_end = block_c + 2;
            if (c_end > cols) c_end = cols;

            int r = block_r;
            while (r < r_end) {
                int c = block_c;
                while (c < c_end) {
                    int idx = r * stride + c;
                    int w = turnaround[idx] - burst[idx];
                    long long acc = (long long)w;
                    int neighbors = 1;

                    if (r > 0) {
                        int up = (r - 1) * stride + c;
                        acc += (long long)(turnaround[up] - burst[up]);
                        neighbors++;
                    }
                    if (r + 1 < rows) {
                        int down = (r + 1) * stride + c;
                        acc += (long long)(turnaround[down] - burst[down]);
                        neighbors++;
                    }
                    if (c > 0) {
                        int left = r * stride + (c - 1);
                        acc += (long long)(turnaround[left] - burst[left]);
                        neighbors++;
                    }
                    if (c + 1 < cols) {
                        int right = r * stride + (c + 1);
                        acc += (long long)(turnaround[right] - burst[right]);
                        neighbors++;
                    }

                    if (acc < 0) acc = 0;
                    sum += acc / neighbors;
                    n++;
                    c++;
                }
                r++;
            }

            block_c += 2;
        }

        block_r += 2;
    }

    return n ? (double)sum / (double)n : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double compute_waiting_heatmap_score(const int *turnaround, const int *burst, int rows, int cols, int stride)
{
    if (turnaround == 0 || burst == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0.0;
    }

    long long sum = 0;
    const long long n = (long long)rows * (long long)cols;

    {
        const int r = 0;
        const int *trow = turnaround + (size_t)r * (size_t)stride;
        const int *brow = burst + (size_t)r * (size_t)stride;
        for (int c = 0; c < cols; ++c) {
            long long acc = (long long)(trow[c] - brow[c]);
            int neighbors = 1;

            if (rows > 1) {
                const int *t_down = trow + stride;
                const int *b_down = brow + stride;
                acc += (long long)(t_down[c] - b_down[c]);
                neighbors++;
            }
            if (c > 0) {
                acc += (long long)(trow[c - 1] - brow[c - 1]);
                neighbors++;
            }
            if (c + 1 < cols) {
                acc += (long long)(trow[c + 1] - brow[c + 1]);
                neighbors++;
            }

            if (acc < 0) acc = 0;
            sum += acc / neighbors;
        }
    }

    for (int r = 1; r + 1 < rows; ++r) {
        const int *trow = turnaround + (size_t)r * (size_t)stride;
        const int *brow = burst + (size_t)r * (size_t)stride;
        const int *t_up = trow - stride;
        const int *b_up = brow - stride;
        const int *t_down = trow + stride;
        const int *b_down = brow + stride;

        {
            long long acc = (long long)(trow[0] - brow[0]);
            int neighbors = 1;
            acc += (long long)(t_up[0] - b_up[0]);
            acc += (long long)(t_down[0] - b_down[0]);
            neighbors += 2;
            if (cols > 1) {
                acc += (long long)(trow[1] - brow[1]);
                neighbors++;
            }
            if (acc < 0) acc = 0;
            sum += acc / neighbors;
        }

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                const int *t_center = trow + c;
                const int *b_center = brow + c;
                const int *t_u = t_center - stride;
                const int *b_u = b_center - stride;
                const int *t_d = t_center + stride;
                const int *b_d = b_center + stride;
                const int *t_l = t_center - 1;
                const int *b_l = b_center - 1;
                const int *t_r = t_center + 1;
                const int *b_r = b_center + 1;

                vint32m1_t v_tc = __riscv_vle32_v_i32m1(t_center, vl);
                vint32m1_t v_bc = __riscv_vle32_v_i32m1(b_center, vl);
                vint32m1_t v_tu = __riscv_vle32_v_i32m1(t_u, vl);
                vint32m1_t v_bu = __riscv_vle32_v_i32m1(b_u, vl);
                vint32m1_t v_td = __riscv_vle32_v_i32m1(t_d, vl);
                vint32m1_t v_bd = __riscv_vle32_v_i32m1(b_d, vl);
                vint32m1_t v_tl = __riscv_vle32_v_i32m1(t_l, vl);
                vint32m1_t v_bl = __riscv_vle32_v_i32m1(b_l, vl);
                vint32m1_t v_tr = __riscv_vle32_v_i32m1(t_r, vl);
                vint32m1_t v_br = __riscv_vle32_v_i32m1(b_r, vl);

                vint32m1_t v_dc = __riscv_vsub_vv_i32m1(v_tc, v_bc, vl);
                vint32m1_t v_du = __riscv_vsub_vv_i32m1(v_tu, v_bu, vl);
                vint32m1_t v_dd = __riscv_vsub_vv_i32m1(v_td, v_bd, vl);
                vint32m1_t v_dl = __riscv_vsub_vv_i32m1(v_tl, v_bl, vl);
                vint32m1_t v_dr = __riscv_vsub_vv_i32m1(v_tr, v_br, vl);

                vint64m2_t v_acc = __riscv_vwadd_vv_i64m2(v_dc, v_du, vl);
                v_acc = __riscv_vwadd_wv_i64m2(v_acc, v_dd, vl);
                v_acc = __riscv_vwadd_wv_i64m2(v_acc, v_dl, vl);
                v_acc = __riscv_vwadd_wv_i64m2(v_acc, v_dr, vl);

                v_acc = __riscv_vmax_vx_i64m2(v_acc, 0, vl);

                vuint64m2_t v_uacc = __riscv_vreinterpret_v_i64m2_u64m2(v_acc);
                vuint64m2_t v_high = __riscv_vmulhu_vx_u64m2(v_uacc, 0xCCCCCCCCCCCCCCCDULL, vl);
                vuint64m2_t v_q = __riscv_vsrl_vx_u64m2(v_high, 2, vl);

                vuint64m1_t v_init = __riscv_vmv_v_x_u64m1(0, 1);
                vuint64m1_t v_red = __riscv_vredsum_vs_u64m2_u64m1(v_q, v_init, vl);
                unsigned long long partial = __riscv_vmv_x_s_u64m1_u64(v_red);
                sum += (long long)partial;

                c += (int)vl;
            }
        }

        if (cols > 1) {
            const int c = cols - 1;
            long long acc = (long long)(trow[c] - brow[c]);
            int neighbors = 1;
            acc += (long long)(t_up[c] - b_up[c]);
            acc += (long long)(t_down[c] - b_down[c]);
            neighbors += 2;
            acc += (long long)(trow[c - 1] - brow[c - 1]);
            neighbors++;
            if (acc < 0) acc = 0;
            sum += acc / neighbors;
        }
    }

    if (rows > 1) {
        const int r = rows - 1;
        const int *trow = turnaround + (size_t)r * (size_t)stride;
        const int *brow = burst + (size_t)r * (size_t)stride;
        const int *t_up = trow - stride;
        const int *b_up = brow - stride;

        for (int c = 0; c < cols; ++c) {
            long long acc = (long long)(trow[c] - brow[c]);
            int neighbors = 1;

            acc += (long long)(t_up[c] - b_up[c]);
            neighbors++;

            if (c > 0) {
                acc += (long long)(trow[c - 1] - brow[c - 1]);
                neighbors++;
            }
            if (c + 1 < cols) {
                acc += (long long)(trow[c + 1] - brow[c + 1]);
                neighbors++;
            }

            if (acc < 0) acc = 0;
            sum += acc / neighbors;
        }
    }

    return n ? (double)sum / (double)n : 0.0;
}
