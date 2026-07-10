/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2598
 * Dataset record id: teacher::codenet_5e73e1490ed1f0da_variant_b::grounded_direct_v1
 * sample_id: codenet_5e73e1490ed1f0da_variant_b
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
int split_matrix_rows_into_two_tracks(const int *matrix, int rows, int cols) {
    const int max_rows = 4096;
    int row_score[4096];
    int stack0[4096];
    int stack1[4096];
    unsigned char tried[4096];
    unsigned char chosen[4096];
    int r, c;

    if (!matrix || rows <= 0 || cols <= 0 || rows > max_rows) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        long long acc = 0;
        int base = r * cols;
        for (c = 0; c < cols; ++c) {
            int idx = base + c;
            int v = matrix[idx];
            int up = (r > 0) ? matrix[idx - cols] : v;
            int down = (r + 1 < rows) ? matrix[idx + cols] : v;
            int left = (c > 0) ? matrix[idx - 1] : v;
            int right = (c + 1 < cols) ? matrix[idx + 1] : v;
            int lap = up + down + left + right - (v << 2);
            if (lap < 0) lap = -lap;
            acc += (long long)lap + (v >= 0 ? v : -v);
        }
        if (acc > 2147483647LL) acc = 2147483647LL;
        row_score[r] = (int)acc;
        tried[r] = 0;
    }

    {
        int top0 = -1;
        int top1 = -1;
        int pos = 0;

        while (pos >= 0) {
            int placed = 0;
            int cur;

            if (pos == rows) {
                return 1;
            }

            cur = row_score[pos];
            while (tried[pos] < 2 && !placed) {
                unsigned char lane = tried[pos]++;
                if (lane == 0) {
                    if (top0 < 0 || stack0[top0] <= cur) {
                        stack0[++top0] = cur;
                        chosen[pos] = 0;
                        placed = 1;
                    }
                } else {
                    if (top1 < 0 || stack1[top1] <= cur) {
                        stack1[++top1] = cur;
                        chosen[pos] = 1;
                        placed = 1;
                    }
                }
            }

            if (placed) {
                ++pos;
                if (pos < rows) {
                    tried[pos] = 0;
                }
            } else {
                tried[pos] = 0;
                --pos;
                if (pos >= 0) {
                    if (chosen[pos] == 0) --top0;
                    else --top1;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int split_matrix_rows_into_two_tracks(const int *matrix, int rows, int cols)
{
    const int max_rows = 4096;
    int row_score[4096];
    int stack0[4096];
    int stack1[4096];
    unsigned char tried[4096];
    unsigned char chosen[4096];
    int r;

    if (!matrix || rows <= 0 || cols <= 0 || rows > max_rows) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        long long acc = 0;
        int base = r * cols;
        const int *rowp = matrix + base;
        const int *upp = (r > 0) ? (rowp - cols) : rowp;
        const int *dnp = (r + 1 < rows) ? (rowp + cols) : rowp;

        {
            int c = 0;
            int v = rowp[c];
            int up = upp[c];
            int down = dnp[c];
            int left = v;
            int right = (cols > 1) ? rowp[c + 1] : v;
            int lap = up + down + left + right - (v << 2);
            if (lap < 0) lap = -lap;
            acc += (long long)lap + (v >= 0 ? v : -v);
        }

        if (cols > 2) {
            int c = 1;
            int interior_end = cols - 1;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t v_up = __riscv_vle32_v_i32m1((const int32_t *)(upp + c), vl);
                vint32m1_t v_down = __riscv_vle32_v_i32m1((const int32_t *)(dnp + c), vl);
                vint32m1_t v_left = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c - 1), vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c + 1), vl);
                vint32m1_t v_center = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);

                vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_up, v_down, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_left, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_right, vl);

                vint32m1_t v_neg4c = __riscv_vmul_vx_i32m1(v_center, -4, vl);
                vint32m1_t v_lap = __riscv_vadd_vv_i32m1(v_sum, v_neg4c, vl);

                vbool32_t m_lap = __riscv_vmslt_vx_i32m1_b32(v_lap, 0, vl);
                vint32m1_t v_lap_abs = __riscv_vmerge_vvm_i32m1(v_lap, __riscv_vneg_v_i32m1(v_lap, vl), m_lap, vl);
                vbool32_t m_v = __riscv_vmslt_vx_i32m1_b32(v_center, 0, vl);
                vint32m1_t v_v_abs = __riscv_vmerge_vvm_i32m1(v_center, __riscv_vneg_v_i32m1(v_center, vl), m_v, vl);

                vint32m1_t v_term = __riscv_vadd_vv_i32m1(v_lap_abs, v_v_abs, vl);
                vacc = __riscv_vwadd_wv_i64m2(vacc, v_term, vl);

                c += (int)vl;
            }

            size_t vl64m1 = __riscv_vsetvl_e64m1((size_t)1);
            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl64m1);

            size_t vl64 = __riscv_vsetvl_e64m2(vlmax);
            vint64m1_t v_red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl64);
            acc += (long long)__riscv_vmv_x_s_i64m1_i64(v_red);
        }

        if (cols > 1) {
            int c = cols - 1;
            int v = rowp[c];
            int up = upp[c];
            int down = dnp[c];
            int left = rowp[c - 1];
            int right = v;
            int lap = up + down + left + right - (v << 2);
            if (lap < 0) lap = -lap;
            acc += (long long)lap + (v >= 0 ? v : -v);
        }

        if (acc > 2147483647LL) acc = 2147483647LL;
        row_score[r] = (int)acc;
        tried[r] = 0;
    }

    {
        int top0 = -1;
        int top1 = -1;
        int pos = 0;

        while (pos >= 0) {
            int placed = 0;
            int cur;

            if (pos == rows) {
                return 1;
            }

            cur = row_score[pos];
            while (tried[pos] < 2 && !placed) {
                unsigned char lane = tried[pos]++;
                if (lane == 0) {
                    if (top0 < 0 || stack0[top0] <= cur) {
                        stack0[++top0] = cur;
                        chosen[pos] = 0;
                        placed = 1;
                    }
                } else {
                    if (top1 < 0 || stack1[top1] <= cur) {
                        stack1[++top1] = cur;
                        chosen[pos] = 1;
                        placed = 1;
                    }
                }
            }

            if (placed) {
                ++pos;
                if (pos < rows) {
                    tried[pos] = 0;
                }
            } else {
                tried[pos] = 0;
                --pos;
                if (pos >= 0) {
                    if (chosen[pos] == 0) --top0;
                    else --top1;
                }
            }
        }
    }

    return 0;
}
