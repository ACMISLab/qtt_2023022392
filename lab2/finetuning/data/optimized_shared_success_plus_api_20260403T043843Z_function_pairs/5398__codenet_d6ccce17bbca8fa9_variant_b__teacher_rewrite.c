/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5398
 * Dataset record id: teacher::codenet_d6ccce17bbca8fa9_variant_b::grounded_direct_v1
 * sample_id: codenet_d6ccce17bbca8fa9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int trace_cycle_neighborhood_sum(const int *next_idx,
                                 const int *matrix,
                                 int rows,
                                 int cols,
                                 int start_r,
                                 int start_c,
                                 long long *sum_out)
{
    if (!next_idx || !matrix || !sum_out || rows <= 0 || cols <= 0) {
        return -1;
    }

    long long total_ll = (long long)rows * (long long)cols;
    if (total_ll <= 0 || total_ll > 2147483647LL) {
        return -1;
    }
    int total = (int)total_ll;

    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return -1;
    }

    int tortoise = start_r * cols + start_c;
    int hare = tortoise;
    int steps = 0;

    do {
        int t_next = next_idx[tortoise];
        int h_next1 = next_idx[hare];
        if (t_next < 0 || t_next >= total || h_next1 < 0 || h_next1 >= total) {
            return -2;
        }

        int h_next2 = next_idx[h_next1];
        if (h_next2 < 0 || h_next2 >= total) {
            return -2;
        }

        tortoise = t_next;
        hare = h_next2;
        steps++;

        if (steps > total * 2) {
            return -3;
        }
    } while (tortoise != hare);

    tortoise = start_r * cols + start_c;
    while (tortoise != hare) {
        int t_next = next_idx[tortoise];
        int h_next = next_idx[hare];
        if (t_next < 0 || t_next >= total || h_next < 0 || h_next >= total) {
            return -2;
        }
        tortoise = t_next;
        hare = h_next;
    }

    int cycle_start = tortoise;
    int cur = cycle_start;
    int cycle_len = 0;
    long long acc = 0;

    do {
        int r = cur / cols;
        int c = cur % cols;

        int rr = r - 1;
        while (rr <= r + 1) {
            int cc = c - 1;
            while (cc <= c + 1) {
                if (rr >= 0 && rr < rows && cc >= 0 && cc < cols) {
                    acc += matrix[rr * cols + cc];
                }
                cc++;
            }
            rr++;
        }

        cur = next_idx[cur];
        if (cur < 0 || cur >= total) {
            return -2;
        }

        cycle_len++;
        if (cycle_len > total) {
            return -3;
        }
    } while (cur != cycle_start);

    *sum_out = acc;
    return cycle_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int trace_cycle_neighborhood_sum(const int *next_idx, const int *matrix, int rows, int cols, int start_r, int start_c, long long *sum_out)
{
    if (!next_idx || !matrix || !sum_out || rows <= 0 || cols <= 0) {
        return -1;
    }

    long long total_ll = (long long)rows * (long long)cols;
    if (total_ll <= 0 || total_ll > 2147483647LL) {
        return -1;
    }
    int total = (int)total_ll;

    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return -1;
    }

    int tortoise = start_r * cols + start_c;
    int hare = tortoise;
    int steps = 0;

    do {
        int t_next = next_idx[tortoise];
        int h_next1 = next_idx[hare];
        if (t_next < 0 || t_next >= total || h_next1 < 0 || h_next1 >= total) {
            return -2;
        }

        int h_next2 = next_idx[h_next1];
        if (h_next2 < 0 || h_next2 >= total) {
            return -2;
        }

        tortoise = t_next;
        hare = h_next2;
        steps++;

        if (steps > total * 2) {
            return -3;
        }
    } while (tortoise != hare);

    tortoise = start_r * cols + start_c;
    while (tortoise != hare) {
        int t_next = next_idx[tortoise];
        int h_next = next_idx[hare];
        if (t_next < 0 || t_next >= total || h_next < 0 || h_next >= total) {
            return -2;
        }
        tortoise = t_next;
        hare = h_next;
    }

    int cycle_start = tortoise;
    int cur = cycle_start;
    int cycle_len = 0;
    long long acc = 0;

    do {
        int r = cur / cols;
        int c = cur % cols;

        int rr_start = (r > 0) ? (r - 1) : r;
        int rr_end = (r + 1 < rows) ? (r + 1) : r;
        int cc_start = (c > 0) ? (c - 1) : c;
        int cc_end = (c + 1 < cols) ? (c + 1) : c;
        int lane_count = cc_end - cc_start + 1;

        size_t vl = __riscv_vsetvl_e32m1((size_t)lane_count);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

        for (int rr = rr_start; rr <= rr_end; rr++) {
            const int *src = matrix + rr * cols + cc_start;
            vint32m1_t vrow32 = __riscv_vle32_v_i32m1(src, vl);
            vint64m2_t vrow64 = __riscv_vwadd_vx_i64m2(vrow32, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vrow64, vl);
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
        int64_t partial = 0;
        __riscv_vse64_v_i64m1(&partial, vsum, 1);
        acc += (long long)partial;

        cur = next_idx[cur];
        if (cur < 0 || cur >= total) {
            return -2;
        }

        cycle_len++;
        if (cycle_len > total) {
            return -3;
        }
    } while (cur != cycle_start);

    *sum_out = acc;
    return cycle_len;
}
