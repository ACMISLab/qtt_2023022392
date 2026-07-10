/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3931
 * Dataset record id: teacher::codenet_9646b5b8ff8b72e8_variant_a::grounded_direct_v1
 * sample_id: codenet_9646b5b8ff8b72e8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int build_increasing_sum_histogram(const int *caps, int n, int max_sum, int *sum_hist) {
    if (caps == 0 || sum_hist == 0 || n <= 0 || max_sum < 0) {
        return 0;
    }

    int width = max_sum + 1;
    int state_size = 11 * width;
    int dp_prev[state_size];
    int dp_next[state_size];

    for (int i = 0; i < state_size; ++i) {
        dp_prev[i] = 0;
        dp_next[i] = 0;
    }

    dp_prev[0] = 1;  /* prev_digit = -1, sum = 0 */

    for (int pos = 0; pos < n; ++pos) {
        for (int i = 0; i < state_size; ++i) {
            dp_next[i] = 0;
        }

        int cap = caps[pos];
        if (cap < 0) cap = 0;
        if (cap > 9) cap = 9;

        for (int prev_plus = 0; prev_plus <= 10; ++prev_plus) {
            int prev_digit = prev_plus - 1;
            int start_digit = prev_digit + 1;
            if (start_digit < 0) start_digit = 0;

            int *src_row = dp_prev + prev_plus * width;

            for (int s = 0; s <= max_sum; ++s) {
                int ways = src_row[s];
                if (ways == 0) continue;

                for (int d = start_digit; d <= cap; ++d) {
                    int ns = s + d;
                    if (ns > max_sum) break;
                    int *dst_row = dp_next + (d + 1) * width;
                    dst_row[ns] += ways;
                }
            }
        }

        for (int i = 0; i < state_size; ++i) {
            dp_prev[i] = dp_next[i];
        }
    }

    int total = 0;
    for (int s = 0; s <= max_sum; ++s) {
        int count = 0;
        for (int prev_plus = 1; prev_plus <= 10; ++prev_plus) {
            count += dp_prev[prev_plus * width + s];
        }
        sum_hist[s] = count;
        total += count;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_increasing_sum_histogram(const int *caps, int n, int max_sum, int *sum_hist)
{
    if (caps == 0 || sum_hist == 0 || n <= 0 || max_sum < 0) {
        return 0;
    }

    const int width = max_sum + 1;
    const int state_size = 11 * width;
    int dp_a[state_size];
    int dp_b[state_size];
    int *prev = dp_a;
    int *next = dp_b;

    for (int i = 0; i < state_size; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(state_size - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prev + i, vz, vl);
        __riscv_vse32_v_i32m1(next + i, vz, vl);
        i += (int)vl;
    }

    prev[0] = 1;

    for (int pos = 0; pos < n; ++pos) {
        for (int i = 0; i < state_size; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(state_size - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(next + i, vz, vl);
            i += (int)vl;
        }

        int cap = caps[pos];
        if (cap < 0) cap = 0;
        if (cap > 9) cap = 9;

        int max_d = cap;
        if (max_d > max_sum) max_d = max_sum;

        const int main_width = width - max_d;
        int s = 0;
        while (s < main_width) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(main_width - s));

            vint32m1_t vcum = __riscv_vle32_v_i32m1(prev + s, vl);
            __riscv_vse32_v_i32m1(next + width + s, vcum, vl);

            for (int d = 1; d <= max_d; ++d) {
                vint32m1_t vrow = __riscv_vle32_v_i32m1(prev + d * width + s, vl);
                vcum = __riscv_vadd_vv_i32m1(vcum, vrow, vl);
                __riscv_vse32_v_i32m1(next + (d + 1) * width + s + d, vcum, vl);
            }

            s += (int)vl;
        }

        for (int s2 = main_width; s2 < width; ++s2) {
            int cum = prev[s2];
            next[width + s2] = cum;

            for (int d = 1; d <= max_d; ++d) {
                cum += prev[d * width + s2];
                int ns = s2 + d;
                if (ns >= width) break;
                next[(d + 1) * width + ns] = cum;
            }
        }

        int *tmp = prev;
        prev = next;
        next = tmp;
    }

    size_t w = (size_t)width;
    size_t vlmax = __riscv_vsetvl_e32m1(w);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (size_t s = 0; s < w; s += vlmax) {
        size_t rem = w - s;
        if (rem >= vlmax) {
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int prev_plus = 1; prev_plus <= 10; ++prev_plus) {
                const int *row = prev + prev_plus * width + (int)s;
                vint32m1_t vrow = __riscv_vle32_v_i32m1(row, vlmax);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vlmax);
            }
            __riscv_vse32_v_i32m1(sum_hist + (int)s, vsum, vlmax);
            vtotal = __riscv_vadd_vv_i32m1(vtotal, vsum, vlmax);
        } else {
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);
            for (int prev_plus = 1; prev_plus <= 10; ++prev_plus) {
                const int *row = prev + prev_plus * width + (int)s;
                vint32m1_t vrow = __riscv_vle32_v_i32m1_m(m, row, vlmax);
                vsum = __riscv_vadd_vv_i32m1_m(m, vsum, vrow, vlmax);
            }
            __riscv_vse32_v_i32m1_m(m, sum_hist + (int)s, vsum, vlmax);
            vtotal = __riscv_vadd_vv_i32m1_m(m, vtotal, vsum, vlmax);
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vinit, vlmax);
    int total_buf[1];
    __riscv_vse32_v_i32m1(total_buf, vred, 1);
    return total_buf[0];
}
