/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4517
 * Dataset record id: teacher::codenet_aea0b0b9113cfb34_variant_a::grounded_direct_v1
 * sample_id: codenet_aea0b0b9113cfb34_variant_a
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
int summarize_k_pick_windows(const int *x, int logical_len, int stride, int pick_k,
                             int min_sum, int max_sum, int *bins, int bin_count) {
    int i;
    if (!x || !bins || logical_len <= 0 || stride <= 0 || pick_k <= 0 || bin_count <= 0) {
        return 0;
    }

    for (i = 0; i < bin_count; ++i) {
        bins[i] = 0;
    }

    if (pick_k > logical_len || pick_k > 20 || max_sum < min_sum) {
        return 0;
    }

    {
        int idx_stack[20];
        int next_stack[21];
        int sum_stack[21];
        int depth = 0;
        int accepted = 0;
        int span = max_sum - min_sum + 1;

        next_stack[0] = 0;
        sum_stack[0] = 0;

        while (depth >= 0) {
            if (depth == pick_k) {
                int s = sum_stack[depth];
                if (s >= min_sum && s <= max_sum) {
                    int rel = s - min_sum;
                    int bin = (rel * bin_count) / span;
                    if (bin >= bin_count) {
                        bin = bin_count - 1;
                    }
                    if ((s & 1) == 0) {
                        bins[bin] += 2;
                    } else {
                        bins[bin] += 1;
                    }
                    accepted += 1;
                }
                depth -= 1;
                continue;
            }

            {
                int remain = pick_k - depth;
                int max_i = logical_len - remain;
                int i_next = next_stack[depth];

                if (i_next > max_i) {
                    depth -= 1;
                    continue;
                }

                next_stack[depth] = i_next + 1;
                idx_stack[depth] = i_next;
                sum_stack[depth + 1] = sum_stack[depth] + x[i_next * stride];

                depth += 1;
                if (depth <= pick_k) {
                    next_stack[depth] = idx_stack[depth - 1] + 1;
                }
            }
        }

        return accepted;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int summarize_k_pick_windows(const int *x, int logical_len, int stride, int pick_k, int min_sum, int max_sum, int *bins, int bin_count)
{
    int i;
    if (!x || !bins || logical_len <= 0 || stride <= 0 || pick_k <= 0 || bin_count <= 0) {
        return 0;
    }

    {
        int remaining = bin_count;
        int *p = bins;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)p, vz, vl);
            p += vl;
            remaining -= (int)vl;
        }
    }

    if (pick_k > logical_len || pick_k > 20 || max_sum < min_sum) {
        return 0;
    }

    {
        int idx_stack[20];
        int next_stack[21];
        int sum_stack[21];
        int depth = 0;
        int accepted = 0;
        int span = max_sum - min_sum + 1;

        next_stack[0] = 0;
        sum_stack[0] = 0;

        while (depth >= 0) {
            if (depth == pick_k) {
                int s = sum_stack[depth];
                if (s >= min_sum && s <= max_sum) {
                    int rel = s - min_sum;
                    int bin = (rel * bin_count) / span;
                    if (bin >= bin_count) {
                        bin = bin_count - 1;
                    }
                    if ((s & 1) == 0) {
                        bins[bin] += 2;
                    } else {
                        bins[bin] += 1;
                    }
                    accepted += 1;
                }
                depth -= 1;
                continue;
            }

            {
                int remain = pick_k - depth;
                int max_i = logical_len - remain;
                int i_next = next_stack[depth];

                if (i_next > max_i) {
                    depth -= 1;
                    continue;
                }

                if (depth == pick_k - 1) {
                    int base_sum = sum_stack[depth];
                    while (i_next <= max_i) {
                        int s = base_sum + x[i_next * stride];
                        if (s >= min_sum && s <= max_sum) {
                            int rel = s - min_sum;
                            int bin = (rel * bin_count) / span;
                            if (bin >= bin_count) {
                                bin = bin_count - 1;
                            }
                            if ((s & 1) == 0) {
                                bins[bin] += 2;
                            } else {
                                bins[bin] += 1;
                            }
                            accepted += 1;
                        }
                        i_next++;
                    }

                    next_stack[depth] = max_i + 1;
                    continue;
                }

                next_stack[depth] = i_next + 1;
                idx_stack[depth] = i_next;
                sum_stack[depth + 1] = sum_stack[depth] + x[i_next * stride];

                depth += 1;
                if (depth <= pick_k) {
                    next_stack[depth] = idx_stack[depth - 1] + 1;
                }
            }
        }

        return accepted;
    }
}
