/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7042
 * Dataset record id: teacher::codenet_b7dcc817787dc471_variant_a::grounded_direct_v1
 * sample_id: codenet_b7dcc817787dc471_variant_a
 * split: val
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
int find_best_monotone_stride_split(const int *a, int n, int window, int stride, int *best_score)
{
    if (a == 0 || best_score == 0 || n <= 0 || window <= 0 || stride <= 0) {
        return 0;
    }

    if (window > 64) {
        window = 64;
    }

    int found = 0;
    int best = 0;

    for (int start = 0; start + (window - 1) * stride < n; ++start) {
        int left[64];
        int right[64];
        int ln = 0;
        int rn = 0;
        int left_sum = 0;
        int right_sum = 0;
        unsigned int selector = (unsigned int)(start + 1);

        for (int t = 0; t < window; ++t) {
            int v = a[start + t * stride];
            if (selector & 1u) {
                left[ln++] = v;
                left_sum += v;
            } else {
                right[rn++] = v;
                right_sum += v;
            }
            selector = (selector >> 1) ^ (unsigned int)(v & 3);
            if (selector == 0u) {
                selector = (unsigned int)(t + 1);
            }
        }

        int ok = 1;
        for (int i = 1; i < ln; ++i) {
            if (left[i - 1] > left[i]) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            for (int i = 1; i < rn; ++i) {
                if (right[i - 1] > right[i]) {
                    ok = 0;
                    break;
                }
            }
        }

        if (ok) {
            int score = left_sum - right_sum;
            if (!found || score > best) {
                best = score;
                found = 1;
            }
        }
    }

    if (found) {
        *best_score = best;
    }
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_best_monotone_stride_split(const int *a, int n, int window, int stride, int *best_score)
{
    if (a == 0 || best_score == 0 || n <= 0 || window <= 0 || stride <= 0) {
        return 0;
    }

    if (window > 64) {
        window = 64;
    }

    int found = 0;
    int best = 0;

    for (int start = 0; start + (window - 1) * stride < n; ++start) {
        int left[64];
        int right[64];
        int ln = 0;
        int rn = 0;
        unsigned int selector = (unsigned int)(start + 1);

        for (int t = 0; t < window; ++t) {
            int v = a[start + t * stride];
            if (selector & 1u) {
                left[ln++] = v;
            } else {
                right[rn++] = v;
            }
            selector = (selector >> 1) ^ (unsigned int)(v & 3);
            if (selector == 0u) {
                selector = (unsigned int)(t + 1);
            }
        }

        int left_sum = 0;
        if (ln) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)ln);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            const int *p = left;
            size_t rem = (size_t)ln;
            while (rem) {
                size_t vl = __riscv_vsetvl_e32m1(rem);
                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                p += vl;
                rem -= vl;
            }
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
            left_sum = __riscv_vmv_x_s_i32m1_i32(red);
        }

        int right_sum = 0;
        if (rn) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)rn);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            const int *p = right;
            size_t rem = (size_t)rn;
            while (rem) {
                size_t vl = __riscv_vsetvl_e32m1(rem);
                vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                p += vl;
                rem -= vl;
            }
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, v0, vlmax);
            right_sum = __riscv_vmv_x_s_i32m1_i32(red);
        }

        int ok = 1;
        for (int i = 1; i < ln; ++i) {
            if (left[i - 1] > left[i]) {
                ok = 0;
                break;
            }
        }
        if (ok) {
            for (int i = 1; i < rn; ++i) {
                if (right[i - 1] > right[i]) {
                    ok = 0;
                    break;
                }
            }
        }

        if (ok) {
            int score = left_sum - right_sum;
            if (!found || score > best) {
                best = score;
                found = 1;
            }
        }
    }

    if (found) {
        *best_score = best;
    }
    return found;
}
