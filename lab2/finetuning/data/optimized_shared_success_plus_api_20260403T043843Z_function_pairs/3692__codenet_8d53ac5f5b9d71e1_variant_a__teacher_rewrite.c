/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3692
 * Dataset record id: teacher::codenet_8d53ac5f5b9d71e1_variant_a::grounded_direct_v1
 * sample_id: codenet_8d53ac5f5b9d71e1_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
size_t locate_threshold_and_score(const int *arr, size_t n, int key, size_t stride, long long *score_out) {
    long long score = 0;

    if (stride == 0) {
        stride = 1;
    }
    if (arr == (const int *)0 || n == 0) {
        if (score_out != (long long *)0) {
            *score_out = 0;
        }
        return n;
    }

    size_t left = 0;
    size_t right = 1;
    while (right < n && *(arr + right - 1) < key) {
        left = right;
        if (right > n / 2) {
            right = n;
        } else {
            right <<= 1;
        }
    }
    if (right > n) {
        right = n;
    }

    size_t lo = left;
    size_t hi = right;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (*(arr + mid) < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    const int *p = arr + lo;
    const int *end = arr + n;
    while (p < end) {
        int v = *p;
        if (v >= key) {
            score += (long long)(v - key);
        } else {
            score -= (long long)(key - v);
        }

        const int *next = p + stride;
        if (next < end && *next < v) {
            score += (long long)(v - *next) / 2;
        }
        p = next;
    }

    if (score_out != (long long *)0) {
        *score_out = score;
    }
    return lo;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
size_t locate_threshold_and_score(const int *arr, size_t n, int key, size_t stride, long long *score_out)
{
    long long score = 0;

    if (stride == 0) {
        stride = 1;
    }
    if (arr == (const int *)0 || n == 0) {
        if (score_out != (long long *)0) {
            *score_out = 0;
        }
        return n;
    }

    size_t left = 0;
    size_t right = 1;
    while (right < n && *(arr + right - 1) < key) {
        left = right;
        if (right > n / 2) {
            right = n;
        } else {
            right <<= 1;
        }
    }
    if (right > n) {
        right = n;
    }

    size_t lo = left;
    size_t hi = right;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (*(arr + mid) < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    if (lo < n && stride <= (size_t)(PTRDIFF_MAX / (ptrdiff_t)sizeof(int))) {
        ptrdiff_t byte_stride = (ptrdiff_t)(stride * sizeof(int));
        size_t rem = n - lo;
        size_t count_vis = 1 + (rem - 1) / stride;

        size_t vlmax = __riscv_vsetvl_e64m2(count_vis);
        vint64m2_t base_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

        size_t done = 0;
        while (done < count_vis) {
            size_t vl = __riscv_vsetvl_e32m1(count_vis - done);
            const int *p = arr + lo + done * stride;
            vint32m1_t v32 = __riscv_vlse32_v_i32m1((const int32_t *)p, byte_stride, vl);
            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v32, vl);
            vint64m2_t diff = __riscv_vsub_vx_i64m2(v64, (long long)key, vl);
            base_acc = __riscv_vadd_vv_i64m2(base_acc, diff, vl);
            done += vl;
        }

        vint64m1_t base0 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t base_red = __riscv_vredsum_vs_i64m2_i64m1(base_acc, base0, vlmax);
        long long base_sum = __riscv_vmv_x_s_i64m1_i64(base_red);

        long long bonus_sum = 0;
        if (count_vis > 1) {
            size_t count_pairs = count_vis - 1;
            size_t vlmax2 = __riscv_vsetvl_e64m2(count_pairs);
            vint64m2_t bonus_acc = __riscv_vmv_v_x_i64m2(0, vlmax2);

            size_t pdone = 0;
            while (pdone < count_pairs) {
                size_t vl = __riscv_vsetvl_e32m1(count_pairs - pdone);
                const int *pc = arr + lo + pdone * stride;
                const int *pn = pc + stride;

                vint32m1_t cur32 = __riscv_vlse32_v_i32m1((const int32_t *)pc, byte_stride, vl);
                vint32m1_t nxt32 = __riscv_vlse32_v_i32m1((const int32_t *)pn, byte_stride, vl);
                vbool32_t m = __riscv_vmslt_vv_i32m1_b32(nxt32, cur32, vl);

                vint64m2_t cur64 = __riscv_vsext_vf2_i64m2(cur32, vl);
                vint64m2_t nxt64 = __riscv_vsext_vf2_i64m2(nxt32, vl);
                vint64m2_t d64 = __riscv_vsub_vv_i64m2(cur64, nxt64, vl);
                vint64m2_t half64 = __riscv_vsra_vx_i64m2(d64, 1, vl);
                bonus_acc = __riscv_vadd_vv_i64m2_m(m, bonus_acc, half64, vl);
                pdone += vl;
            }

            vint64m1_t bonus0 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t bonus_red = __riscv_vredsum_vs_i64m2_i64m1(bonus_acc, bonus0, vlmax2);
            bonus_sum = __riscv_vmv_x_s_i64m1_i64(bonus_red);
        }

        score = base_sum + bonus_sum;
    } else {
        const int *p = arr + lo;
        const int *end = arr + n;
        while (p < end) {
            int v = *p;
            score += (long long)(v - key);

            const int *next = p + stride;
            if (next < end && *next < v) {
                score += (long long)(v - *next) / 2;
            }
            p = next;
        }
    }

    if (score_out != (long long *)0) {
        *score_out = score;
    }
    return lo;
}
