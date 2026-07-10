/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6782
 * Dataset record id: teacher::codenet_49c14cd666a5d653_variant_a::grounded_direct_v1
 * sample_id: codenet_49c14cd666a5d653_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long balance_strided_signal(int *arr, int n, int stride, int max_gap, int max_rounds)
{
    if (arr == 0 || n <= 0 || stride <= 0 || max_gap < 0 || max_rounds <= 0) {
        return 0;
    }

    int round = 0;
    int changed = 1;

    while (changed && round < max_rounds) {
        changed = 0;

        int i = 0;
        while (i + stride < n) {
            int diff = arr[i + stride] - arr[i];
            if (diff > max_gap) {
                int delta = (diff - max_gap + 1) / 2;
                arr[i] += delta;
                arr[i + stride] -= delta;
                changed = 1;
            } else if (diff < -max_gap) {
                int delta = ((-diff) - max_gap + 1) / 2;
                arr[i] -= delta;
                arr[i + stride] += delta;
                changed = 1;
            }

            if (arr[i] < 0 && arr[i + stride] > 0) {
                int transfer = (-arr[i]) / 4;
                if (transfer > arr[i + stride]) {
                    transfer = arr[i + stride];
                }
                if (transfer > 0) {
                    arr[i] += transfer;
                    arr[i + stride] -= transfer;
                    changed = 1;
                }
            }

            i += stride;
        }

        int j = n - 1;
        while (j - stride >= 0) {
            int diff = arr[j] - arr[j - stride];
            if (diff > max_gap) {
                int delta = (diff - max_gap + 1) / 2;
                arr[j] -= delta;
                arr[j - stride] += delta;
                changed = 1;
            } else if (diff < -max_gap) {
                int delta = ((-diff) - max_gap + 1) / 2;
                arr[j] += delta;
                arr[j - stride] -= delta;
                changed = 1;
            }
            j -= stride;
        }

        round++;
    }

    long long score = 0;
    int k = 0;
    while (k < n) {
        int v = arr[k];
        if (v < 0) {
            v = -v;
        }
        if ((k % (stride + 1)) == 0) {
            score += (long long)v * 2;
        } else {
            score += (long long)v;
        }
        k++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long balance_strided_signal(int *arr, int n, int stride, int max_gap, int max_rounds)
{
    if (arr == 0 || n <= 0 || stride <= 0 || max_gap < 0 || max_rounds <= 0) {
        return 0;
    }

    int round = 0;
    int changed = 1;

    while (changed && round < max_rounds) {
        changed = 0;

        int i = 0;
        while (i + stride < n) {
            int diff = arr[i + stride] - arr[i];
            if (diff > max_gap) {
                int delta = (diff - max_gap + 1) / 2;
                arr[i] += delta;
                arr[i + stride] -= delta;
                changed = 1;
            } else if (diff < -max_gap) {
                int delta = ((-diff) - max_gap + 1) / 2;
                arr[i] -= delta;
                arr[i + stride] += delta;
                changed = 1;
            }

            if (arr[i] < 0 && arr[i + stride] > 0) {
                int transfer = (-arr[i]) / 4;
                if (transfer > arr[i + stride]) {
                    transfer = arr[i + stride];
                }
                if (transfer > 0) {
                    arr[i] += transfer;
                    arr[i + stride] -= transfer;
                    changed = 1;
                }
            }

            i += stride;
        }

        int j = n - 1;
        while (j - stride >= 0) {
            int diff = arr[j] - arr[j - stride];
            if (diff > max_gap) {
                int delta = (diff - max_gap + 1) / 2;
                arr[j] -= delta;
                arr[j - stride] += delta;
                changed = 1;
            } else if (diff < -max_gap) {
                int delta = ((-diff) - max_gap + 1) / 2;
                arr[j] += delta;
                arr[j - stride] -= delta;
                changed = 1;
            }
            j -= stride;
        }

        round++;
    }

    long long score = 0;
    {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int k = 0; k < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - k));
            vint32m1_t vx = __riscv_vle32_v_i32m1(arr + k, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
            vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vx, 0, vl);
            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, vneg, mneg, vl);
            vint64m2_t vw = __riscv_vwadd_vx_i64m2(vabs, 0, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vw, vl);
            k += (int)vl;
        }

        int step = stride + 1;
        if (step > 0) {
            int count = (n - 1) / step + 1;
            size_t vlmax2 = __riscv_vsetvl_e32m1((size_t)count);
            vint64m2_t vacc2 = __riscv_vmv_v_x_i64m2(0, vlmax2);
            ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);

            for (int p = 0; p < count;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - p));
                vint32m1_t vx = __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)p * (ptrdiff_t)step, byte_stride, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vx, 0, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vx, vneg, mneg, vl);
                vint64m2_t vw = __riscv_vwadd_vx_i64m2(vabs, 0, vl);
                vacc2 = __riscv_vadd_vv_i64m2(vacc2, vw, vl);
                p += (int)vl;
            }

            vint64m1_t z2 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t red2 = __riscv_vredsum_vs_i64m2_i64m1(vacc2, z2, vlmax2);
            long extra;
            __riscv_vse64_v_i64m1(&extra, red2, 1);
            score += (long long)extra;
        }

        vint64m1_t z = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, z, vlmax);
        long base;
        __riscv_vse64_v_i64m1(&base, red, 1);
        score += (long long)base;
    }

    return score;
}
