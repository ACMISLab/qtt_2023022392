/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1772
 * Dataset record id: teacher::codenet_3f532bf5dd104e33_variant_a::grounded_direct_v1
 * sample_id: codenet_3f532bf5dd104e33_variant_a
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
long long reduce_strided_linked_cycle(const int *next_idx, const int *arr, int n, int start, int stride) {
    if (!next_idx || !arr || n <= 0) return 0;

    start %= n;
    if (start < 0) start += n;

    if (stride < 0) stride = -stride;
    if (stride == 0) stride = 1;

    long long fallback = 0;
    int i = 0;
    while (i < n) {
        int pos = (int)(((long long)start + (long long)i * stride) % n);
        int v = arr[pos];
        if (v >= 0) fallback += v;
        else fallback -= (long long)(-v) / 2;
        i++;
    }

    int tortoise = start;
    int hare = next_idx[start];
    if (hare < 0 || hare >= n) return fallback;

    int power = 1;
    int lam = 1;
    while (tortoise != hare) {
        if (power == lam) {
            tortoise = hare;
            power <<= 1;
            lam = 0;
        }

        hare = next_idx[hare];
        if (hare < 0 || hare >= n) return fallback;
        lam++;
        if ((long long)lam > (long long)n * 2LL) return fallback;
    }

    int mu = 0;
    tortoise = start;
    hare = start;
    i = 0;
    while (i < lam) {
        hare = next_idx[hare];
        if (hare < 0 || hare >= n) return fallback;
        i++;
    }

    while (tortoise != hare) {
        tortoise = next_idx[tortoise];
        hare = next_idx[hare];
        if (tortoise < 0 || tortoise >= n || hare < 0 || hare >= n) return fallback;
        mu++;
        if (mu > n) return fallback;
    }

    long long acc = 0;
    int total = mu + lam;
    int step = 0;
    int idx = start;
    while (step < total) {
        int pos = (int)(((long long)idx + (long long)step * stride) % n);
        int v = arr[pos];

        if (step < mu) {
            if ((v & 1) == 0) acc += v;
            else acc -= v;
        } else {
            if (v > 0) acc += (long long)v * 2;
            else acc += v;
        }

        idx = next_idx[idx];
        if (idx < 0 || idx >= n) break;
        step++;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_strided_linked_cycle(const int *next_idx, const int *arr, int n, int start, int stride)
{
    if (!next_idx || !arr || n <= 0) return 0;

    start %= n;
    if (start < 0) start += n;

    if (stride < 0) stride = -stride;
    if (stride == 0) stride = 1;

    long long fallback = 0;
    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
        if (vlmax == 0) vlmax = 1;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        int done = 0;
        int pos = start;
        while (done < n) {
            int run = 1 + (n - 1 - pos) / stride;
            int remaining = n - done;
            if (run > remaining) run = remaining;

            int seg = 0;
            while (seg < run) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run - seg));
                const int *base = arr + pos + seg * stride;
                vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vl);
                vneg = __riscv_vsra_vx_i32m1(vneg, 1, vl);
                vneg = __riscv_vneg_v_i32m1(vneg, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vv, vneg, mneg, vl);

                vint64m2_t v64 = __riscv_vwcvt_x_x_v_i64m2(vcontrib, vl);
                vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, v64, vl);
                seg += (int)vl;
            }

            done += run;
            pos = (int)(((long long)pos + (long long)run * (long long)stride) % n);
        }

        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, 1), vlmax);
        long fb = 0;
        __riscv_vse64_v_i64m1(&fb, vsum, 1);
        fallback = (long long)fb;
    }

    int tortoise = start;
    int hare = next_idx[start];
    if (hare < 0 || hare >= n) return fallback;

    int power = 1;
    int lam = 1;
    while (tortoise != hare) {
        if (power == lam) {
            tortoise = hare;
            power <<= 1;
            lam = 0;
        }

        hare = next_idx[hare];
        if (hare < 0 || hare >= n) return fallback;
        lam++;
        if ((long long)lam > (long long)n * 2LL) return fallback;
    }

    int mu = 0;
    tortoise = start;
    hare = start;
    int i = 0;
    while (i < lam) {
        hare = next_idx[hare];
        if (hare < 0 || hare >= n) return fallback;
        i++;
    }

    while (tortoise != hare) {
        tortoise = next_idx[tortoise];
        hare = next_idx[hare];
        if (tortoise < 0 || tortoise >= n || hare < 0 || hare >= n) return fallback;
        mu++;
        if (mu > n) return fallback;
    }

    long long acc = 0;
    int total = mu + lam;
    int step = 0;
    int idx = start;
    while (step < total) {
        int pos2 = (int)(((long long)idx + (long long)step * stride) % n);
        int v = arr[pos2];

        if (step < mu) {
            if ((v & 1) == 0) acc += v;
            else acc -= v;
        } else {
            if (v > 0) acc += (long long)v * 2;
            else acc += v;
        }

        idx = next_idx[idx];
        if (idx < 0 || idx >= n) break;
        step++;
    }

    return acc;
}
