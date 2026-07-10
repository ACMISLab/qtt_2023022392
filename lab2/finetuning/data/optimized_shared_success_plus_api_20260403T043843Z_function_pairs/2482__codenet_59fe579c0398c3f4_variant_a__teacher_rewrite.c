/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2482
 * Dataset record id: teacher::codenet_59fe579c0398c3f4_variant_a::grounded_direct_v1
 * sample_id: codenet_59fe579c0398c3f4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long partition_stride_reduce(int *b, int n, int mid, int stride) {
    if (b == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int lp = 0;
    int rp = n - 1;
    long long left_sum = 0;
    long long right_sum = 0;

    while (lp <= rp) {
        while (lp <= rp && b[lp] <= mid) {
            if ((lp % stride) == 0) {
                left_sum += b[lp];
            }
            if (b[lp] < 0) {
                b[lp] = 0;
            }
            lp++;
        }

        while (lp <= rp && b[rp] > mid) {
            if (((n - 1 - rp) % stride) == 0) {
                right_sum += b[rp];
            }
            if ((rp & 1) == 0 && b[rp] > mid + 1) {
                b[rp] -= 1;
            }
            rp--;
        }

        if (lp < rp) {
            int t = b[lp];
            b[lp] = b[rp];
            b[rp] = t;
            lp++;
            rp--;
        }
    }

    int idx = 0;
    long long stride_sum = 0;
    while (idx < n) {
        int *p = b + idx;
        if (*p > mid) {
            stride_sum += (long long)(*p - mid);
        } else {
            stride_sum -= (long long)(mid - *p);
        }
        idx += stride;
    }

    return left_sum - right_sum + stride_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long partition_stride_reduce(int *b, int n, int mid, int stride)
{
    if (b == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int lp = 0;
    int rp = n - 1;
    long long left_sum = 0;
    long long right_sum = 0;

    while (lp <= rp) {
        while (lp <= rp && b[lp] <= mid) {
            if ((lp % stride) == 0) {
                left_sum += b[lp];
            }
            if (b[lp] < 0) {
                b[lp] = 0;
            }
            lp++;
        }

        while (lp <= rp && b[rp] > mid) {
            if (((n - 1 - rp) % stride) == 0) {
                right_sum += b[rp];
            }
            if ((rp & 1) == 0 && b[rp] > mid + 1) {
                b[rp] -= 1;
            }
            rp--;
        }

        if (lp < rp) {
            int t = b[lp];
            b[lp] = b[rp];
            b[rp] = t;
            lp++;
            rp--;
        }
    }

    long long count = ((long long)n + (long long)stride - 1) / (long long)stride;
    size_t vl = __riscv_vsetvl_e32m1((size_t)count);

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    vint32m1_t z32 = __riscv_vmv_v_x_i32m1(0, vl);
    vint64m2_t vacc = __riscv_vwadd_vv_i64m2(z32, z32, vl);

    size_t idx = 0;
    size_t remaining = (size_t)count;
    while (remaining >= vl) {
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(b + idx), byte_stride, vl);
        vacc = __riscv_vwadd_wv_i64m2(vacc, v, vl);
        idx += vl * (size_t)stride;
        remaining -= vl;
    }
    if (remaining) {
        size_t vlt = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(b + idx), byte_stride, vlt);
        vacc = __riscv_vwadd_wv_i64m2(vacc, v, vlt);
    }

    size_t vl64 = __riscv_vsetvl_e64m1(vl);
    vint64m1_t z64 = __riscv_vmv_v_x_i64m1(0, vl64);
    vl64 = __riscv_vsetvl_e64m2(vl);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, z64, vl64);

    size_t one = __riscv_vsetvl_e64m1(1);
    int64_t sum_buf[1];
    __riscv_vse64_v_i64m1(sum_buf, vred, one);

    long long stride_sum = (long long)sum_buf[0] - (long long)mid * count;

    return left_sum - right_sum + stride_sum;
}
