/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2701
 * Dataset record id: teacher::codenet_63c6b807073985da_variant_a::grounded_direct_v1
 * sample_id: codenet_63c6b807073985da_variant_a
 * split: train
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
long long heap_capped_strided_reduce(int *a, int n, int stride, int cap)
{
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int m = (n - 1) / stride + 1;
    if (m <= 0) {
        return 0;
    }

    for (int i = m / 2 - 1; i >= 0; --i) {
        int root = i;
        while (1) {
            int left = root * 2 + 1;
            if (left >= m) {
                break;
            }

            int right = left + 1;
            int best = root;

            if (a[left * stride] > a[best * stride]) {
                best = left;
            }
            if (right < m && a[right * stride] > a[best * stride]) {
                best = right;
            }
            if (best == root) {
                break;
            }

            int tmp = a[root * stride];
            a[root * stride] = a[best * stride];
            a[best * stride] = tmp;
            root = best;
        }
    }

    long long acc = 0;
    for (int end = m - 1; end >= 0; --end) {
        int maxv = a[0];
        a[0] = a[end * stride];

        if (maxv > cap) {
            a[end * stride] = cap;
            acc += (long long)cap;
        } else {
            a[end * stride] = maxv;
            acc += (long long)maxv;
        }

        int heap_size = end;
        int root = 0;
        while (1) {
            int left = root * 2 + 1;
            if (left >= heap_size) {
                break;
            }

            int right = left + 1;
            int best = root;

            if (a[left * stride] > a[best * stride]) {
                best = left;
            }
            if (right < heap_size && a[right * stride] > a[best * stride]) {
                best = right;
            }
            if (best == root) {
                break;
            }

            int tmp = a[root * stride];
            a[root * stride] = a[best * stride];
            a[best * stride] = tmp;
            root = best;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long heap_capped_strided_reduce(int *a, int n, int stride, int cap)
{
    if (a == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int m = (n - 1) / stride + 1;
    if (m <= 0) {
        return 0;
    }

    for (int i = m / 2 - 1; i >= 0; --i) {
        int root = i;
        while (1) {
            int left = root * 2 + 1;
            if (left >= m) {
                break;
            }

            int right = left + 1;
            int best = root;

            if (a[left * stride] > a[best * stride]) {
                best = left;
            }
            if (right < m && a[right * stride] > a[best * stride]) {
                best = right;
            }
            if (best == root) {
                break;
            }

            int tmp = a[root * stride];
            a[root * stride] = a[best * stride];
            a[best * stride] = tmp;
            root = best;
        }
    }

    for (int end = m - 1; end >= 0; --end) {
        int maxv = a[0];
        a[0] = a[end * stride];
        a[end * stride] = maxv;

        int heap_size = end;
        int root = 0;
        while (1) {
            int left = root * 2 + 1;
            if (left >= heap_size) {
                break;
            }

            int right = left + 1;
            int best = root;

            if (a[left * stride] > a[best * stride]) {
                best = left;
            }
            if (right < heap_size && a[right * stride] > a[best * stride]) {
                best = right;
            }
            if (best == root) {
                break;
            }

            int tmp = a[root * stride];
            a[root * stride] = a[best * stride];
            a[best * stride] = tmp;
            root = best;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t msz = (size_t)m;
    size_t vlmax = __riscv_vsetvl_e64m2(msz);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (size_t idx = 0; idx < msz;) {
        size_t vl = __riscv_vsetvl_e32m1(msz - idx);
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)(a + (ptrdiff_t)idx * stride), byte_stride, vl);
        vbool32_t mcap = __riscv_vmsgt_vx_i32m1_b32(v, cap, vl);
        v = __riscv_vmerge_vxm_i32m1(v, cap, mcap, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(a + (ptrdiff_t)idx * stride), byte_stride, v, vl);

        vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
        idx += vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
}
