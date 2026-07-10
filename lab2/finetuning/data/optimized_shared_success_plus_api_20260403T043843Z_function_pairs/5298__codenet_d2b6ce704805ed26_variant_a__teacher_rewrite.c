/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5298
 * Dataset record id: teacher::codenet_d2b6ce704805ed26_variant_a::grounded_direct_v1
 * sample_id: codenet_d2b6ce704805ed26_variant_a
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
long long sieve_like_stride_reduce(const int *data, int n, int stride, int *mask) {
    if (data == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        mask[i] = 1;
    }

    if (n > 0) {
        mask[0] = 0;
    }
    if (n > 1) {
        mask[1] = 0;
    }

    for (int i = 2; i < n; ++i) {
        int x = data[i * stride];
        if (x < 2) {
            mask[i] = 0;
            continue;
        }

        for (int d = 2; d <= x / d; ++d) {
            if (x % d == 0) {
                mask[i] = 0;
                break;
            }
        }

        if (mask[i] && (i % 4 == 3) && ((x & 1) == 0)) {
            mask[i] = 0;
        }
    }

    long long total = 0;
    for (int i = 0; i < n; ++i) {
        int v = data[i * stride];
        if (mask[i]) {
            total += (long long)v;
        } else {
            total -= (long long)(v & 7);
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sieve_like_stride_reduce(const int *data, int n, int stride, int *mask)
{
    if (data == 0 || mask == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(mask + i), ones, vl);
            i += (int)vl;
        }
    }

    if (n > 0) {
        mask[0] = 0;
    }
    if (n > 1) {
        mask[1] = 0;
    }

    for (int i = 2; i < n; ++i) {
        int x = data[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (x < 2) {
            mask[i] = 0;
            continue;
        }

        for (int d = 2; d <= x / d; ++d) {
            if (x % d == 0) {
                mask[i] = 0;
                break;
            }
        }

        if (mask[i] && ((i & 3) == 3) && ((x & 1) == 0)) {
            mask[i] = 0;
        }
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(data + (ptrdiff_t)i * (ptrdiff_t)stride),
                                              byte_stride, vl);
        vint32m1_t vm = __riscv_vle32_v_i32m1((const int32_t *)(mask + i), vl);
        vbool32_t m_true = __riscv_vmsne_vx_i32m1_b32(vm, 0, vl);

        vint32m1_t vlow = __riscv_vand_vx_i32m1(vx, 7, vl);
        vint64m2_t vx64 = __riscv_vsext_vf2_i64m2(vx, vl);
        vint64m2_t vlow64 = __riscv_vsext_vf2_i64m2(vlow, vl);
        vint64m2_t vneg64 = __riscv_vneg_v_i64m2(vlow64, vl);
        vint64m2_t vcontrib = __riscv_vmerge_vvm_i64m2(vneg64, vx64, m_true, vl);

        vsum = __riscv_vadd_vv_i64m2(vsum, vcontrib, vl);
        i += (int)vl;
    }

    vint64m1_t acc0 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vsum, acc0, vlmax);
    long long total = 0;
    __riscv_vse64_v_i64m1((int64_t *)&total, red, 1);
    return total;
}
