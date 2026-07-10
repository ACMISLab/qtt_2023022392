/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0540
 * Dataset record id: teacher::codenet_11b5a48cc920fbbd_variant_a::grounded_direct_v1
 * sample_id: codenet_11b5a48cc920fbbd_variant_a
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
int count_strided_quadruple_windows(const int *arr, int n, int stride, int target, int *prefix_hits) {
    int total = 0;
    int i;

    if (arr == 0 || prefix_hits == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        prefix_hits[i] = 0;
    }

    for (i = 0; i + 3 * stride < n; ++i) {
        int sum = arr[i] + arr[i + stride] + arr[i + 2 * stride] + arr[i + 3 * stride];
        if (sum == target) {
            total += 1;
        }
        prefix_hits[i] = total;
    }

    while (i < n) {
        prefix_hits[i] = total;
        ++i;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_windows(const int *arr, int n, int stride, int target, int *prefix_hits)
{
    int total = 0;

    if (arr == 0 || prefix_hits == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long span = 3LL * (long long)stride;
    int count = 0;
    if (span < (long long)n) {
        count = (int)((long long)n - span);
    }

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t v0 = __riscv_vle32_v_i32m1(arr + i, vl);
        vint32m1_t v1 = __riscv_vle32_v_i32m1(arr + i + stride, vl);
        vint32m1_t v2 = __riscv_vle32_v_i32m1(arr + i + 2 * stride, vl);
        vint32m1_t v3 = __riscv_vle32_v_i32m1(arr + i + 3 * stride, vl);

        vint32m1_t s01 = __riscv_vadd_vv_i32m1(v0, v1, vl);
        vint32m1_t s23 = __riscv_vadd_vv_i32m1(v2, v3, vl);
        vint32m1_t vsum = __riscv_vadd_vv_i32m1(s01, s23, vl);

        vbool32_t mhit = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
        size_t matches = __riscv_vcpop_m_b32(mhit, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t hits = __riscv_vmerge_vxm_i32m1(vzero, 1, mhit, vl);

        vint32m1_t scan = hits;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, scan, off, vl);
            scan = __riscv_vadd_vv_i32m1(scan, shifted, vl);
        }

        vint32m1_t vpref = __riscv_vadd_vx_i32m1(scan, total, vl);
        __riscv_vse32_v_i32m1(prefix_hits + i, vpref, vl);
        total += (int)matches;

        i += (int)vl;
    }

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vtot = __riscv_vmv_v_x_i32m1(total, vl);
        __riscv_vse32_v_i32m1(prefix_hits + i, vtot, vl);
        i += (int)vl;
    }

    return total;
}
