/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4473
 * Dataset record id: teacher::codenet_ac8782f298b7aeb9_variant_a::grounded_direct_v1
 * sample_id: codenet_ac8782f298b7aeb9_variant_a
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
int scalar_window_penalty(const int *arr, int n, int start, int step, int target) {
    int ans = 0;
    if (arr == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    for (int i = 0; i < 10; ++i) {
        int idx = start + i * step;
        if (idx < 0 || idx >= n) {
            continue;
        }

        int v = *(arr + idx);
        if (v >= target) {
            ans += v - target;
        } else {
            ans += target - v;
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scalar_window_penalty(const int *arr, int n, int start, int step, int target) {
    if (arr == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    int lo = 0;
    if (start < 0) {
        long long need = ((-(long long)start) + (long long)step - 1LL) / (long long)step;
        if (need > 10LL) {
            return 0;
        }
        lo = (int)need;
    }

    if (start > n - 1) {
        return 0;
    }

    int hi = ((n - 1) - start) / step + 1;
    if (hi > 10) {
        hi = 10;
    }
    if (lo >= hi) {
        return 0;
    }

    int count = hi - lo;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    const int *base = arr + (start + lo * step);

    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
    vint32m1_t diff = __riscv_vsub_vx_i32m1(v, target, vl);

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vl);
    vint32m1_t negdiff = __riscv_vsub_vv_i32m1(vzero, diff, vl);
    vint32m1_t absdiff = __riscv_vmerge_vvm_i32m1(diff, negdiff, neg, vl);

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(absdiff, vzero, vl);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
