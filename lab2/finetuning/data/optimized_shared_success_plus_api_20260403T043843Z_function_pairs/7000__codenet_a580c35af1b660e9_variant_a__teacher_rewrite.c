/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7000
 * Dataset record id: teacher::codenet_a580c35af1b660e9_variant_a::grounded_direct_v1
 * sample_id: codenet_a580c35af1b660e9_variant_a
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
long long reduce_sparse_trend(const int *arr, int n, int stride, int *trend_ok) {
    long long score = 0;
    int prev = 0;
    int has_prev = 0;
    int ok = 1;

    if (stride <= 0) {
        if (trend_ok) {
            *trend_ok = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int cur = arr[i * stride];
        if (cur == 0) {
            continue;
        }

        if (has_prev) {
            int delta = cur - prev;
            if (delta < 0) {
                ok = 0;
                score -= (long long)(-delta);
            } else {
                score += (long long)delta;
            }
        } else {
            score += (long long)cur;
            has_prev = 1;
        }

        prev = cur;
    }

    if (trend_ok) {
        *trend_ok = ok;
    }
    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_sparse_trend(const int *arr, int n, int stride, int *trend_ok)
{
    int prev = 0;
    int has_prev = 0;
    int ok = 1;

    if (stride <= 0) {
        if (trend_ok) {
            *trend_ok = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vcur =
            __riscv_vlse32_v_i32m1(arr + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(vcur, 0, vl);
        size_t cnt = __riscv_vcpop_m_b32(m_nz, vl);
        if (cnt == 0) {
            i += (int)vl;
            continue;
        }

        vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vcur, m_nz, vl);

        size_t vlp = __riscv_vsetvl_e32m1(cnt);
        int first = __riscv_vmv_x_s_i32m1_i32(vpack);
        int prev_insert = has_prev ? prev : first;

        vint32m1_t vprev = __riscv_vslide1up_vx_i32m1(vpack, prev_insert, vlp);
        vbool32_t m_dec = __riscv_vmslt_vv_i32m1_b32(vpack, vprev, vlp);
        if (__riscv_vcpop_m_b32(m_dec, vlp) != 0) {
            ok = 0;
        }

        vint32m1_t vlast = __riscv_vslidedown_vx_i32m1(vpack, cnt - 1, vlp);
        prev = __riscv_vmv_x_s_i32m1_i32(vlast);
        has_prev = 1;

        i += (int)vl;
    }

    if (trend_ok) {
        *trend_ok = ok;
    }
    return has_prev ? (long long)prev : 0;
}
