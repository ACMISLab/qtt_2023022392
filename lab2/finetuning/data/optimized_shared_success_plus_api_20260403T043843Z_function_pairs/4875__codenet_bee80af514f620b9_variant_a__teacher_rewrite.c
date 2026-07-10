/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4875
 * Dataset record id: teacher::codenet_bee80af514f620b9_variant_a::grounded_direct_v1
 * sample_id: codenet_bee80af514f620b9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_retry_fission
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
int retry_scalar_reduce_stride(const int *arr, int n, int k) {
    int i = 0;
    int j = 1;
    int ans = 0;
    if (n <= 0) {
        return 0;
    }
    if (k < 0) {
        k = 0;
    }
    while (i < n) {
        int v = arr[i];
        if ((v & 1) == 0) {
            ans += v;
        } else {
            ans -= v;
        }
        if (v > k) {
            j += 1;
        } else {
            j += 2;
        }
        i += j;
    }
    i = 0;
    while (i <= k && i < n) {
        ans += *(arr + i);
        if (j > k) {
            i += j - k;
        } else {
            i += 1;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int retry_scalar_reduce_stride(const int *arr, int n, int k)
{
    int i = 0;
    int j = 1;
    int ans = 0;

    if (n <= 0) {
        return 0;
    }
    if (k < 0) {
        k = 0;
    }

    while (i < n) {
        int v = arr[i];
        if ((v & 1) == 0) {
            ans += v;
        } else {
            ans -= v;
        }
        if (v > k) {
            j += 1;
        } else {
            j += 2;
        }
        i += j;
    }

    i = 0;
    if (j <= k) {
        int limit = (k < (n - 1)) ? k : (n - 1);
        int m = limit + 1;
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vacc = vzero;

        int idx = 0;
        while (idx < m) {
            int remaining = m - idx;
            unsigned chunk = (unsigned)remaining < (unsigned)vlmax ? (unsigned)remaining : (unsigned)vlmax;
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);
            vint32m1_t v = __riscv_vle32_v_i32m1_m(m_active, (const int32_t *)(arr + idx), vlmax);
            vint32m1_t v_masked = __riscv_vmerge_vvm_i32m1(v, vzero, m_active, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, v_masked, vlmax);
            idx += (int)chunk;
        }

        vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        int32_t partial = 0;
        __riscv_vse32_v_i32m1(&partial, sumv, (size_t)1);
        ans += (int)partial;
    } else {
        while (i <= k && i < n) {
            ans += *(arr + i);
            i += j - k;
        }
    }

    return ans;
}
