/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0291
 * Dataset record id: teacher::codenet_0045215b7bdeaa04_variant_a::grounded_direct_v1
 * sample_id: codenet_0045215b7bdeaa04_variant_a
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
int match_pattern_strided_min_sum(const int *data, int n,
                                  const int *pattern, int m,
                                  int stride, int wildcard,
                                  int *match_index, int *match_sum) {
    if (data == 0 || pattern == 0 || match_index == 0 || match_sum == 0) {
        return 0;
    }
    if (n <= 0 || m <= 0 || stride <= 0) {
        *match_index = -1;
        *match_sum = 0;
        return 0;
    }
    if ((m - 1) * stride >= n) {
        *match_index = -1;
        *match_sum = 0;
        return 0;
    }

    int start = 0;
    int found = 0;
    int best_index = -1;
    int best_sum = 0;

    while (start + (m - 1) * stride < n) {
        const int *base = data + start;
        int j = 0;
        int sum = 0;

        while (j < m) {
            int v = base[j * stride];
            int p = pattern[j];
            sum += v;

            if (p != wildcard && v != p) {
                break;
            }
            j++;
        }

        if (j == m) {
            if (!found || sum < best_sum) {
                best_sum = sum;
                best_index = start;
                found = 1;
            }
        }

        start++;
    }

    *match_index = best_index;
    *match_sum = found ? best_sum : 0;
    return found;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int match_pattern_strided_min_sum(const int *data, int n, const int *pattern, int m, int stride, int wildcard, int *match_index, int *match_sum)
{
    if (data == 0 || pattern == 0 || match_index == 0 || match_sum == 0) {
        return 0;
    }
    if (n <= 0 || m <= 0 || stride <= 0) {
        *match_index = -1;
        *match_sum = 0;
        return 0;
    }
    if ((m - 1) * stride >= n) {
        *match_index = -1;
        *match_sum = 0;
        return 0;
    }

    int start = 0;
    int found = 0;
    int best_index = -1;
    int best_sum = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const int span = (m - 1) * stride;
    const int limit = n - span;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (start = 0; start < limit; ++start) {
        const int *base = data + start;

        vint32m1_t vsum = vzero;
        vint32m1_t vmismatch = vzero;

        int j = 0;
        for (; j + (int)vlmax <= m; j += (int)vlmax) {
            const int *pvals = base + (ptrdiff_t)j * (ptrdiff_t)stride;
            vint32m1_t vvals = __riscv_vlse32_v_i32m1(pvals, byte_stride, vlmax);
            vint32m1_t vpat = __riscv_vle32_v_i32m1(pattern + j, vlmax);

            vsum = __riscv_vadd_vv_i32m1(vsum, vvals, vlmax);

            vbool32_t m_pnotwild = __riscv_vmsne_vx_i32m1_b32(vpat, wildcard, vlmax);
            vbool32_t m_valne = __riscv_vmsne_vv_i32m1_b32(vvals, vpat, vlmax);
            vbool32_t m_mis = __riscv_vmand_mm_b32(m_pnotwild, m_valne, vlmax);
            vint32m1_t vmis = __riscv_vmerge_vxm_i32m1(vzero, 1, m_mis, vlmax);
            vmismatch = __riscv_vadd_vv_i32m1(vmismatch, vmis, vlmax);
        }

        const int rem = m - j;
        if (rem > 0) {
            vbool32_t m_tail = __riscv_vmsltu_vx_u32m1_b32(vid, (unsigned)rem, vlmax);
            const int *pvals = base + (ptrdiff_t)j * (ptrdiff_t)stride;
            vint32m1_t vvals = __riscv_vlse32_v_i32m1_m(m_tail, pvals, byte_stride, vlmax);
            vint32m1_t vpat = __riscv_vle32_v_i32m1_m(m_tail, pattern + j, vlmax);

            vsum = __riscv_vadd_vv_i32m1_m(m_tail, vsum, vvals, vlmax);

            vbool32_t m_pnotwild = __riscv_vmsne_vx_i32m1_b32(vpat, wildcard, vlmax);
            vbool32_t m_valne = __riscv_vmsne_vv_i32m1_b32(vvals, vpat, vlmax);
            vbool32_t m_mis = __riscv_vmand_mm_b32(m_pnotwild, m_valne, vlmax);
            m_mis = __riscv_vmand_mm_b32(m_mis, m_tail, vlmax);
            vint32m1_t vmis = __riscv_vmerge_vxm_i32m1(vzero, 1, m_mis, vlmax);
            vmismatch = __riscv_vadd_vv_i32m1_m(m_tail, vmismatch, vmis, vlmax);
        }

        vint32m1_t vmis_red = __riscv_vredsum_vs_i32m1_i32m1(vmismatch, vzero, vlmax);
        int mism = 0;
        __riscv_vse32_v_i32m1(&mism, vmis_red, 1);
        if (mism == 0) {
            vint32m1_t vsum_red = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
            int sum = 0;
            __riscv_vse32_v_i32m1(&sum, vsum_red, 1);

            if (!found || sum < best_sum) {
                best_sum = sum;
                best_index = start;
                found = 1;
            }
        }
    }

    *match_index = best_index;
    *match_sum = found ? best_sum : 0;
    return found;
}
