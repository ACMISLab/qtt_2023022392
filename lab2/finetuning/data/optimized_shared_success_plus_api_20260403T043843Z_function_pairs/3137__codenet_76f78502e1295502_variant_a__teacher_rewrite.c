/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3137
 * Dataset record id: teacher::codenet_76f78502e1295502_variant_a::grounded_direct_v1
 * sample_id: codenet_76f78502e1295502_variant_a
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
int count_strided_quadruple_hits(const int *data, int n, int stride, int target, int *bin_counts, int bin_len) {
    if (!data || n <= 0 || stride <= 0) {
        return 0;
    }

    if (bin_counts && bin_len > 0) {
        for (int i = 0; i < bin_len; ++i) {
            bin_counts[i] = 0;
        }
    }

    int hits = 0;
    for (int i = 0; i < n; i += stride) {
        int v0 = *(data + i);
        for (int j = i + stride; j < n; j += stride) {
            int s1 = v0 + *(data + j);
            for (int k = j + stride; k < n; k += stride) {
                int s2 = s1 + *(data + k);
                for (int m = k + stride; m < n; m += stride) {
                    int sum = s2 + *(data + m);
                    if (sum == target) {
                        ++hits;
                    }
                    if (bin_counts && bin_len > 0 && sum >= target) {
                        int idx = sum % bin_len;
                        if (idx < 0) {
                            idx += bin_len;
                        }
                        bin_counts[idx] += 1;
                    }
                }
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_hits(const int *data, int n, int stride, int target, int *bin_counts, int bin_len)
{
    if (!data || n <= 0 || stride <= 0) {
        return 0;
    }

    if (bin_counts && bin_len > 0) {
        for (int i = 0; i < bin_len; ++i) {
            bin_counts[i] = 0;
        }
    }

    int hits = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int has_bins = (bin_counts != 0) && (bin_len > 0);

    for (int i = 0; i < n; i += stride) {
        int v0 = data[i];
        for (int j = i + stride; j < n; j += stride) {
            int s1 = v0 + data[j];
            for (int k = j + stride; k < n; k += stride) {
                int s2 = s1 + data[k];
                int m_start = k + stride;
                if (m_start >= n) {
                    continue;
                }

                if (has_bins) {
                    for (int m = m_start; m < n; m += stride) {
                        int sum = s2 + data[m];
                        if (sum == target) {
                            ++hits;
                        }
                        if (sum >= target) {
                            int idx = sum % bin_len;
                            if (idx < 0) {
                                idx += bin_len;
                            }
                            bin_counts[idx] += 1;
                        }
                    }
                } else {
                    int count = ((n - 1 - m_start) / stride) + 1;
                    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                    vint32m1_t vacc = vzero;

                    int processed = 0;
                    while (processed < count) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
                        const int *base = data + m_start + processed * stride;
                        vint32m1_t vm = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                        vint32m1_t vsum = __riscv_vadd_vx_i32m1(vm, s2, vl);
                        vbool32_t meq = __riscv_vmseq(vsum, (int32_t)target, vl);
                        vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vzero, 1, meq, vl);
                        vacc = __riscv_vadd_vv_i32m1(vacc, vhit, vl);
                        processed += (int)vl;
                    }

                    vint32m1_t sumv = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                    int32_t tmp = 0;
                    __riscv_vse32_v_i32m1(&tmp, sumv, 1);
                    hits += (int)tmp;
                }
            }
        }
    }

    return hits;
}
