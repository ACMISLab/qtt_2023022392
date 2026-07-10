/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6548
 * Dataset record id: teacher::codenet_1f7cdc309ae48c07_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1f7cdc309ae48c07_variant_a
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
int scan_quadruples_with_stride(const int *x, int n, int stride, int target, int *residual_hist, int hist_len) {
    if (x == 0 || n < 4 || stride <= 0) {
        return 0;
    }

    int hit_count = 0;
    for (int i = 0; i < n; i += stride) {
        int xi = x[i];
        for (int j = i + stride; j < n; j += stride) {
            int xij = xi + x[j];
            for (int k = j + stride; k < n; k += stride) {
                int xijk = xij + x[k];
                for (int l = k + stride; l < n; l += stride) {
                    int total = xijk + x[l];
                    if (total == target) {
                        hit_count++;
                        if (residual_hist != 0 && hist_len > 0) {
                            int bucket = ((i / stride) ^ (j / stride) ^ (k / stride) ^ (l / stride)) % hist_len;
                            residual_hist[bucket] += 1;
                        }
                    } else if (residual_hist != 0 && hist_len > 0) {
                        long long diff = (long long)total - (long long)target;
                        if (diff < 0) {
                            diff = -diff;
                        }
                        residual_hist[(int)(diff % hist_len)] += 1;
                    }
                }
            }
        }
    }

    return hit_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int scan_quadruples_with_stride(const int *x, int n, int stride, int target, int *residual_hist, int hist_len)
{
    if (x == 0 || n < 4 || stride <= 0) {
        return 0;
    }

    int hit_count = 0;
    int use_hist = (residual_hist != 0 && hist_len > 0);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; i += stride) {
        int xi = x[i];
        int iq = i / stride;

        for (int j = i + stride; j < n; j += stride) {
            int xij = xi + x[j];
            int jq = j / stride;

            for (int k = j + stride; k < n; k += stride) {
                int xijk = xij + x[k];
                int kq = k / stride;
                int l_start = k + stride;

                if (l_start >= n) {
                    continue;
                }

                int count = ((n - 1 - l_start) / stride) + 1;
                int lq_start = kq + 1;

                if (!use_hist) {
                    for (int c = 0; c < count; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - c));
                        const int *base = x + l_start + c * stride;
                        vint32m1_t vl_vals = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                        vint32m1_t vtotals = __riscv_vadd_vx_i32m1(vl_vals, xijk, vl);
                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vtotals, target, vl);
                        hit_count += (int)__riscv_vcpop_m_b32(meq, vl);
                        c += (int)vl;
                    }
                } else {
                    int lq = lq_start;
                    for (int l = l_start; l < n; l += stride, ++lq) {
                        int total = xijk + x[l];
                        if (total == target) {
                            hit_count++;
                            int bucket = (iq ^ jq ^ kq ^ lq) % hist_len;
                            residual_hist[bucket] += 1;
                        } else {
                            long long diff = (long long)total - (long long)target;
                            if (diff < 0) {
                                diff = -diff;
                            }
                            residual_hist[(int)(diff % hist_len)] += 1;
                        }
                    }
                }
            }
        }
    }

    return hit_count;
}
