/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6549
 * Dataset record id: teacher::codenet_1f9cb5667432bef3_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1f9cb5667432bef3_variant_a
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
int build_quadruple_histogram(const int *x, int n, int stride, int target, int *hist, int hist_len) {
    int count = 0;
    int i, j, k, l;

    if (x == 0 || hist == 0 || n <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (i = 0; i < hist_len; ++i) {
        hist[i] = 0;
    }

    for (i = 0; i < n; i += stride) {
        int s1 = x[i];
        for (j = i + stride; j < n; j += stride) {
            int s2 = s1 + x[j];
            for (k = j + stride; k < n; k += stride) {
                int s3 = s2 + x[k];
                for (l = k + stride; l < n; l += stride) {
                    int total = s3 + x[l];
                    int diff = total - target;
                    int bin = (diff >= 0) ? (diff % hist_len) : ((-diff) % hist_len);

                    if (total == target) {
                        count++;
                    }

                    if ((l - i) >= 3 * stride) {
                        hist[bin] += (diff >= 0) ? 1 : -1;
                    } else {
                        hist[bin] += 1;
                    }
                }
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_quadruple_histogram(const int *x, int n, int stride, int target, int *hist, int hist_len)
{
    if (x == 0 || hist == 0 || n <= 0 || stride <= 0 || hist_len <= 0) {
        return 0;
    }

    for (int i = 0; i < hist_len; ++i) {
        hist[i] = 0;
    }

    int i, j, k, l;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0, vlmax);

    if (hist_len <= 64) {
        for (i = 0; i < n; i += stride) {
            int s1 = x[i];
            for (j = i + stride; j < n; j += stride) {
                int s2 = s1 + x[j];
                for (k = j + stride; k < n; k += stride) {
                    int s3 = s2 + x[k];

                    for (l = k + stride; l < n; ) {
                        int remaining = ((n - 1 - l) / stride) + 1;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                        vint32m1_t vx = __riscv_vlse32_v_i32m1(x + l, byte_stride, vl);
                        vint32m1_t vtotal = __riscv_vadd_vx_i32m1(vx, s3, vl);
                        vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vtotal, target, vl);

                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                        vbool32_t mnonneg = __riscv_vmnot_m_b32(mneg, vl);
                        vint32m1_t vneg = __riscv_vsub_vv_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vdiff, vl);
                        vint32m1_t vabs_i32 = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
                        vuint32m1_t vabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i32);
                        vuint32m1_t vbin = __riscv_vremu_vx_u32m1(vabs, (uint32_t)hist_len, vl);

                        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vdiff, 0, vl);
                        vuint32m1_t vmatch =
                            __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1, meq, vl);
                        vcount = __riscv_vadd_vv_u32m1(vcount, vmatch, vl);

                        for (int bin = 0; bin < hist_len; ++bin) {
                            vbool32_t mbin = __riscv_vmseq_vx_u32m1_b32(vbin, (uint32_t)bin, vl);
                            vbool32_t mpos = __riscv_vmand_mm_b32(mbin, mnonneg, vl);
                            vbool32_t mneg_bin = __riscv_vmand_mm_b32(mbin, mneg, vl);
                            int pos = (int)__riscv_vcpop_m_b32(mpos, vl);
                            int neg = (int)__riscv_vcpop_m_b32(mneg_bin, vl);
                            hist[bin] += pos - neg;
                        }

                        l += (int)vl * stride;
                    }
                }
            }
        }
    } else {
        for (i = 0; i < n; i += stride) {
            int s1 = x[i];
            for (j = i + stride; j < n; j += stride) {
                int s2 = s1 + x[j];
                for (k = j + stride; k < n; k += stride) {
                    int s3 = s2 + x[k];
                    for (l = k + stride; l < n; l += stride) {
                        int total = s3 + x[l];
                        int diff = total - target;
                        int bin = (diff >= 0) ? (diff % hist_len) : ((-diff) % hist_len);
                        if (diff == 0) {
                            /* count */
                            vcount = __riscv_vadd_vx_u32m1(vcount, 1, 1);
                        }
                        hist[bin] += (diff >= 0) ? 1 : -1;
                    }
                }
            }
        }
    }

    vuint32m1_t vtot = __riscv_vredsum_vs_u32m1_u32m1(vcount, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vtot);
}
