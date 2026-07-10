/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3379
 * Dataset record id: teacher::codenet_80adcf94a887a0ad_variant_a::grounded_direct_v1
 * sample_id: codenet_80adcf94a887a0ad_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
int fuse_sparse_streams(const int *idx1, const float *val1, int n1,
                        const int *idx2, const float *val2, int n2,
                        int stride, int *out_idx, float *out_val,
                        float prune_abs) {
    int i = 0;
    int j = 0;
    int k = 0;

    if (!idx1 || !val1 || !idx2 || !val2 || !out_idx || !out_val) {
        return 0;
    }
    if (n1 < 0 || n2 < 0 || stride <= 0) {
        return 0;
    }

    while (i < n1 && j < n2) {
        int p1 = idx1[i * stride];
        int p2 = idx2[j * stride];

        if (p1 < p2) {
            float v = val1[i * stride];
            if (v > prune_abs || v < -prune_abs) {
                out_idx[k] = p1;
                out_val[k] = v;
                ++k;
            }
            ++i;
        } else if (p1 > p2) {
            float v = val2[j * stride];
            if (v > prune_abs || v < -prune_abs) {
                out_idx[k] = p2;
                out_val[k] = v;
                ++k;
            }
            ++j;
        } else {
            float v = val1[i * stride] + val2[j * stride];
            if (v > prune_abs || v < -prune_abs) {
                out_idx[k] = p1;
                out_val[k] = v;
                ++k;
            }
            ++i;
            ++j;
        }
    }

    while (i < n1) {
        int p = idx1[i * stride];
        float v = val1[i * stride];
        if (v > prune_abs || v < -prune_abs) {
            out_idx[k] = p;
            out_val[k] = v;
            ++k;
        }
        ++i;
    }

    while (j < n2) {
        int p = idx2[j * stride];
        float v = val2[j * stride];
        if (v > prune_abs || v < -prune_abs) {
            out_idx[k] = p;
            out_val[k] = v;
            ++k;
        }
        ++j;
    }

    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_sparse_streams(const int *idx1, const float *val1, int n1, const int *idx2, const float *val2, int n2, int stride, int *out_idx, float *out_val, float prune_abs)
{
    int i = 0;
    int j = 0;
    int k = 0;

    if (!idx1 || !val1 || !idx2 || !val2 || !out_idx || !out_val) {
        return 0;
    }
    if (n1 < 0 || n2 < 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);

    while (i < n1 && j < n2) {
        int p1 = idx1[i * stride];
        int p2 = idx2[j * stride];

        if (p1 < p2) {
            int run_end = i + 1;
            while (run_end < n1 && idx1[run_end * stride] < p2) {
                ++run_end;
            }

            int u = i;
            while (u < run_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run_end - u));
                const float *valp = val1 + (ptrdiff_t)u * stride;
                vfloat32m1_t vval = __riscv_vlse32_v_f32m1(valp, byte_stride, vl);
                vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vval, vl);
                vbool32_t mkeep = __riscv_vmfgt_vf_f32m1_b32(vabs, prune_abs, vl);
                size_t nkeep = __riscv_vcpop_m_b32(mkeep, vl);
                if (nkeep) {
                    const int *idxp = idx1 + (ptrdiff_t)u * stride;
                    vint32m1_t vidx = __riscv_vlse32_v_i32m1(idxp, byte_stride, vl);
                    vfloat32m1_t vval_p = __riscv_vcompress_vm_f32m1(vval, mkeep, vl);
                    vint32m1_t vidx_p = __riscv_vcompress_vm_i32m1(vidx, mkeep, vl);
                    size_t vl_out = __riscv_vsetvl_e32m1(nkeep);
                    __riscv_vse32_v_i32m1(out_idx + k, vidx_p, vl_out);
                    __riscv_vse32_v_f32m1(out_val + k, vval_p, vl_out);
                    k += (int)nkeep;
                }
                u += (int)vl;
            }
            i = run_end;
        } else if (p1 > p2) {
            int run_end = j + 1;
            while (run_end < n2 && idx2[run_end * stride] < p1) {
                ++run_end;
            }

            int u = j;
            while (u < run_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run_end - u));
                const float *valp = val2 + (ptrdiff_t)u * stride;
                vfloat32m1_t vval = __riscv_vlse32_v_f32m1(valp, byte_stride, vl);
                vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vval, vl);
                vbool32_t mkeep = __riscv_vmfgt_vf_f32m1_b32(vabs, prune_abs, vl);
                size_t nkeep = __riscv_vcpop_m_b32(mkeep, vl);
                if (nkeep) {
                    const int *idxp = idx2 + (ptrdiff_t)u * stride;
                    vint32m1_t vidx = __riscv_vlse32_v_i32m1(idxp, byte_stride, vl);
                    vfloat32m1_t vval_p = __riscv_vcompress_vm_f32m1(vval, mkeep, vl);
                    vint32m1_t vidx_p = __riscv_vcompress_vm_i32m1(vidx, mkeep, vl);
                    size_t vl_out = __riscv_vsetvl_e32m1(nkeep);
                    __riscv_vse32_v_i32m1(out_idx + k, vidx_p, vl_out);
                    __riscv_vse32_v_f32m1(out_val + k, vval_p, vl_out);
                    k += (int)nkeep;
                }
                u += (int)vl;
            }
            j = run_end;
        } else {
            float v = val1[i * stride] + val2[j * stride];
            if (v > prune_abs || v < -prune_abs) {
                out_idx[k] = p1;
                out_val[k] = v;
                ++k;
            }
            ++i;
            ++j;
        }
    }

    while (i < n1) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n1 - i));
        const float *valp = val1 + (ptrdiff_t)i * stride;
        vfloat32m1_t vval = __riscv_vlse32_v_f32m1(valp, byte_stride, vl);
        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vval, vl);
        vbool32_t mkeep = __riscv_vmfgt_vf_f32m1_b32(vabs, prune_abs, vl);
        size_t nkeep = __riscv_vcpop_m_b32(mkeep, vl);
        if (nkeep) {
            const int *idxp = idx1 + (ptrdiff_t)i * stride;
            vint32m1_t vidx = __riscv_vlse32_v_i32m1(idxp, byte_stride, vl);
            vfloat32m1_t vval_p = __riscv_vcompress_vm_f32m1(vval, mkeep, vl);
            vint32m1_t vidx_p = __riscv_vcompress_vm_i32m1(vidx, mkeep, vl);
            size_t vl_out = __riscv_vsetvl_e32m1(nkeep);
            __riscv_vse32_v_i32m1(out_idx + k, vidx_p, vl_out);
            __riscv_vse32_v_f32m1(out_val + k, vval_p, vl_out);
            k += (int)nkeep;
        }
        i += (int)vl;
    }

    while (j < n2) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n2 - j));
        const float *valp = val2 + (ptrdiff_t)j * stride;
        vfloat32m1_t vval = __riscv_vlse32_v_f32m1(valp, byte_stride, vl);
        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vval, vl);
        vbool32_t mkeep = __riscv_vmfgt_vf_f32m1_b32(vabs, prune_abs, vl);
        size_t nkeep = __riscv_vcpop_m_b32(mkeep, vl);
        if (nkeep) {
            const int *idxp = idx2 + (ptrdiff_t)j * stride;
            vint32m1_t vidx = __riscv_vlse32_v_i32m1(idxp, byte_stride, vl);
            vfloat32m1_t vval_p = __riscv_vcompress_vm_f32m1(vval, mkeep, vl);
            vint32m1_t vidx_p = __riscv_vcompress_vm_i32m1(vidx, mkeep, vl);
            size_t vl_out = __riscv_vsetvl_e32m1(nkeep);
            __riscv_vse32_v_i32m1(out_idx + k, vidx_p, vl_out);
            __riscv_vse32_v_f32m1(out_val + k, vval_p, vl_out);
            k += (int)nkeep;
        }
        j += (int)vl;
    }

    return k;
}
