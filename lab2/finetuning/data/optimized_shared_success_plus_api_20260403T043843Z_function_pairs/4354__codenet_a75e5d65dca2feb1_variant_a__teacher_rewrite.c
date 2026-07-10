/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4354
 * Dataset record id: teacher::codenet_a75e5d65dca2feb1_variant_a::grounded_direct_v1
 * sample_id: codenet_a75e5d65dca2feb1_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_int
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
void fused_strided_row_reduce(const int *a, const int *b, int rows, int cols, int stride_a, int stride_b, int mod, int pivot, int *out)
{
    if (!a || !b || !out || rows <= 0) {
        return;
    }

    if (mod <= 0) {
        for (int i = 0; i < rows; ++i) {
            out[i] = 0;
        }
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int base_a = i * stride_a;
        int base_b = i * stride_b;
        long long acc = 0;

        for (int j = 0; j < cols; ++j) {
            int av = a[base_a + j];
            int bv = b[base_b + (cols - 1 - j)];
            int am = av % mod;
            int bm = bv % mod;

            if (am < 0) {
                am += mod;
            }
            if (bm < 0) {
                bm += mod;
            }

            long long term = (long long)am * (long long)bm;
            if ((j & 1) == 0 && am > pivot) {
                acc += term + (am - bm);
            } else if (bm < pivot) {
                acc += term - bm;
            } else {
                acc += term;
            }

            acc %= mod;
            if (acc < 0) {
                acc += mod;
            }
        }

        out[i] = (int)acc;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fused_strided_row_reduce(const int *a, const int *b, int rows, int cols, int stride_a, int stride_b, int mod, int pivot, int *out)
{
    if (!a || !b || !out || rows <= 0) {
        return;
    }

    if (mod <= 0) {
        for (int i = 0; i < rows; ++i) {
            out[i] = 0;
        }
        return;
    }

    if (cols <= 0) {
        for (int i = 0; i < rows; ++i) {
            out[i] = 0;
        }
        return;
    }

    const ptrdiff_t b_stride = -(ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);
    vint64m2_t vmod64 = __riscv_vmv_v_x_i64m2((long long)mod, vlmax);

    for (int i = 0; i < rows; ++i) {
        int base_a = i * stride_a;
        int base_b = i * stride_b;
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int j = 0; j < cols;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));

            const int *ap = a + base_a + j;
            const int *bp = b + base_b + (cols - 1 - j);

            vint32m1_t va = __riscv_vle32_v_i32m1(ap, vl);
            vint32m1_t vb = __riscv_vlse32_v_i32m1(bp, b_stride, vl);

            vint32m1_t am = __riscv_vrem_vx_i32m1(va, mod, vl);
            vbool32_t am_neg = __riscv_vmslt_vx_i32m1_b32(am, 0, vl);
            am = __riscv_vmerge_vvm_i32m1(am, __riscv_vadd_vx_i32m1(am, mod, vl), am_neg, vl);

            vint32m1_t bm = __riscv_vrem_vx_i32m1(vb, mod, vl);
            vbool32_t bm_neg = __riscv_vmslt_vx_i32m1_b32(bm, 0, vl);
            bm = __riscv_vmerge_vvm_i32m1(bm, __riscv_vadd_vx_i32m1(bm, mod, vl), bm_neg, vl);

            vint64m2_t term = __riscv_vwmul_vv_i64m2(am, bm, vl);
            vint64m2_t contrib = term;

            vint32m1_t diff32 = __riscv_vsub_vv_i32m1(am, bm, vl);
            vint64m2_t diff64 = __riscv_vsext_vf2_i64m2(diff32, vl);
            vint64m2_t bm64 = __riscv_vsext_vf2_i64m2(bm, vl);

            vbool32_t am_gt = __riscv_vmsgt_vx_i32m1_b32(am, pivot, vl);
            vbool32_t bm_lt = __riscv_vmslt_vx_i32m1_b32(bm, pivot, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, (unsigned int)j, vl);
            vuint32m1_t idx1 = __riscv_vand_vx_u32m1(idx, 1u, vl);
            vbool32_t even = __riscv_vmseq_vx_u32m1_b32(idx1, 0u, vl);

            vbool32_t m1 = __riscv_vmand_mm_b32(even, am_gt, vl);
            vbool32_t m2 = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m1, vl), bm_lt, vl);

            contrib = __riscv_vmerge_vvm_i64m2(contrib, __riscv_vadd_vv_i64m2(term, diff64, vl), m1, vl);
            contrib = __riscv_vmerge_vvm_i64m2(contrib, __riscv_vsub_vv_i64m2(term, bm64, vl), m2, vl);

            vacc = __riscv_vadd_vv_i64m2(vacc, contrib, vl);
            vacc = __riscv_vrem_vv_i64m2(vacc, vmod64, vl);

            vbool32_t acc_neg = __riscv_vmslt_vx_i64m2_b32(vacc, 0, vl);
            vacc = __riscv_vmerge_vvm_i64m2(vacc, __riscv_vadd_vx_i64m2(vacc, (long long)mod, vl), acc_neg, vl);

            j += (int)vl;
        }

        vint64m1_t red =
            __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
        long long acc = __riscv_vmv_x_s_i64m1_i64(red);
        acc %= (long long)mod;
        out[i] = (int)acc;
    }
}
