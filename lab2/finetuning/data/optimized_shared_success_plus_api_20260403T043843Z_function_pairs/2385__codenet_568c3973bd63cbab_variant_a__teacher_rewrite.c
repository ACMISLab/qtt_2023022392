/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2385
 * Dataset record id: teacher::codenet_568c3973bd63cbab_variant_a::grounded_direct_v1
 * sample_id: codenet_568c3973bd63cbab_variant_a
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
int suppress_stride_reduce(const int *data, int n, int stride, int threshold, unsigned char *mark, long long *reduction) {
    int i, j;
    int kept = 0;
    long long acc = 0;

    if (!data || !mark || !reduction || n <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < n; ++i) {
        mark[i] = (unsigned char)(data[i] >= threshold);
    }
    mark[0] = 0;

    for (i = 1; i < n; ++i) {
        if (mark[i] == 0) {
            continue;
        }
        int hop = i + 1;
        for (j = i + hop; j < n; j += hop) {
            int diff = data[j] - data[i];
            if (diff <= threshold / 2) {
                mark[j] = 0;
            }
        }
    }

    for (i = 0; i < n; i += stride) {
        const int *v = data + i;
        if (mark[i]) {
            acc += (long long)(*v) * (long long)((i % 3) + 1);
            ++kept;
        } else if (*v > 0) {
            acc -= (long long)(*v) / (long long)((i % 5) + 1);
        }
    }

    *reduction = acc;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int suppress_stride_reduce(const int *data, int n, int stride, int threshold,
                          unsigned char *mark, long long *reduction)
{
    if (!data || !mark || !reduction || n <= 0) {
        if (reduction) {
            *reduction = 0;
        }
        return 0;
    }

    if (stride <= 0) {
        stride = 1;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vdata =
            __riscv_vle32_v_i32m1((const int32_t *)(data + i), vl);
        vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vdata, threshold, vl);
        vuint8mf4_t vmark =
            __riscv_vmerge_vxm_u8mf4(__riscv_vmv_v_x_u8mf4(0, vl), 1, mge, vl);
        __riscv_vse8_v_u8mf4((uint8_t *)(mark + i), vmark, vl);
        i += (int)vl;
    }
    mark[0] = 0;

    for (i = 1; i < n; ++i) {
        if (mark[i] == 0) {
            continue;
        }
        int hop = i + 1;
        for (int j = i + hop; j < n; j += hop) {
            int diff = data[j] - data[i];
            if (diff <= threshold / 2) {
                mark[j] = 0;
            }
        }
    }

    int kept = 0;
    long long acc = 0;

    int count = (n + stride - 1) / stride;
    if (count > 0) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
        vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

        ptrdiff_t data_bstride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
        ptrdiff_t mark_bstride = (ptrdiff_t)stride;

        int base_idx = 0;
        int done = 0;
        while (done < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));

            vint32m1_t vdata = __riscv_vlse32_v_i32m1(
                (const int32_t *)(data + base_idx), data_bstride, vl);
            vuint8mf4_t vmark = __riscv_vlse8_v_u8mf4(
                (const uint8_t *)(mark + base_idx), mark_bstride, vl);
            vbool32_t mkeep = __riscv_vmsne_vx_u8mf4_b32(vmark, 0, vl);

            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vkept = __riscv_vmerge_vvm_i32m1(vzero32, vone, mkeep, vl);
            vcnt = __riscv_vadd_vv_i32m1(vcnt, vkept, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t voff =
                __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
            vuint32m1_t vidx =
                __riscv_vadd_vx_u32m1(voff, (uint32_t)base_idx, vl);

            vuint32m1_t vmod3 = __riscv_vremu_vx_u32m1(vidx, 3, vl);
            vuint32m1_t vwt3 = __riscv_vadd_vx_u32m1(vmod3, 1, vl);

            vuint32m1_t vmod5 = __riscv_vremu_vx_u32m1(vidx, 5, vl);
            vuint32m1_t vden5 = __riscv_vadd_vx_u32m1(vmod5, 1, vl);

            vint64m2_t vdata64 = __riscv_vsext_vf2_i64m2(vdata, vl);
            vuint64m2_t vwt64u = __riscv_vzext_vf2_u64m2(vwt3, vl);
            vint64m2_t vwt64 = __riscv_vreinterpret_v_u64m2_i64m2(vwt64u);
            vint64m2_t vprod = __riscv_vmul_vv_i64m2(vdata64, vwt64, vl);

            vint64m2_t vzero64 = __riscv_vmv_v_x_i64m2(0, vl);
            vint64m2_t vprod_m = __riscv_vmerge_vvm_i64m2(vzero64, vprod, mkeep, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vprod_m, vl);

            vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vdata, 0, vl);
            vbool32_t mnotkeep = __riscv_vmnot_m_b32(mkeep, vl);
            vbool32_t melse = __riscv_vmand_mm_b32(mpos, mnotkeep, vl);

            vuint32m1_t vdata_u = __riscv_vreinterpret_v_i32m1_u32m1(vdata);
            vuint32m1_t vdiv = __riscv_vdivu_vv_u32m1(vdata_u, vden5, vl);
            vuint64m2_t vdiv64u = __riscv_vzext_vf2_u64m2(vdiv, vl);
            vint64m2_t vdiv64 = __riscv_vreinterpret_v_u64m2_i64m2(vdiv64u);
            vint64m2_t vdiv64_m = __riscv_vmerge_vvm_i64m2(vzero64, vdiv64, melse, vl);
            vacc = __riscv_vsub_vv_i64m2(vacc, vdiv64_m, vl);

            done += (int)vl;
            base_idx += (int)vl * stride;
        }

        vint64m1_t vinit64 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum64 =
            __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit64, vlmax);
        acc = (long long)__riscv_vmv_x_s_i64m1_i64(vsum64);

        vint32m1_t vinit32 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vsum32 =
            __riscv_vredsum_vs_i32m1_i32m1(vcnt, vinit32, vlmax);
        kept = (int)__riscv_vmv_x_s_i32m1_i32(vsum32);
    }

    *reduction = acc;
    return kept;
}
